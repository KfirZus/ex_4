"""Live fast run: drive non-stop on the camera alone, no recorded map.

Every frame:

1. **Where the car really is now, and where it will be.** The picture is old: it was
   taken ``video_delay_s`` ago, and the command sent now only reaches the wheels
   ``latency_s - video_delay_s`` from now (measured 0.62-0.80 s in total on the real
   car). A model of the car (the measured speed curve, steering tables, servo speed,
   stiction and the car's pull to the right, the ``simcar:`` section) is driven with
   every command already sent, so the pilot knows how the car moves from the moment
   the picture was taken to the moment the new command lands.
2. **The lane in the picture** (perception/live_lane.py): middle line and both side
   lines, strictly, with how far ahead they were really seen.
3. **A driving line inside the lane.** The car's body must stay inside the side lines,
   so its center may move at most ``w - car half width - margin`` from the middle; in
   that corridor the line is pulled as straight as possible, which cuts tight corners
   on their inside (the car cannot turn as tight as the board's middle line).
4. **Steer** by pure pursuit from the *predicted* pose to a point on the driving line,
   turned into a wheel command with the measured steering tables (pull included).
5. **Speed** from what is known: the car may only go as fast as the lane it has seen
   lets it keep aiming at seen lane after the whole delay, and slower in bends.

**Corners at the board's edge** are taken by the edge itself: the board ends straight ahead
and goes on to one side. That shows from 30-45 cm away, long before the lane can be followed
round the corner. The car slows before it, starts the turn when the edge will be
``corner_turn_m`` away *at the moment the wheels react* (so earlier the faster it goes), and
holds full lock until the next stretch of lane is seen.

If the lane is not seen, the pilot keeps driving on the lane it remembers (moved with
the car's predicted motion) and slows to a crawl. Lost in a curve, it keeps turning
into the curve at full lock until it sees the lane again (at most BLIND_MAX_S);
elsewhere it stops when the memory runs out, then
starts again once a few frames in a row show the lane. A lane that suddenly jumps
sideways against the remembered one is not believed for a few frames.
"""

from __future__ import annotations

import collections
import logging
import math
import time
from dataclasses import dataclass, field, replace
from typing import Callable

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.config import AppConfig
from rc_autodrive.control.pilot import PilotOutput
from rc_autodrive.control.primitives import CarModel
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.models import DriveCommand, Frame, Mode
from rc_autodrive.perception.live_lane import LaneTrack, LiveLaneFinder
from rc_autodrive.perception.yaw_meter import YawMeter
from rc_autodrive.sim.car import SimCar
from rc_autodrive.telemetry.laps import LapCounter, clock_text
from rc_autodrive.telemetry.light import LightMeter
from rc_autodrive.telemetry.tuning import TuningPanel
from rc_autodrive.world.pose import Pose

FloatArray = npt.NDArray[np.float64]

JUMP_M = 0.025            # a new lane this far from the remembered one (near the car) is a jump
JUMP_FRAMES = 3           # ... believed only after this many frames in a row
MEMORY_M = 0.25           # the remembered lane is used for at most this much driving ...
MEMORY_MAX_S = 20.0       # ... and this long (standing still it stays where it was)
LOOK_S = 1.0              # stopped without a lane this long: creep a little to look
CREEP_M = 0.03            # one creep
MAX_CREEPS = 8            # creeps in a row before giving up
ACCEL_MPS2 = 0.4          # speed-up limit (slowing down is immediate)
HISTORY_S = 3.0
BAND_ITERS = 150          # smoothing passes for the driving line
ANCHOR_M = 0.004          # the driving line starts at the car, free right after it
BLIND_DEG = 25.0          # the lane ahead turning this much = in a curve: if it is then lost ...
BLIND_KAPPA = 0.5         # ... (or steering this share of full lock) the car turns on blind,
BLIND_MAX_S = 6.0         # ... at full lock and crawl, until the lane is seen again or this long
BLIND_LOOK = 15           # the curve's side: median over this many last seen frames ...
BLIND_LOOK_S = 1.5        # ... not older than this
SHORT_CURVE_M = 0.02      # a lane piece this long, too short to drive by, still says which way a corner goes
KAPPA_MEDIAN = 5          # frames the steering is a median of: one misread frame must not turn the wheel
log = logging.getLogger(__name__)
EDGE_FRAMES = 5           # the board's edge ahead: median over this many frames ...
EDGE_MIN = 3              # ... at least this many of them seen ...
EDGE_MAX_S = 0.5          # ... none older than this
EDGE_SIDE_S = 1.0         # the side it goes on to is remembered this long: often unclear for a few frames
EDGE_ACROSS_DEG = 55.0    # the edge runs this much across the view: a corner. Less: driving along it at a slant
EDGE_SUDDEN_M = 0.07      # an edge first noticed this much too late: believed only on the side already being turned to
EDGE_SLANT_DEG = 30.0     # an edge running less across than this is beside the car, not ahead of it
CORNER_FULL_DEG = 80.0    # the turn already commanded brings the car this far round: enough
CORNER_YAW_DEG = 25.0     # the turn is held at least until the car should have turned this much
CORNER_REAL_DEG = 10.0    # ... by the video, once it shows this much of the turn
CORNER_LANE_DEG = 5.0     # ... and the lane seen no longer points away from the turn (the old straight does)
CORNER_OVER_DEG = 130.0   # measured from the video: the turn sent already brings the car this far round and no
#                           lane is seen. Turning on only loses it: stop, a still picture is sharp
CORNER_CLEAR_S = 0.3      # ... or, this long after the turn shows, a straight lane with no edge near
STRAIGHT_DEG = 20.0       # lane ahead bending less than this: a straight, top speed allowed
STRAIGHT_KAPPA = 0.3      # ... while steering less than this share of full lock
SLIDER_RECT = (760, 740, 904)     # where the sliders are in the window: x, y, width
KICK_S = 0.4              # start-up throttle held this long after the model starts rolling


class Phase:
    DRIVE = 0             # lane seen in this picture
    MEMORY = 1            # driving on the remembered lane
    CRAWL = 2             # lane lost for a while: slowest speed
    STOPPED = 3           # stopped, waiting for the lane
    IDLE = 4              # not in AUTO
    CREEP = 5             # stopped too long: creeping toward the remembered lane to see it
    BLIND = 6             # lane lost in a curve: full lock into it, slowest speed, until it is seen
    CORNER = 7            # corner at the board's edge: full lock, held until the next stretch is seen


@dataclass
class LiveStats:
    frames: int = 0
    seen: int = 0
    memory: int = 0
    jumps_rejected: int = 0
    stops: int = 0
    perceive_ms: list[float] = field(default_factory=list)


def _rel(a: Pose, b: Pose) -> Pose:
    """Pose b in a's car frame."""
    (x, y), = a.to_car(np.array([[b.x, b.y]]))
    return Pose(float(x), float(y), b.yaw - a.yaw)


def _poly_dist(pts: FloatArray, line: FloatArray) -> FloatArray:
    """Distance of each point to a polyline."""
    if len(line) < 2:
        return np.linalg.norm(pts[:, None, :] - line[None, :, :], axis=2).min(axis=1)
    a, b = line[:-1], line[1:]
    ab = b - a
    t = np.clip(((pts[:, None, :] - a[None]) * ab[None]).sum(2) / np.maximum((ab * ab).sum(1), 1e-12)[None],
                0.0, 1.0)
    proj = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(pts[:, None, :] - proj, axis=2).min(axis=1)


@dataclass
class Lane:
    """A lane in some frame: middle points, left normals, half widths."""

    center: FloatArray
    normal: FloatArray
    half_width: FloatArray

    def moved(self, frame: Pose) -> "Lane":
        """From the frame this lane is in, into the car frame ``frame`` (given in it)."""
        c = frame.to_car(self.center)
        cs, sn = math.cos(frame.yaw), math.sin(frame.yaw)
        n = np.stack([cs * self.normal[:, 0] + sn * self.normal[:, 1],
                      -sn * self.normal[:, 0] + cs * self.normal[:, 1]], axis=1)
        return Lane(c, n, self.half_width.copy())

    def to_board(self, frame: Pose) -> "Lane":
        c = frame.to_board(self.center)
        cs, sn = math.cos(frame.yaw), math.sin(frame.yaw)
        n = np.stack([cs * self.normal[:, 0] - sn * self.normal[:, 1],
                      sn * self.normal[:, 0] + cs * self.normal[:, 1]], axis=1)
        return Lane(c, n, self.half_width.copy())

    @property
    def arc(self) -> FloatArray:
        return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self.center, axis=0), axis=1))])


LEFT_LOCK_SHARE = 0.8   # full left lock turns ~0.8 as tight as full right (2026-12-16 calibration)
TOO_TIGHT = 0.85        # share of the car's tightest bend from which it crawls


class LivePilot:
    def __init__(self, cfg: AppConfig, clock: Callable[[], float] | None = None) -> None:
        self.cfg = cfg
        self.lc = cfg.live
        # the tightest bend the car can steer (the left lock is the weaker one, ~0.8 of
        # the right); a driving line bending harder than this is taken at crawl speed,
        # so the car runs out less far before the turn catches up
        self.k_car = LEFT_LOCK_SHARE / cfg.simcar.right_lock_radius_m
        self.clock = clock or time.monotonic
        self.model = CarModel(cfg.simcar)
        self.cmd_delay = max(0.0, self.lc.latency_s - self.lc.video_delay_s)
        self.finder = LiveLaneFinder(cfg.camera, cfg.lane, self.lc.line_contrast, self.lc.view_far_m,
                                     middle_gap_max_m=self.lc.middle_gap_max_m)
        self.yaw_meter = YawMeter(cfg.camera)      # how far the car really turned in a corner
        self._shadow_cfg = replace(cfg.simcar, speed_noise=0.0, steer_noise=0.0, command_delay_s=0.0,
                                   video_delay_s=0.0, battery=1.0, seed=0)
        self.stats = LiveStats()
        self.stops: list[int] = []          # the scenario runner counts these
        self.finished = False
        self.stop_reason = ""
        self.tuning = TuningPanel(cfg, SLIDER_RECT)     # the sliders in the window
        self.tuned: list[tuple[int, str, float | str]] = []     # (frame, setting, value) changed while running
        self.light = LightMeter()
        self.lap_counter = LapCounter()     # kept after a stop, so the window still shows the result
        self._reset()

    # -- the car model, driven with every command sent -----------------------------
    def _reset(self) -> None:
        self.shadow = SimCar(self._shadow_cfg, Pose(0.0, 0.0, 0.0), None)
        self._t0: float | None = None           # real time of shadow time 0 (when commands act)
        self._hist: collections.deque[tuple[float, Pose, float, float]] = collections.deque()
        self.memory: Lane | None = None         # odometry frame
        self.memory_t = -1e9
        self.memory_odo = 0.0
        self._stand_since: float | None = None
        self._creeps = 0
        self._creep_from = 0.0
        self._last_seen_t = -1e9
        self._jump_run = 0
        self._good_run = 0
        self.phase = Phase.IDLE
        self._v_cmd = 0.0
        self._rolling_since: float | None = None
        self.view: dict[str, object] = {}
        self.history: collections.deque[tuple[float, float, float, bool, int]] = collections.deque(maxlen=250)
        self._curve: collections.deque[tuple[float, float]] = collections.deque(maxlen=BLIND_LOOK)
        self._blind_sign = 0.0                 # the curve being turned blind, + = left
        self._blind_since = 0.0
        self._kappas: collections.deque[float] = collections.deque(maxlen=KAPPA_MEDIAN)
        # the board's edge ahead: (time, odometer there, side the board goes on to, deg across)
        self._edges: collections.deque[tuple[float, float, float, float]] = collections.deque(maxlen=EDGE_FRAMES)
        self._edge_sides: collections.deque[tuple[float, float]] = collections.deque(maxlen=60)
        self._edge: tuple[float, float, float] | None = None   # (m left when this command acts, side, across)
        self._corner_yaw = 0.0
        self._corner_since = 0.0
        self._corner_sign = 0.0

    def _advance(self, t_act: float) -> None:
        if self._t0 is None:
            self._t0 = t_act
            self._hist.append((t_act, self.shadow.state.pose, 0.0, 0.0))
        target = t_act - self._t0
        sh = self.shadow
        while sh.time_s < target - 1e-9:
            sh.step(min(0.005, target - sh.time_s))
            self._hist.append((self._t0 + sh.time_s, sh.state.pose, sh.state.speed_mps, sh.state.odometer_m))
        while len(self._hist) > 2 and self._hist[0][0] < t_act - HISTORY_S:
            self._hist.popleft()

    def _odo_at(self, t: float) -> float:
        h = self._hist
        for item in reversed(h):
            if item[0] <= t:
                return item[3]
        return h[0][3]

    def _pose_at(self, t: float) -> Pose:
        h = self._hist
        if t <= h[0][0]:
            return h[0][1]
        if t >= h[-1][0]:
            return h[-1][1]
        lo, hi = 0, len(h) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if h[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        (ta, a, _, _), (tb, b, _, _) = h[lo], h[hi]
        f = (t - ta) / max(tb - ta, 1e-9)
        return Pose(a.x + f * (b.x - a.x), a.y + f * (b.y - a.y), a.yaw + f * (b.yaw - a.yaw))

    # -- the pilot -------------------------------------------------------------------
    def decide(self, frame: Frame, race: RaceSnapshot) -> PilotOutput:
        now = self.clock()
        new = self.tuning.take()
        if new is not None:
            self._tune(new, frame.index)
        try:
            self.light.update(frame.full_image)
        except cv2.error:
            log.exception("light reading failed")
        if race.mode is not Mode.AUTO:
            if self.phase != Phase.IDLE:
                lap = self.lap_counter
                log.info("run %s, laps %d%s", clock_text(lap.run_s), lap.laps,
                         "".join(f", {clock_text(t)}" for t in lap.lap_times))
                self._reset()
            return PilotOutput(DriveCommand.neutral(), False, {"phase": float(Phase.IDLE)})
        lc = self.lc
        t_act = now + self.cmd_delay
        self._advance(t_act)
        t_taken = frame.arrived_at - lc.video_delay_s
        pose_taken = self._pose_at(t_taken)
        pose_act = self.shadow.state.pose
        v_now = self.shadow.state.speed_mps
        self._poses = (pose_taken, pose_act)      # for the operator's view
        if self.phase == Phase.IDLE:              # a new run
            self.lap_counter = LapCounter()
        try:
            if self.lap_counter.update(frame.image, now, self.shadow.state.odometer_m, math.degrees(pose_act.yaw)):
                log.info("lap %d: %s", self.lap_counter.laps, clock_text(self.lap_counter.lap_times[-1]))
        except cv2.error:                         # the count must never stop the drive
            log.exception("lap counter failed")
        self._target = None
        self.stats.frames += 1

        # 1. the lane in this picture, started near the remembered one
        prior = None
        if self._memory_ok(now):
            assert self.memory is not None
            m = self.memory.moved(pose_taken)
            prior = LaneTrack(m.center, m.normal, m.half_width, np.ones((len(m.center), 3), np.int8), 0.0, 0.0)
        # in a corner (turning blind through it, or the lane last seen curving away): the
        # finder may take a lone line across the view as that corner's outer side line
        turn = self._blind_sign if self._blind_sign != 0.0 else self._curve_sign(now)
        track = self.finder.find(frame.full_image, prior, turn=turn)
        self.stats.perceive_ms.append(self.finder.last_ms)
        seen = track.ok and track.reach_m >= lc.min_reach_m
        if seen:
            lane_odo = Lane(track.center, track.normal, track.half_width).to_board(pose_taken)
            if self._is_jump(lane_odo, now):
                self._jump_run += 1
                self.stats.jumps_rejected += 1
                if self._jump_run < JUMP_FRAMES:
                    seen = False
            if seen:
                self._jump_run = 0
                self._remember(lane_odo, now, self._odo_at(t_taken))
        if seen:
            self._last_seen_t = now
            self._note_curve(track, now)
            self.stats.seen += 1
            self._good_run += 1
        else:
            self._good_run = 0
            if track.ok and track.reach_m >= SHORT_CURVE_M and len(track.center) >= 3:
                # too short to drive by, but which way it goes counts: right at a 90-degree
                # corner only the lane's first cm past the corner show (2026-12-22)
                self._note_curve(track, now)

        self._edge = self._edge_rest(now, self._odo_at(t_taken))
        if self.phase == Phase.CORNER:
            try:
                self.yaw_meter.update(frame.full_image, frame.arrived_at)
            except cv2.error:                     # then the car model's turn is used
                log.exception("yaw meter failed")

        # 2. the lane where the car will be when this command lands
        lane = self.memory.moved(pose_act) if self._memory_ok(now) and self.memory is not None else None
        drive_line: FloatArray | None = None
        ahead = kmax = off = head = 0.0
        if lane is not None:
            drive_line, ahead, kmax, off, head = self._driving_line(lane)
            if len(drive_line) < 2:
                drive_line = None
        lost_for = now - self._last_seen_t

        # 3. what to do
        if self.phase in (Phase.STOPPED, Phase.CREEP):
            standing = v_now < 1e-3
            if standing and self._stand_since is None:
                self._stand_since = now
            if self._good_run >= lc.restart_frames and drive_line is not None and (
                    standing or self.phase == Phase.CREEP):
                self.phase = Phase.DRIVE
                self._creeps = 0
                self._stand_since = None
            elif self.phase == Phase.CREEP:
                return self._creep(seen, track, lane, drive_line)
            elif (standing and self._stand_since is not None and now - self._stand_since > LOOK_S
                    and (lane is not None or self._blind_sign != 0.0) and self._creeps < MAX_CREEPS):
                self.phase = Phase.CREEP
                self._creeps += 1
                self._creep_from = self.shadow.state.odometer_m
                return self._creep(seen, track, lane, drive_line)
            else:
                if self._creeps >= MAX_CREEPS and standing and not self.finished:
                    self.finished = True
                    self.stop_reason = "lane not found again"
                return self._out(DriveCommand.neutral(), seen, track, lane, None)
        if self._corner_turn(now, seen, track, pose_taken, pose_act):
            return self._turn_blind(seen, track, lane)
        if self.phase == Phase.BLIND and not (self._good_run >= lc.restart_frames and drive_line is not None):
            if now - self._blind_since > BLIND_MAX_S:
                return self._stop(seen, track, lane)
            return self._turn_blind(seen, track, lane)
        if (not seen and lost_for >= lc.lost_slow_s) or drive_line is None:
            # (seen, but no line to drive: the car will be past the short corner lane seen)
            sign = self._curve_sign(now)
            if sign != 0.0:                       # lost in a curve: turn on, do not stop
                self.phase = Phase.BLIND
                self._blind_sign, self._blind_since = sign, now
                return self._turn_blind(seen, track, lane)
        if drive_line is None or ahead < 0.02:
            if lost_for > lc.lost_stop_s or drive_line is None:
                return self._stop(seen, track, lane)
        if seen:
            self.phase = Phase.DRIVE
            self._blind_sign = 0.0
        elif lost_for < lc.lost_slow_s:
            self.phase = Phase.MEMORY
            self.stats.memory += 1
        elif lost_for < lc.lost_stop_s:
            self.phase = Phase.CRAWL
            self.stats.memory += 1
        else:
            return self._stop(seen, track, lane)

        assert drive_line is not None
        v_goal = self._speed(ahead, kmax)
        if self._edge is not None and self._edge[2] >= EDGE_SLANT_DEG and (
                self._edge[0] <= lc.corner_turn_m + lc.corner_slow_m):
            v_goal = lc.speed_min_mps                 # a corner comes: slow down before it
        elif lc.corner_turn_m > 0 and self._on_straight():
            v_goal = lc.speed_max_mps                 # no corner within the delay's reach
        if self.phase == Phase.CRAWL:
            v_goal = lc.speed_min_mps
        dt = 1.0 / max(self.cfg.camera.fps, 1.0)
        self._v_cmd = min(v_goal, self._v_cmd + ACCEL_MPS2 * dt) if v_goal > self._v_cmd else v_goal
        self._v_cmd = max(self._v_cmd, lc.speed_min_mps)
        self._kappas.append(self._pursuit(drive_line, max(v_now, self._v_cmd)))
        kappa = float(np.median(self._kappas))
        steering = self.model.steering_for(kappa)
        throttle = self.model.throttle_for_speed(self._v_cmd)
        # standing, or only just rolling: enough to break away (stiction). The model
        # rolls at once, the real car only after the command delay, so keep the kick on
        # until the model has been rolling for KICK_S
        if v_now < 0.02:
            self._rolling_since = None
        elif self._rolling_since is None:
            self._rolling_since = now
        if self._rolling_since is None or now - self._rolling_since < KICK_S:
            throttle = max(throttle, self.model.go_throttle)
        throttle = max(throttle, self.cfg.simcar.keep_rolling_pct + 1.0)
        cmd = DriveCommand(steering, throttle)
        out = self._out(cmd, seen, track, lane, drive_line)
        out.debug.update({"offset_cm": off * 100.0, "heading_deg": math.degrees(head),
                          "level": ahead * 100.0})
        return out

    def _tune(self, values: dict[str, float | str], frame: int) -> None:
        """Settings changed on the window's sliders: used from this frame on."""
        for section in (self.cfg.live, self.cfg.lane):
            for key, v in values.items():
                if getattr(section, key, v) != v:
                    self.tuned.append((frame, key, v))
        self.cfg = self.tuning.apply(self.cfg, values)
        self.lc = self.cfg.live
        self.finder.tune(self.cfg.lane, self.lc.line_contrast, self.lc.middle_gap_max_m)
        if self.lc.corner_turn_m <= 0:            # edge corners switched off
            self._edges.clear()
            self._edge_sides.clear()

    def on_mouse(self, event: int, x: int, y: int, flags: int) -> None:
        self.tuning.on_mouse(event, x, y, flags)

    def settings_report(self) -> str:
        """What was changed on the sliders in this run ('' = nothing)."""
        if not self.tuned:
            return ""
        left = self.tuning.summary() or "(all back at the config file's values)"
        return ("to keep these settings, put them in the config file:\n" + left + "\n\nchanges, by frame:\n"
                + "\n".join(f"{f} {k} {v}" for f, k, v in self.tuned) + "\n")

    # -- corners at the board's edge ----------------------------------------------------
    def _edge_rest(self, now: float, odo_taken: float) -> tuple[float, float, float] | None:
        """The board's edge ahead, over the last frames: (distance left when the command sent
        now takes effect, side the board goes on to, degrees across the view), or None."""
        if self.lc.corner_turn_m <= 0:
            return None
        e = self.finder.edge_ahead()
        if e is not None:
            # the side can be misread: one this board does not have counts as unclear
            side = 0.0 if e[1] == {"right": 1.0, "left": -1.0}.get(self.lc.corner_side) else e[1]
            self._edges.append((now, odo_taken + e[0], side, e[2]))
            if side != 0.0:
                self._edge_sides.append((now, side))
        last = [x for x in self._edges if now - x[0] <= EDGE_MAX_S]
        if len(last) < EDGE_MIN:
            return None
        sides = [s for t, s in self._edge_sides if now - t <= EDGE_SIDE_S]
        lean = sum(sides)
        side = math.copysign(1.0, lean) if len(sides) >= EDGE_MIN and abs(lean) >= 0.6 * len(sides) else 0.0
        return (float(np.median([x[1] for x in last])) - self.shadow.state.odometer_m, side,
                float(np.median([x[3] for x in last])))

    def _corner_turn(self, now: float, seen: bool, track: LaneTrack, taken: Pose, act: Pose) -> bool:
        """Start, hold or end the full-lock turn of a corner at the board's edge."""
        if self.phase != Phase.CORNER:
            e = self._edge
            if (e is None or e[1] == 0.0 or e[2] < EDGE_ACROSS_DEG or e[0] > self.lc.corner_turn_m
                    or self.phase in (Phase.STOPPED, Phase.CREEP, Phase.IDLE)):
                return False
            if e[0] < self.lc.corner_turn_m - EDGE_SUDDEN_M and self._curve_sign(now) != e[1]:
                return False                          # an edge suddenly this close (beside the board, or
                #                                       misread) is not a corner that was driven up to
            self.phase = Phase.CORNER
            self._corner_sign = self._blind_sign = e[1]
            self._corner_since, self._corner_yaw = now, act.yaw
            self.yaw_meter.start()
            return True
        if now - self._corner_since > BLIND_MAX_S:
            self.phase = Phase.BLIND                  # its own time limit has long passed: stops
            self._blind_since = self._corner_since
            return False
        turned = math.degrees(taken.yaw - self._corner_yaw) * self._corner_sign
        coming = math.degrees(act.yaw - self._corner_yaw) * self._corner_sign
        if self.yaw_meter.ok:
            # the real car turns faster or slower than the model (battery, floor): go by the video
            real = math.degrees(self.yaw_meter.turned) * self._corner_sign
            rate = math.degrees(self.yaw_meter.rate) * self._corner_sign
            if real > CORNER_REAL_DEG and rate > 0.0:      # the turn shows in the picture
                turned, coming = real, real + rate * self.lc.latency_s
                if coming > CORNER_OVER_DEG and not seen:
                    self.phase = Phase.BLIND
                    self._blind_since = -1e9               # out of time: decide() stops the car ...
                    self._blind_sign = -self._corner_sign  # ... and looks back the other way
                    return False
        if self._good_run < self.lc.restart_frames or not seen or len(track.center) < 3:
            return True
        v = track.center[min(4, len(track.center) - 1)] - track.center[0]
        points = math.degrees(math.atan2(v[1], v[0])) * self._corner_sign     # + = into the turn
        # the model may be wrong about how far the car turned: a lane straight ahead with no
        # edge near, once the turn has had time to show in the picture, ends it as well; so
        # does any lane once the turn already commanded should bring the car round
        open_ahead = (self._edge is None or self._edge[2] < EDGE_SLANT_DEG
                      or self._edge[0] > self.lc.corner_turn_m + self.lc.corner_slow_m)
        clear = open_ahead and (coming >= CORNER_FULL_DEG or (
            abs(points) < STRAIGHT_DEG and now - self._corner_since > self.lc.latency_s + CORNER_CLEAR_S))
        if not clear and (turned < CORNER_YAW_DEG or points < -CORNER_LANE_DEG):
            return True                               # not round yet, or still the stretch before the corner
        self.phase = Phase.DRIVE
        self._blind_sign = 0.0
        self._edges.clear()
        self._edge_sides.clear()
        return False

    def _on_straight(self) -> bool:
        """Lane seen in the last frames and running straight on, the wheel near the middle."""
        if self._good_run < self.lc.restart_frames or not self._curve or len(self._kappas) < KAPPA_MEDIAN:
            return False
        bend = float(np.median([a for _, a in list(self._curve)[-KAPPA_MEDIAN:]]))
        return abs(bend) < STRAIGHT_DEG and abs(float(np.median(self._kappas))) < STRAIGHT_KAPPA * self.k_car

    # -- pieces -----------------------------------------------------------------------
    def _note_curve(self, track: LaneTrack, now: float) -> None:
        """Which way the lane goes at the far end of what is seen, against the car (deg, + = left)."""
        c = track.center
        v = c[-1] - c[max(0, len(c) - 4)]
        a = math.degrees(math.atan2(v[1], v[0]))
        if abs(a) <= 150.0:                           # pointing back at the car: which side is unclear
            self._curve.append((now, a))

    def _curve_sign(self, now: float) -> float:
        """The side of the curve the car was in when it lost the lane; 0 = it was not in one."""
        last = [a for t, a in self._curve if t >= self._last_seen_t - BLIND_LOOK_S]
        if not last or now - self._last_seen_t > BLIND_LOOK_S:
            return 0.0
        turn = float(np.median(last))
        if abs(turn) > BLIND_DEG:
            return math.copysign(1.0, turn)
        kappa = float(np.median(self._kappas)) if self._kappas else 0.0
        return math.copysign(1.0, kappa) if abs(kappa) > BLIND_KAPPA * self.k_car else 0.0

    def _turn_blind(self, seen: bool, track: LaneTrack, lane: Lane | None) -> PilotOutput:
        """Lane lost in a curve: keep turning into it as hard as the car can, at crawl."""
        self._kappas.clear()
        self._v_cmd = self.lc.speed_min_mps
        self.stats.memory += 1
        throttle = max(self.model.throttle_for_speed(self._v_cmd), self.cfg.simcar.keep_rolling_pct + 1.0)
        if self.shadow.state.speed_mps < 0.02:
            throttle = max(throttle, self.model.go_throttle)
        return self._out(DriveCommand(self.model.steering_for(self._blind_sign * 1e3), throttle),
                         seen, track, lane, None)

    def _memory_ok(self, now: float) -> bool:
        return (self.memory is not None and now - self.memory_t < MEMORY_MAX_S
                and self.shadow.state.odometer_m - self.memory_odo < MEMORY_M)

    def _creep(self, seen: bool, track: LaneTrack, lane: Lane | None,
               line: FloatArray | None) -> PilotOutput:
        """A short slow move toward the remembered lane, then stop and look again."""
        if self.shadow.state.odometer_m - self._creep_from >= CREEP_M:
            self.phase = Phase.STOPPED
            self._stand_since = None
            return self._out(DriveCommand.neutral(), seen, track, lane, None)
        if self._blind_sign != 0.0:               # stopped out of a curve: look on into it
            kappa = self._blind_sign * 1e3
        else:
            kappa = self._pursuit(line, self.lc.speed_min_mps) if line is not None else 0.0
        cmd = DriveCommand(self.model.steering_for(kappa), self.model.go_throttle)
        return self._out(cmd, seen, track, lane, line)

    def _is_jump(self, lane: Lane, now: float) -> bool:
        if self.memory is None or now - self.memory_t > 0.6:
            return False
        near = lane.center[lane.arc <= 0.12]
        if len(near) < 3:
            return False
        d = _poly_dist(near, self.memory.center)
        return float(np.median(d)) > JUMP_M

    def _remember(self, lane: Lane, now: float, odo: float) -> None:
        """Keep this lane; where the old one went on further and agrees, keep its tail."""
        old = self.memory
        if old is not None and now - self.memory_t < 0.5 and len(old.center) > 3:
            end = lane.center[-1]
            d = np.linalg.norm(old.center - end, axis=1)
            j = int(np.argmin(d))
            if d[j] < 0.01 and j < len(old.center) - 2:
                tail = slice(j + 1, None)
                lane = Lane(np.vstack([lane.center, old.center[tail]]),
                            np.vstack([lane.normal, old.normal[tail]]),
                            np.concatenate([lane.half_width, old.half_width[tail]]))
        self.memory = lane
        self.memory_t = now
        self.memory_odo = odo

    def _driving_line(self, lane: Lane) -> tuple[FloatArray, float, float, float, float]:
        """A smooth line inside the corridor the car's body allows, from the car on.

        Returns (points, seen length ahead of the car, max curvature ahead, offset of the
        car from the lane middle (+ = left of it), heading error)."""
        lc = self.lc
        c, n, w = lane.center, lane.normal, lane.half_width
        # start where the lane passes the car (the predicted pose is the origin)
        d = np.linalg.norm(c, axis=1)
        i0 = int(np.argmin(np.where(c[:, 0] > -0.05, d, np.inf)))
        c, n, w = c[i0:], n[i0:], w[i0:]
        if len(c) < 2:
            return np.zeros((0, 2)), 0.0, 0.0, 0.0, 0.0
        tan = c[min(1, len(c) - 1)] - c[0]
        head = math.atan2(tan[1], tan[0])
        off = float(-(c[0] * n[0]).sum())        # car (origin) relative to the middle, + = left
        line_w = self.cfg.lane.line_width_m
        room = np.maximum(w - lc.car_half_width_m - lc.line_margin_m - line_w / 2.0, 0.003)
        # the straightest line in the corridor (a racing line: outside, inside, outside);
        # it starts where the car is, but may move away from it over the first few cm
        o = np.clip(np.full(len(c), off), -room, room)
        anchor = np.exp(-self._arc_of(c) / ANCHOR_M)          # 1 at the car, fading out
        o_car = float(np.clip(off, -room[0] - 0.02, room[0] + 0.02))
        for _ in range(BAND_ITERS):
            p = c + o[:, None] * n
            q = p.copy()
            q[1:-1] = 0.5 * p[1:-1] + 0.25 * (p[:-2] + p[2:])
            q[-1] = 0.5 * p[-1] + 0.5 * p[-2]
            o_new = ((q - c) * n).sum(axis=1)
            o_new = anchor * o_car + (1.0 - anchor) * o_new
            o = np.clip(o_new, -room, room)
        p = c + o[:, None] * n
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        # curvature of the driving line (over 3 cm chords)
        kmax = 0.0
        if len(p) >= 7:
            hd = np.unwrap(np.arctan2(np.diff(p[:, 1]), np.diff(p[:, 0])))
            k = np.abs(hd[3:] - hd[:-3]) / 0.03
            look = arc[1:-3] <= max(0.15, self._v_cmd * lc.latency_s + 0.10)
            if look.any():
                kmax = float(np.max(k[look[:len(k)]]))
        return p, float(arc[-1]), kmax, off, head

    @staticmethod
    def _arc_of(pts: FloatArray) -> FloatArray:
        return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])

    def _speed(self, ahead: float, kmax: float) -> float:
        lc = self.lc
        # keep aiming at lane that was seen, after the delay that is still to come
        v_reach = (ahead - lc.lookahead_m - lc.reach_margin_m) / max(lc.lookahead_s + 0.25, 1e-3)
        v_bend = math.sqrt(lc.lat_accel_mps2 / kmax) if kmax > 1e-3 else lc.speed_max_mps
        if kmax > TOO_TIGHT * self.k_car:
            v_bend = lc.speed_min_mps
        return float(np.clip(min(v_reach, v_bend, lc.speed_max_mps), lc.speed_min_mps, lc.speed_max_mps))

    def _pursuit(self, line: FloatArray, v: float) -> float:
        lc = self.lc
        ld = lc.lookahead_m + v * lc.lookahead_s
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        x, y = np.interp(min(ld, arc[-1]), arc, line[:, 0]), np.interp(min(ld, arc[-1]), arc, line[:, 1])
        if arc[-1] < ld and len(line) >= 2:        # past the seen lane: carry on its last direction
            t = line[-1] - line[-2]
            t = t / max(float(np.linalg.norm(t)), 1e-9)
            x, y = line[-1] + t * (ld - arc[-1])
        self._target = (float(x), float(y))
        d2 = x * x + y * y
        if d2 < 1e-6:
            return 0.0
        kappa = 2.0 * y / d2
        k_lim = math.radians(lc.max_turn_rate_dps) / max(v, 0.05)
        return float(np.clip(kappa, -k_lim, k_lim))

    def _stop(self, seen: bool, track: LaneTrack, lane: Lane | None) -> PilotOutput:
        if self.phase != Phase.STOPPED:
            self.stats.stops += 1
            self.stops.append(self.stats.frames)
        self.phase = Phase.STOPPED
        self._stand_since = None
        self._v_cmd = 0.0
        self._kappas.clear()
        return self._out(DriveCommand.neutral(), seen, track, lane, None)

    def _out(self, cmd: DriveCommand, seen: bool, track: LaneTrack, lane: Lane | None,
             line: FloatArray | None) -> PilotOutput:
        self.shadow.send(cmd)
        now = self.clock()
        poses = getattr(self, "_poses", (None, None))
        self.view = {"track": track, "lane": lane, "line": line, "phase": self.phase, "cmd": cmd,
                     "pose_taken": poses[0], "pose_act": poses[1], "target": getattr(self, "_target", None),
                     "sample": getattr(self.finder, "last_sample", None),
                     "mode": getattr(self.finder, "last_mode", ""), "finder_ms": self.finder.last_ms,
                     "v": self.shadow.state.speed_mps, "kappa": self.model.curvature_of(cmd.steering),
                     "lost_for": now - self._last_seen_t, "blind": self._blind_sign,
                     "edge": self._edge,
                     "jumps": self.stats.jumps_rejected, "seen": seen}
        self.history.append((now, cmd.steering, cmd.speed, seen, int(self.phase)))
        return PilotOutput(cmd, seen, {"phase": float(self.phase), "stops": float(self.stats.stops),
                                       "level": 0.0})

    # -- the operator's screen ---------------------------------------------------------
    def draw(self, image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        """What the pilot sees and decides: camera, top-down view, numbers (telemetry.live_view)."""
        from rc_autodrive.telemetry.live_view import draw_live_view
        try:
            return draw_live_view(self, image)
        except Exception:                 # a drawing fault must never stop the drive
            log.exception("live view failed")
            return image.copy()
