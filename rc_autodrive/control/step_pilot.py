"""Stop-and-go pilot (``step.enabled``): look while standing, then drive a stretch blind.

The continuous pilot (lane_pilot.py) steers on frames that are ~0.7 s old
(WiFi video + command delay) and keeps turning into corners too late. This
pilot takes the delay out of the loop instead of predicting it:

1. **Settle.** Throttle 0. Wait until a frame arrives that was taken after
   the car stopped: ``pilot.latency_s + step.settle_s`` after the stop
   command, and the floor not moving between ``step.still_frames`` frames.
2. **Plan.** On that sharp, still frame find the line (the same detector and
   far preview as the continuous pilot), project it onto the floor, and plan
   a pure-pursuit drive along it from where the car stands. The stretch is
   ``step.step_frac`` of how far the line is seen (short in sharp bends,
   long on straights), between ``min_step_m`` and ``max_step_m``.
3. **Pre-steer.** Turn the wheel to the first steering with throttle 0.
4. **Drive blind.** Play the planned steering by distance travelled
   (time x the speed model ``car.speed_curve``), through the measured
   steering table (``car.steer_curve_*``). Then stop and go back to 1.

The frames that arrive while driving are not used for steering: they are
late anyway. Line not seen on the plan frame: a few short steps the way the
car was last turning, then it waits, standing, until the line shows again.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.config import CameraConfig, CarConfig, PilotConfig, StepConfig
from rc_autodrive.control.pilot import PilotOutput
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.models import STEERING_STRAIGHT, DriveCommand, Frame, Mode
from rc_autodrive.perception.far_line import extend_far
from rc_autodrive.perception.lane import CenterLineDetector, LaneGeometry, to_ground, to_image

__all__ = ["StepPilot", "StepPlan", "plan_step", "order_path"]

MOTION_DIFF = 1.0     # mean gray change of the near floor between frames above this = moving (as LanePilot)
DS_M = 0.005          # plan resolution along the path
CHAIN_HOP_M = 0.06    # line points further apart than this are not one line
HARD_TURN = 0.6        # a planned curvature this share of full lock or more is hard turning
ODO_FIT_M = 0.008      # odometry: the lines must match this well (median distance)...
ODO_SHARP_M = 0.004    # ...and a 25 % other distance / 0.3 other curve gain must fit this much worse
ODO_RATE = 0.4         # share of a new measurement taken into the learned speed and curve gains
CHAIN_TURN_DEG = 60.0  # a line point turning the line more than this is another part of the track
EXTEND_M = 0.30       # the path continues straight past its last seen point this far (look-ahead only)

SEED = np.stack([np.linspace(0.0, 0.04, 5), np.zeros(5)], axis=1)   # 'the line runs straight on from the car'

# phases, also shown in the debug values (step_phase)
SETTLE, STEER, DRIVE = 0, 1, 2


@dataclass(frozen=True)
class StepPlan:
    """One blind stretch: the steering to hold over each DS_M of it."""

    steering: tuple[float, ...]       # command 0..100 per DS_M of travel
    kappa: tuple[float, ...]          # planned path curvature (1/m, left +) per DS_M
    length_m: float                   # how far to drive
    reach_m: float                    # how far along the line was seen
    path: npt.NDArray[np.float64]     # the planned car path on the floor (forward, left), for the overlay
    lost: bool = False                # a search step (no line seen)
    line: npt.NDArray[np.float64] | None = None   # the seen line it was planned on (floor, this stop's frame)

    def steering_at(self, dist_m: float) -> float:
        i = int(dist_m / DS_M)
        return self.steering[max(0, min(len(self.steering) - 1, i))]


def order_path(ground: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Floor points of the line, chained from the one nearest the car outward.

    Not sorted by forward distance: in a sharp bend the line runs across the
    view, even back toward the car.
    """
    if len(ground) < 2:
        return ground
    left = list(range(len(ground)))
    i = int(np.argmin(np.hypot(ground[:, 0], ground[:, 1])))
    out = [i]
    left.remove(i)
    while left:
        d = np.hypot(*(ground[left] - ground[out[-1]]).T)
        j = int(np.argmin(d))
        if d[j] > CHAIN_HOP_M or _sharp_turn(ground[out], ground[left[j]]):
            break
        out.append(left.pop(j))
    return ground[out]


def _sharp_turn(chain: npt.NDArray[np.float64], nxt: npt.NDArray[np.float64]) -> bool:
    """The next point turns the line by more than CHAIN_TURN_DEG: a jump to another part of the track."""
    end = chain[-1]
    hop = nxt - end
    if np.hypot(*hop) < 0.01:
        return False
    back = np.flatnonzero(np.hypot(*(chain - end).T) >= 0.02)
    if not back.size:
        return False
    d = end - chain[back[-1]]
    cos = float(np.dot(d, hop) / (np.hypot(*d) * np.hypot(*hop)))
    return cos < math.cos(math.radians(CHAIN_TURN_DEG))


def _resample(path: npt.NDArray[np.float64], step: float) -> npt.NDArray[np.float64]:
    seg = np.hypot(*np.diff(path, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    keep = np.concatenate([[True], seg > 1e-6])
    path, s = path[keep], s[keep]
    if len(path) < 2:
        return path
    t = np.arange(0.0, s[-1] + 1e-9, step)
    return np.stack([np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])], axis=1)


def _smooth(path: npt.NDArray[np.float64], window: int = 5) -> npt.NDArray[np.float64]:
    if len(path) < window:
        return path
    k = np.ones(window) / window
    pad = window // 2
    padded = np.pad(path, ((pad, pad), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, c], k, mode="valid") for c in range(2)], axis=1)


def plan_step(ground: npt.NDArray[np.float64], step: StepConfig, car: CarConfig,
              view: tuple[float, float, float] = (0.0, 9.0, math.pi), curve_gain: float = 1.0) -> StepPlan | None:
    """Pure-pursuit drive along the seen line from the standing car. None = too little line.

    ``view``: (nearest, farthest floor distance, half field of view in rad) the camera
    sees. The stretch ends where at least ``step.min_visible_m`` of the line seen now is
    still in view, so the next standing frame finds it again (in a bend the line
    leaves the picture sideways). ``curve_gain``: how much harder than the steering
    table the car turned on the last stretches (learned, ``odometry``).
    """
    line = order_path(ground)
    if len(line) < 3:
        return None
    line = _smooth(_resample(line, DS_M))
    if len(line) < 3:
        return None
    reach = float(np.hypot(*line[0]) + np.sum(np.hypot(*np.diff(line, axis=0).T)))
    length = min(step.max_step_m, max(step.min_step_m, step.step_frac * reach))
    # continue straight past the last seen point along its last few cm (look-ahead only)
    tail = line[-min(len(line), 8):]
    d = tail[-1] - tail[0]
    d = d / max(float(np.hypot(*d)), 1e-9)
    ext = line[-1] + np.outer(np.arange(1, int(EXTEND_M / DS_M) + 1) * DS_M, d)
    path = np.vstack([line, ext])

    kmax = math.tan(car.lock_rad()) / car.wheelbase_m
    x = y = yaw = 0.0
    k_idx = 0
    kappas: list[float] = []
    poses = [(0.0, 0.0)]
    yaws = [0.0]
    for _ in range(max(1, int(round(length / DS_M)))):
        c, s = math.cos(yaw), math.sin(yaw)
        rx = (path[:, 0] - x) * c + (path[:, 1] - y) * s
        ry = -(path[:, 0] - x) * s + (path[:, 1] - y) * c
        dist = np.hypot(rx, ry)
        ok = np.flatnonzero((np.arange(len(path)) >= k_idx) & (rx > 0) & (dist >= step.lookahead_m))
        k_idx = int(ok[0]) if ok.size else len(path) - 1
        tx, ty = float(rx[k_idx]), float(ry[k_idx])
        kappa = max(-kmax, min(kmax, 2.0 * ty / max(tx * tx + ty * ty, 1e-6)))
        kappas.append(kappa)
        yaw_mid = yaw + 0.5 * kappa * DS_M
        x += DS_M * math.cos(yaw_mid)
        y += DS_M * math.sin(yaw_mid)
        yaw += kappa * DS_M
        poses.append((x, y))
        yaws.append(yaw)
    # Hard turning (near full lock) is where the steering table is least sure and the
    # car can't do more: at most hard_turn_m of it per stretch, then look again.
    hard = np.cumsum(np.abs(np.array(kappas)) >= HARD_TURN * kmax)
    over = np.flatnonzero(hard > step.hard_turn_m / DS_M)
    if over.size:
        poses, yaws, kappas = poses[:over[0] + 1], yaws[:over[0] + 1], kappas[:over[0]]
    n = _visible_end(line, np.array(poses), np.array(yaws), view, step)
    poses, kappas = poses[:n + 1], kappas[:n]
    length = n * DS_M
    ks = np.array(kappas)
    if len(ks) >= 3:                                   # one-sample wiggles are noise, not the line
        ks = np.convolve(np.pad(ks, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    steering = tuple(_steering(float(k) / curve_gain, car) for k in ks)
    return StepPlan(steering, tuple(float(k) for k in ks), length, reach, np.array(poses), line=line)


def _visible_end(line: npt.NDArray[np.float64], poses: npt.NDArray[np.float64],
                 yaws: npt.NDArray[np.float64], view: tuple[float, float, float], step: StepConfig) -> int:
    """The furthest pose index (from min_step_m on) from where the next min_visible_m of the line is in view.

    The next part of the line: from the point nearest that pose on, so a far piece of
    line that stays in view does not count when the part right ahead has left it.
    """
    near, far, half = view
    need = max(2, int(round(step.min_visible_m / DS_M)))
    n_min = max(1, min(len(poses) - 1, int(round(step.min_step_m / DS_M))))
    for n in range(len(poses) - 1, n_min - 1, -1):
        (x, y), yaw = poses[n], float(yaws[n])
        c, s = math.cos(yaw), math.sin(yaw)
        fx = (line[:, 0] - x) * c + (line[:, 1] - y) * s
        fy = -(line[:, 0] - x) * s + (line[:, 1] - y) * c
        i = int(np.argmin(np.hypot(fx, fy)))
        ahead = np.flatnonzero(fx[i:] >= near)           # the camera sees the floor only from `near` on
        if not ahead.size:
            continue
        j = i + int(ahead[0])
        if len(line) - j < need:
            continue                                    # past the end of the line seen now
        sx, sy = fx[j:j + need], fy[j:j + need]
        seen = (sx <= far) & (np.abs(np.arctan2(sy, sx)) <= half)
        if np.count_nonzero(seen) >= 0.7 * need:
            return n
    return n_min


def _poses(kappas: npt.NDArray[np.float64], ds: float) -> npt.NDArray[np.float64]:
    """End pose (x, y, yaw) after driving these curvatures, each over ``ds``."""
    yaw = np.concatenate([[0.0], np.cumsum(kappas * ds)])
    mid = 0.5 * (yaw[:-1] + yaw[1:])
    return np.array([float(np.sum(ds * np.cos(mid))), float(np.sum(ds * np.sin(mid))), float(yaw[-1])])


def odometry(plan: StepPlan, new_line: npt.NDArray[np.float64]) -> tuple[float | None, float | None]:
    """How far and how hard the car really went on ``plan``, from where the line is seen now.

    The line seen at the next stop is fitted onto the line the plan was made on,
    over end poses of the planned stretch driven (distance x s, curvature x g).
    Returns (s, g); either is None where the line does not pin it down (on a
    straight the distance along the line cannot be told, with little turning the
    curvature gain cannot). Real car: the speed curve and the steering table at
    this throttle come from few measurements; each stop corrects them.
    """
    old = plan.line
    if old is None or plan.lost or len(old) < 10 or len(new_line) < 10:
        return None, None
    ks = np.asarray(plan.kappa)
    ss = np.arange(0.5, 2.001, 0.05)
    gs = np.arange(0.6, 1.601, 0.1)
    cost = np.full((len(ss), len(gs)), np.inf)
    for a, s in enumerate(ss):
        for b, g in enumerate(gs):
            x, y, yaw = _poses(ks * g, DS_M * s)
            c, sn = math.cos(yaw), math.sin(yaw)
            px = x + new_line[:, 0] * c - new_line[:, 1] * sn
            py = y + new_line[:, 0] * sn + new_line[:, 1] * c
            d = np.hypot(px[:, None] - old[None, :, 0], py[:, None] - old[None, :, 1])
            j = np.argmin(d, axis=1)
            inside = (j > 0) & (j < len(old) - 1)          # only where the old line is there to compare
            if np.count_nonzero(inside) >= 6:
                cost[a, b] = float(np.median(d[np.arange(len(j)), j][inside]))
    if not np.isfinite(cost).any():
        return None, None
    a, b = np.unravel_index(int(np.argmin(cost)), cost.shape)
    best = cost[a, b]
    if best > ODO_FIT_M:
        return None, None

    def sharp(profile: npt.NDArray[np.float64], i: int, span: int) -> bool:
        lo, hi = profile[max(0, i - span)], profile[min(len(profile) - 1, i + span)]
        return bool(i - span >= 0 and i + span < len(profile)
                    and min(lo, hi) > best + ODO_SHARP_M)

    s = float(ss[a]) if sharp(cost[:, b], int(a), 5) else None      # +-25 % worse fit
    g = float(gs[b]) if abs(sum(ks) * DS_M) > math.radians(15) and sharp(cost[a, :], int(b), 3) else None
    return s, g


def _steering(kappa: float, car: CarConfig) -> float:
    """The command that drives this curvature, through the measured steering table."""
    return max(0.0, min(100.0, car.steering_for(math.atan(car.wheelbase_m * kappa))))


class StepPilot:
    def __init__(self, cfg: PilotConfig, step: StepConfig, cam: CameraConfig, car: CarConfig,
                 timed_settle: bool = False, ramp_pct_per_s: float = 0.0) -> None:
        """``timed_settle``: trust the wait alone, no still-frame check (the simulator: its
        camera noise and shake move the picture as much as driving does, and its delay is exact).
        ``ramp_pct_per_s``: the throttle ramp the command sender applies (safety.throttle_ramp_pct_per_s;
        0 = none), so a stretch's distance counts the slow start."""
        self._cfg = cfg
        self._ramp = ramp_pct_per_s
        self._timed = timed_settle
        self._step = step
        self._cam = cam
        self._car = car
        self._detector = CenterLineDetector(cfg, cam)
        # what the camera sees of the floor: from the picture's bottom edge to far_max_m, within the side margin
        w, h = 320, 180
        bottom = to_ground(np.array([[w / 2, h - 1.0]]), cam, w, h)
        self._view = (float(bottom[0, 0]) if len(bottom) else 0.03,
                      max(cfg.far_max_m, cfg.pursuit_max_fit_m),
                      math.radians(cam.hfov_deg) / 2 * step.view_margin)
        self._phase = SETTLE
        self._t_stop = -math.inf        # when throttle 0 was commanded
        self._t_phase = 0.0             # when the current phase began
        self._still = 0                 # still frames in a row since settling
        self._moved = False             # a frame since the stop showed the car moving
        self._wheel = STEERING_STRAIGHT # the steering last sent
        self._presteer = 0.0            # this stretch's wheel pre-turn time
        self._prev_floor: npt.NDArray[np.float32] | None = None
        self._plan: StepPlan | None = None
        self._speed = 0.0
        self._last_turn = 0.0           # -1 left, +1 right: the way the last plan ended turning
        self._lost_steps = 0
        self._settle_start: float | None = None
        self._geo: LaneGeometry | None = None
        self.speed_gain = 1.0           # real distance / the speed model's, learned at each stop
        self.curve_gain = 1.0           # real curvature / the steering table's, learned likewise
        self._speed_measured = False    # stretches stay short (step.first_step_m) until then
        self.steps = 0                  # stretches driven (shown / tests)
        self.far_m: float | None = None

    # -- public ------------------------------------------------------------------------------

    def decide(self, frame: Frame, race: RaceSnapshot, now: float | None = None) -> PilotOutput:
        now = frame.arrived_at if now is None else now
        moving = self._floor_moves(frame)
        if race.mode is not Mode.AUTO:
            self._stop(now)            # whenever auto starts again: plan on a fresh standing frame
            return self._out(DriveCommand.neutral(), now)
        if self._phase == DRIVE:
            assert self._plan is not None
            dist = self._driven(now)
            if dist < self._plan.length_m:
                return self._out(DriveCommand(self._plan.steering_at(dist), self._speed), now)
            self._stop(now)
        if self._phase == STEER:
            assert self._plan is not None
            if now - self._t_phase >= self._presteer:
                self._phase, self._t_phase = DRIVE, now
                return self._out(DriveCommand(self._plan.steering_at(0.0), self._speed), now)
            return self._out(DriveCommand(self._plan.steering_at(0.0), 0.0), now)
        return self._settle(frame, race, now, moving)

    # -- phases ------------------------------------------------------------------------------

    def _stop(self, now: float) -> None:
        if self._phase != SETTLE:
            self._t_stop = now
        self._phase, self._t_phase, self._still = SETTLE, now, 0
        self._settle_start = None
        self._moved = False

    def _settle(self, frame: Frame, race: RaceSnapshot, now: float, moving: bool) -> PilotOutput:
        """Throttle 0 until a frame shows the car standing; then plan on it."""
        step = self._step
        hold = self._plan.steering[-1] if self._plan is not None else STEERING_STRAIGHT
        if frame.arrived_at > self._t_stop and moving:
            self._moved = True
        if frame.arrived_at < self._t_stop + self._cfg.latency_s:
            return self._out(DriveCommand(hold, 0.0), now)          # this frame was taken before the stop
        self._still = 0 if moving else self._still + 1
        # Frames that showed the car moving and now show it standing: it has stopped, plan
        # at once. No motion seen since the stop (a tiny stretch, a dark floor): wait the
        # safety margin settle_s as well. The simulator: the delay is exact, no margin.
        if not self._timed and not self._moved and frame.arrived_at < self._t_stop + self._cfg.latency_s + step.settle_s:
            return self._out(DriveCommand(hold, 0.0), now)
        if self._settle_start is None:
            self._settle_start = now
        timed_out = self._timed or now - self._settle_start > step.settle_timeout_s
        if self._still < step.still_frames and not timed_out:
            return self._out(DriveCommand(hold, 0.0), now)
        plan = self._make_plan(frame, race)
        if plan is None:
            return self._out(DriveCommand(hold, 0.0), now, line_found=False)   # stand and keep looking
        self._plan = plan
        self.steps += 1
        self._phase, self._t_phase = STEER, now
        # the servo needs the pre-turn only for a big wheel change (full time from 25 % of the range)
        self._presteer = step.presteer_s * min(1.0, abs(plan.steering_at(0.0) - self._wheel) / 25.0)
        return self._out(DriveCommand(plan.steering_at(0.0), 0.0), now, line_found=not plan.lost)

    def _driven(self, now: float) -> float:
        """Floor distance since the throttle went on (speed model, throttle ramp, after the start lag)."""
        t = max(0.0, now - self._t_phase - self._step.start_lag_s)
        v_full = self._car.speed_mps(self._speed) * self.speed_gain
        if self._ramp <= 0 or t <= 0:
            return v_full * t
        t_ramp = self._speed / self._ramp                    # time the sender takes to reach the throttle
        tau = np.linspace(0.0, min(t, t_ramp), 16)
        v = np.array([self._car.speed_mps(self._ramp * x) for x in tau]) * self.speed_gain
        dist = float(np.trapezoid(v, tau)) if hasattr(np, "trapezoid") else float(np.trapz(v, tau))
        return dist + v_full * max(0.0, t - t_ramp)

    # -- planning ----------------------------------------------------------------------------

    def _make_plan(self, frame: Frame, race: RaceSnapshot) -> StepPlan | None:
        step, cfg = self._step, self._cfg
        self._speed = float(step.speed or race.turn_speed)
        geo = self._detector.detect(frame.image, step.max_step_m)
        self._geo = geo
        ground = self.line_on_floor(frame, geo)
        if ground is not None and step.learn and self._plan is not None:
            self._learn(self._plan, ground)
        if step.learn and not self._speed_measured:
            step = dataclasses.replace(step, max_step_m=min(step.max_step_m, step.first_step_m))
        plan = plan_step(ground, step, self._car, self._view, self.curve_gain) if ground is not None else None
        if plan is not None:
            self._lost_steps = 0
            end = float(np.mean(plan.kappa[-max(1, len(plan.kappa) // 3):]))
            if abs(end) > cfg.curv_straight:
                self._last_turn = -math.copysign(1.0, end)          # kappa left + -> turn -1 (left)
            else:
                self._last_turn = 0.0
            return plan
        # No line: the line most likely left the view on the inside of a bend.
        # Creep a little further along where it was seen last (the line remembered from
        # the last plan, moved by the stretch driven since), a few times; then turn on the
        # spot-ish (short full-lock creeps) toward the side it was last on; then stand and wait.
        if self._lost_steps >= 2 * step.lost_steps:
            return None
        remembered = self._remembered_line()
        if remembered is not None and len(remembered):
            side = float(np.mean(remembered[:, 1]))             # + = the line is to the left
            if abs(side) > 0.01:
                self._last_turn = -math.copysign(1.0, side)
        if remembered is not None and self._lost_steps < step.lost_steps:
            short = dataclasses.replace(step, max_step_m=step.lost_step_m, min_step_m=step.lost_step_m)
            plan = plan_step(remembered, short, self._car, (0.0, 9.0, math.pi), self.curve_gain)
            if plan is not None:
                self._lost_steps += 1
                return dataclasses.replace(plan, lost=True)
        if not self._last_turn:
            return None
        self._lost_steps += 1
        wheel = STEERING_STRAIGHT + 50.0 * self._last_turn
        n = max(1, int(round(step.lost_step_m / DS_M)))
        lock = math.tan(self._car.wheel_rad(wheel)) / self._car.wheelbase_m
        return StepPlan((wheel,) * n, (lock,) * n, step.lost_step_m, 0.0, np.zeros((1, 2)), lost=True)

    def _remembered_line(self) -> npt.NDArray[np.float64] | None:
        """The last plan's line as seen from where its stretch should have taken the car."""
        last = self._plan
        if last is None or last.line is None:
            return None
        x, y, yaw = _poses(np.asarray(last.kappa), DS_M)        # the stretch as planned
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = last.line[:, 0] - x, last.line[:, 1] - y
        line = np.stack([dx * c + dy * s, -dx * s + dy * c], axis=1)
        i = int(np.argmin(np.hypot(line[:, 0], line[:, 1])))
        line = line[i:]
        return line if len(line) * DS_M >= 0.04 else None

    def _learn(self, last: StepPlan, ground: npt.NDArray[np.float64]) -> None:
        """Correct the speed and curve gains from where the last stretch really took the car."""
        line = order_path(ground)
        if len(line) < 3:
            return
        s, g = odometry(last, _smooth(_resample(line, DS_M)))
        lo, hi = self._step.learn_range
        if s is not None:
            rate = ODO_RATE if self._speed_measured else 1.0     # the first measurement beats the table
            self._speed_measured = True
            self.speed_gain = min(hi, max(lo, self.speed_gain * (1.0 + rate * (s - 1.0))))
        if g is not None:
            self.curve_gain = min(hi, max(lo, self.curve_gain * (1.0 + ODO_RATE * (g - 1.0))))

    def line_on_floor(self, frame: Frame, geo: LaneGeometry) -> npt.NDArray[np.float64] | None:
        """The seen center line as floor points (forward, left), with the far preview; None = not found."""
        cfg = self._cfg
        self.far_m = None
        use_far = cfg.far_preview and frame.far is not None and not self._detector.bright_lines
        if not geo.found:
            if not use_far:
                return None
            # The near tracker needs several dashes low in the picture; standing after a
            # stretch that followed the line, the car is on it, heading along it: follow the
            # dashes on from right in front of the car, at full resolution (sim white_1: the
            # tracker missed a plain line two dashes ahead and the car stood for good).
            assert frame.far is not None
            far = extend_far(SEED, frame.far, cfg, self._cam)
            if len(far) < 3:
                return None
            self.far_m = float(far[:, 0].max())
            self._geo = dataclasses.replace(geo, points=to_image(far, self._cam, geo.width, geo.height))
            return far
        ground = to_ground(geo.points, self._cam, geo.width, geo.height)
        if use_far:
            assert frame.far is not None
            far = extend_far(ground, frame.far, cfg, self._cam)
            if len(far):
                self.far_m = float(far[:, 0].max())
                ground = np.vstack([ground, far])
                self._geo = dataclasses.replace(
                    geo, points=np.vstack([geo.points, to_image(far, self._cam, geo.width, geo.height)]))
        ground = ground[ground[:, 0] <= max(cfg.pursuit_max_fit_m, cfg.far_max_m)]
        return ground if len(ground) >= 4 else None

    # -- helpers -----------------------------------------------------------------------------

    def _floor_moves(self, frame: Frame) -> bool:
        small = cv2.resize(frame.image, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        floor = cv2.GaussianBlur(gray[54:].astype(np.float32), (3, 3), 0)
        prev, self._prev_floor = self._prev_floor, floor
        return prev is not None and float(np.mean(np.abs(floor - prev))) > MOTION_DIFF

    def _out(self, cmd: DriveCommand, now: float, line_found: bool | None = None) -> PilotOutput:
        self._wheel = cmd.steering
        plan = self._plan
        found = line_found if line_found is not None else (plan is not None and not plan.lost)
        debug: dict = {"slope": plan.kappa[0] if plan else 0.0, "error": 0.0,
                       "step_phase": float(self._phase), "step_n": float(self.steps)}
        if plan is not None:
            debug.update(step_m=plan.length_m, step_reach_m=plan.reach_m,
                         step_speed_gain=self.speed_gain, step_curve_gain=self.curve_gain)
        return PilotOutput(cmd, found, debug, self._geo)
