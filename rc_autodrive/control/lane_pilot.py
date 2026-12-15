"""Lane-following pilot (SRS 4.3 to 4.5, 4.9).

Steering: PD on the near-point error plus a term proportional to the turn
slope, so the car starts turning as the curve begins (FR-14). Speed: full
straight speed while the slope is small, sliding down to the turn speed as
it grows (FR-17, FR-18). The slope comes from the look-ahead point, which is
placed at speed x latency + margin ahead (FR-47), so the car slows *before*
the turn. When the line is lost, the last steering is kept briefly at turn
speed, then the car stops (FR-10, FR-11, FR-13).

``steering_law: pursuit`` replaces the image-space PD: the tracked line points
are projected onto the floor with the camera model, a curve is fitted in
meters, and pure pursuit picks the wheel angle that reaches the line point
one look-ahead distance ahead. With a low, level camera (No. 6401) a line
that is only offset to the side already looks slanted in the image, so the
image slope cannot be trusted as a turn signal; on the floor it can.
"""

from __future__ import annotations

import collections
import dataclasses
import math
import time

import numpy as np

from rc_autodrive.config import CameraConfig, CarConfig, PilotConfig
from rc_autodrive.control.pilot import PilotOutput
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.control.turn_gain import TurnGain
from rc_autodrive.models import STEERING_STRAIGHT, DriveCommand, Frame
from rc_autodrive.perception.lane import CenterLineDetector, LaneGeometry, to_ground, to_image

RECOVER_FRAMES = 3   # frames in a row that bring a lost line back
BEND_YIELD = 0.6     # pursuit turning the other way at this x the tightest turn overrides an early turn-in
OUTER_RELEASE = 0.95  # the outer-lane shift fades by this factor per frame after the bend
SHARP_RELEASE = 0.85   # early turn-in lets go of a bend by this factor per frame


def line_curvature(fwd: np.ndarray, left: np.ndarray, min_chord_m: float = 0.05) -> float:
    """Curvature (1/m, left positive) of the floor line through these points, near to far.

    The points are turned so the chord (first to last point) is the x axis,
    then a parabola is fitted and its curvature taken mid-chord, so the line
    may run in any direction. The old fit of left = f(forward), read at the
    far end, broke down where the line runs nearly across the car (entering,
    or seen from inside, a tight bend): it read a 0.08 m bend as ~2 /m, and in
    the right bend of 2026-12-12 it read the line as bending LEFT (+10..+15 /m),
    which swung the wheel to full left at the exit. 0 when the line is too short.
    """
    if len(fwd) < 6:
        return 0.0
    x, y = np.asarray(fwd, float), np.asarray(left, float)
    dx, dy = x[-1] - x[0], y[-1] - y[0]
    chord = math.hypot(dx, dy)
    if chord < min_chord_m:
        return 0.0
    ux, uy = dx / chord, dy / chord
    along = (x - x[0]) * ux + (y - y[0]) * uy
    side = -(x - x[0]) * uy + (y - y[0]) * ux          # left of the chord positive
    a2, a1, _ = np.polyfit(along, side, 2)
    slope = 2.0 * a2 * chord / 2 + a1                   # mid-chord: near the parabola's vertex
    return float(2.0 * a2 / (1.0 + slope * slope) ** 1.5)


class LanePilot:
    def __init__(self, cfg: PilotConfig, cam: CameraConfig, car: CarConfig) -> None:
        self._cfg = cfg
        self._car = car
        self._detector = CenterLineDetector(cfg, cam)
        self._detector_cam = cam
        self._prev_err: float | None = None
        self._steering = STEERING_STRAIGHT
        self._speed = 0.0
        self._straight_frames = 0
        self._lost_frames = 0
        self._found_streak = 0
        self._bend = 0.0
        self._last_seen = time.monotonic()
        self._sent: collections.deque[tuple[float, float, float]] = collections.deque(maxlen=64)
        self._now = 0.0
        self._turn = TurnGain(cam.hfov_deg)
        self.speed_scale = 1.0
        self._sharp_w = 0.0              # early turn-in weight, held over frames
        self._sharp_sign = 0.0
        self._boost = 0.0                # % added on a clear straight (boost_pct)
        self._boost_t: float | None = None
        self._straight_t: float | None = None  # when the line last started running straight
        self._brake_until = 0.0          # shedding a cut boost until this time...
        self._brake_pct = 0.0            # ...this many % under turn_speed
        self._reach: collections.deque[float] = collections.deque(maxlen=6)
        self._lost_turn = 0.0            # lost in a turn: -1 left, +1 right, 0 no
        self._outer = 0.0                # sideways shift to a bend's outside (m, + = right of the line)
        self._prev_frame_t: float | None = None
        self._steady_since: float | None = None

    def _speed_mps(self, throttle_pct: float) -> float:
        """Speed model: car.speed_curve / max_speed_mps (measured on the car) at this throttle %."""
        return self._car.speed_mps(throttle_pct)

    def lookahead_m(self) -> float:
        """FR-47: distance covered during the latency, plus a safety margin."""
        v = self._speed_mps(self._speed)
        return v * self._cfg.latency_s + self._cfg.lookahead_margin_m

    def decide(self, frame: Frame, race: RaceSnapshot, now: float | None = None) -> PilotOutput:
        now = frame.arrived_at if now is None else now
        self._now = now
        out = self._decide(frame, race, now)
        out = self._govern(frame, now, out)
        out = self._after_stall(now, out)
        self._sent.append((now, out.command.steering, out.command.speed))
        return out

    def _after_stall(self, now: float, out: PilotOutput) -> PilotOutput:
        """Throttle 0 until frames have come steadily for ``stall_settle_s``.

        Run 2026-12-13: the camera stream stalled for ~5 s just before the
        start (frames 1.5-2.6 s apart); after it the picture lagged ~0.5 s more
        than ``latency_s``, the image stood still for 0.8 s of driving, and the
        car steered on that frozen picture into the mat's edge.
        """
        cfg = self._cfg
        prev, self._prev_frame_t = self._prev_frame_t, now
        if cfg.stall_gap_s <= 0:
            return out
        if prev is not None and now - prev > cfg.stall_gap_s:
            self._steady_since = now
        if self._steady_since is None or now - self._steady_since >= cfg.stall_settle_s:
            return out
        if out.command.speed <= 0:
            return out
        debug = dict(out.debug, stall_hold=True)
        return PilotOutput(DriveCommand(out.command.steering, 0.0), out.line_found, debug, out.geometry)

    def _govern(self, frame: Frame, now: float, out: PilotOutput) -> PilotOutput:
        """Slow down when the car turns much harder than the car model says.

        The model was calibrated on a tired battery; charged, the same throttle
        drove ~4x faster, every turn overshot and the line was lost. The turn
        rate measured from the camera (``TurnGain``) against the model's gives
        the gain; above ``turn_gain_ok`` the throttle is cut by turn_gain_ok /
        gain. The car that the pilot was tuned on measured 1-2.5, so it is
        left alone. If the cut slows the car too much, the measured gain falls
        and the speed comes back: it settles by itself.
        """
        cfg = self._cfg
        if cfg.turn_gain_ok <= 0:
            return out
        expected = self._model_rate(now - cfg.latency_s) if out.line_found else None
        gain = self._turn.update(frame.image, now, expected)
        self.speed_scale = max(cfg.turn_gain_min_scale, min(1.0, cfg.turn_gain_ok / gain))
        # The gain is how much faster the car goes per throttle % than the model:
        # it follows the battery (~1 tired, 3-4 just charged). Shown as a meter.
        out = PilotOutput(out.command, out.line_found,
                          dict(out.debug, power=gain if self._turn.measured else None), out.geometry)
        if self.speed_scale >= 1.0 or out.command.speed <= 0:
            return out
        speed = out.command.speed * self.speed_scale
        speed = max(speed, min(out.command.speed, cfg.turn_gain_min_speed))  # still moving
        cmd = DriveCommand(out.command.steering, speed)
        debug = dict(out.debug, turn_gain=gain)
        return PilotOutput(cmd, out.line_found, debug, out.geometry)

    def _model_rate(self, t: float) -> float:
        """Turn rate (rad/s, left positive) the car model expects from the command in force at ``t``."""
        car = self._car
        steer = speed = None
        for t0, st, sp in self._sent:
            if t0 > t:
                break
            steer, speed = st, sp
        if steer is None or speed is None:
            return 0.0
        k = math.tan(math.radians(car.max_steer_deg) * (STEERING_STRAIGHT - steer) / 50.0) / car.wheelbase_m
        return self._speed_mps(speed) * k

    def _decide(self, frame: Frame, race: RaceSnapshot, now: float) -> PilotOutput:
        cfg = self._cfg
        geo = self._detector.detect(frame.image, self.lookahead_m())
        self._found_streak = self._found_streak + 1 if geo.found else 0
        # After a real loss, one lucky frame is not the line back: on the real
        # car single false finds kept resetting the stop timer and it drove on
        # at full lock for 2 s, off the mat. Need RECOVER_FRAMES in a row.
        recovering = self._lost_frames > cfg.lost_hold_frames and self._found_streak < RECOVER_FRAMES
        if not geo.found or recovering:
            if self._lost_frames == 0:
                self._lost_turn = self._turn_when_lost()
            self._lost_frames += 1
            self._prev_err = None
            guided = self._edge_guided(geo, race, now)
            if guided is not None:
                return guided
            stop_s = cfg.lost_stop_s
            if self._lost_turn:
                # Lost in a turn (real runs 2026-12-13: nearly every loss came at
                # full lock, the line leaving the view on the inside). The line did
                # not jump elsewhere: it is still round the bend. Keep turning, at
                # full lock, longer, until it comes back into view.
                stop_s = max(stop_s, cfg.lost_turn_stop_s)
                self._steering = STEERING_STRAIGHT + 50.0 * self._lost_turn
            if now - self._last_seen > stop_s:
                self._speed = 0.0                                   # FR-13
            else:
                self._speed = min(self._speed, float(race.turn_speed))  # FR-11
            if self._lost_frames > cfg.lost_hold_frames and now - self._last_seen > stop_s:
                self._steering = STEERING_STRAIGHT
            cmd = DriveCommand(self._steering, self._speed)         # FR-10: keep steering
            return PilotOutput(cmd, False, {"slope": 0.0, "error": 0.0}, geo)

        self._lost_frames = 0
        self._last_seen = now
        if cfg.steering_law == "pursuit":
            pursued = self._pursuit(geo, race)
            if pursued is not None:
                return pursued
        assert geo.near is not None
        half = geo.width / 2
        err = (geo.near[0] - half) / half                          # FR-8, normalised
        d_err = 0.0 if self._prev_err is None else err - self._prev_err
        self._prev_err = err
        steering = STEERING_STRAIGHT + cfg.kp * err + cfg.kd * d_err + cfg.k_slope * geo.slope
        self._steering = max(0.0, min(100.0, steering))            # FR-15

        mag = abs(geo.slope)
        frac = (mag - cfg.slope_straight) / max(1e-6, cfg.slope_sharp - cfg.slope_straight)
        frac = max(0.0, min(1.0, frac))
        target = race.straight_speed + (race.turn_speed - race.straight_speed) * frac
        self._straight_frames = self._straight_frames + 1 if mag < cfg.slope_straight else 0
        if target > self._speed and self._straight_frames < cfg.straight_hold_frames and self._speed > 0:
            target = max(self._speed, float(race.turn_speed))      # FR-19: no flicker
        self._speed = target
        cmd = DriveCommand(self._steering, self._speed)
        return PilotOutput(cmd, True, {"slope": geo.slope, "error": err}, geo)

    def _edge_guided(self, geo: LaneGeometry, race: RaceSnapshot, now: float) -> PilotOutput | None:
        """FR-12: center line lost, a solid side line in view -> pursue a path beside it.

        The path is the side line moved ``edge_offset_m`` toward the car (the
        lane's middle is on the car's side of its own edge line), at turn
        speed. The stop timer does not run while a side line guides the car;
        the center line still needs RECOVER_FRAMES frames in a row to take over.
        """
        cfg = self._cfg
        if not cfg.edge_fallback or cfg.steering_law != "pursuit":
            return None
        found = self._edge_path()
        if found is None:
            return None
        edge, path = found
        slow = dataclasses.replace(race, straight_speed=race.turn_speed)
        out = self._pursuit(geo, slow, ground=path)
        if out is None:
            return None
        self._last_seen = now
        cam, w, h = self._detector_cam, geo.width, geo.height
        debug = dict(out.debug, edge=True,                       # for the overlay (GUARDRAIL)
                     guard_edge_px=to_image(edge, cam, w, h), guard_path_px=to_image(path, cam, w, h))
        return PilotOutput(out.command, False, debug, geo)

    def _edge_path(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The nearest side line and the lane middle beside it, as floor points (forward, left)."""
        cfg = self._cfg
        best: tuple[float, np.ndarray, np.ndarray] | None = None
        for g in self._detector.edge_lines(cfg.pursuit_max_fit_m):
            mean = g.mean(axis=0)
            c = g - mean
            _, _, vt = np.linalg.svd(c, full_matrices=False)
            a, b = c @ vt[0], c @ vt[1]
            coef = np.polyfit(a, b, 2)
            aa = np.linspace(float(a.min()), float(a.max()), 30)
            bb = np.polyval(coef, aa)
            pts = mean + np.outer(aa, vt[0]) + np.outer(bb, vt[1])          # smoothed line
            tan = np.outer(np.ones_like(aa), vt[0]) + np.outer(np.polyval(np.polyder(coef), aa), vt[1])
            tan /= np.linalg.norm(tan, axis=1, keepdims=True)
            normal = np.stack([-tan[:, 1], tan[:, 0]], axis=1)
            i = int(np.argmin(np.hypot(pts[:, 0], pts[:, 1])))
            side = float(np.sign(np.dot(-pts[i], normal[i])))               # the car's side of it
            if side == 0.0:
                continue
            center = pts + side * cfg.edge_offset_m * normal
            center = center[center[:, 0] > 0.0]
            dist = float(np.hypot(*pts[i]))
            if len(center) >= 6 and (best is None or dist < best[0]):
                best = (dist, pts, center)
        return None if best is None else (best[1], best[2])

    def _pursuit(self, geo: LaneGeometry, race: RaceSnapshot,
                 ground: np.ndarray | None = None) -> PilotOutput | None:
        """Pure pursuit on the floor-projected line (or on ``ground`` points). None = too few usable points."""
        cfg, car = self._cfg, self._car
        if ground is None:
            ground = to_ground(geo.points, self._detector_cam, geo.width, geo.height)
        if len(ground):
            ground = ground[ground[:, 0] <= cfg.pursuit_max_fit_m]
        if len(ground) < max(4, cfg.min_points // 2):    # the detector already proved it is the line
            return None
        fwd, left = ground[:, 0], ground[:, 1]
        order = 2 if fwd.max() - fwd.min() > 0.12 and len(ground) >= 2 * cfg.min_points else 1
        coeffs = np.polyfit(fwd, left, order)

        # Latency compensation (FR-46): the frame shows the car latency_s ago.
        # Replay the commands sent since then through the car model to get
        # where the car will be when this command lands, and pursue from there.
        px, py, yaw = self._predict_pose()
        cy, sy = math.cos(yaw), math.sin(yaw)
        # The target must be lookahead_margin_m away. When the camera sees
        # less line than that (a line crossing at an angle in a curve shows
        # only a dash or two, 3-5 cm of it), continue the line straight along
        # its far-end direction. Aiming at the farthest seen point instead put
        # the target 7-8 cm away and to the side: full lock one frame, full
        # lock the other way the next, and off the mat (real run 2026-12-10).
        f0, f1 = float(fwd.min()), float(fwd.max())
        reach = px + cfg.lookahead_margin_m + 0.05
        self._line_bend(fwd, left)
        xs = np.linspace(f0, max(f1, reach), 120)
        ys = np.polyval(coeffs, np.minimum(xs, f1))
        beyond = xs > f1
        if beyond.any():
            tangent = float(np.polyval(np.polyder(coeffs), f1))
            ys[beyond] += tangent * (xs[beyond] - f1)
        offset = cfg.lane_offset_m + self._outer_offset()
        if offset:
            # Drive beside the line instead of on it: shift the path sideways
            # (perpendicular to it), positive = to the right of the line.
            slope = np.gradient(ys, xs)
            ys = ys - offset * np.sqrt(1.0 + slope * slope)
        rx = (xs - px) * cy + (ys - py) * sy                    # line seen from the predicted pose
        ry = -(xs - px) * sy + (ys - py) * cy
        dist = np.hypot(rx, ry)
        ahead = np.flatnonzero((rx > 0) & (dist >= cfg.lookahead_margin_m))
        k = int(ahead[0]) if ahead.size else int(np.argmax(dist))
        tx, ty = float(rx[k]), float(ry[k])
        kappa = 2.0 * ty / max(tx * tx + ty * ty, 1e-6)        # 1/m, left positive
        kappa = self._sharp_bend(fwd, left, kappa)
        target_left = ty
        wheel = math.degrees(math.atan(car.wheelbase_m * kappa))
        steering = STEERING_STRAIGHT - 50.0 * wheel / car.max_steer_deg  # steering 0 = full left
        steering = max(0.0, min(100.0, steering))                # FR-15
        a = cfg.pursuit_smoothing  # 0 = raw; damps frame-to-frame jitter from the far, tiny line points
        self._steering = a * self._steering + (1.0 - a) * steering

        # Speed from how much the line itself bends ahead (not from our offset).
        # The seen line's own curvature counts too, so the car slows as a bend
        # comes into view, not only once it is steering into it.
        path_k = abs(2.0 * coeffs[0]) if order == 2 else 0.0
        bend = max(path_k, abs(kappa), abs(self._bend))
        frac = (bend - cfg.curv_straight) / max(1e-6, cfg.curv_sharp - cfg.curv_straight)
        frac = max(0.0, min(1.0, frac))
        target = race.straight_speed + (race.turn_speed - race.straight_speed) * frac
        self._straight_frames = self._straight_frames + 1 if bend < cfg.curv_straight else 0
        if target > self._speed and self._straight_frames < cfg.straight_hold_frames and self._speed > 0:
            target = max(self._speed, float(race.turn_speed))      # FR-19: no flicker
        near_left = float(np.polyval(coeffs, float(fwd.min())))
        line_k = max(path_k, abs(self._bend))                     # the line's own bend, not our correction
        target = min(100.0, target + self._straight_boost(line_k, abs(kappa), f1, near_left))
        if self._now < self._brake_until:                         # a boost was just cut by a bend
            target = min(target, max(0.0, race.turn_speed - self._brake_pct))
        self._speed = target
        self._prev_err = None
        cmd = DriveCommand(self._steering, self._speed)
        return PilotOutput(cmd, True, {"slope": kappa, "error": -near_left}, geo)

    def _line_bend(self, fwd: np.ndarray, left: np.ndarray) -> float:
        """The seen line's curvature (1/m, left +), averaged over frames: a short line's bend is noisy."""
        self._bend = 0.7 * self._bend + 0.3 * line_curvature(fwd, left)
        return self._bend

    def _straight_boost(self, line_k: float, kappa: float, reach: float, near_left: float) -> float:
        """Extra % on a straight that is clear as far as the camera sees.

        2026-12-13: on long straights the car held straight_speed, chosen for
        the bends. When the line runs straight ``boost_reach_m`` ahead (no bend
        in view) and the car is on it, build up to ``boost_pct`` more over
        ``boost_ramp_s``; the moment a bend comes into view (the visible line
        gets shorter or bends) the boost is gone, before the bend arrives.
        """
        cfg = self._cfg
        now, last = self._now, self._boost_t
        self._boost_t = now
        # Dashes and gaps: the farthest seen point jumps 12 <-> 19 cm on a
        # straight (real run 2026-12-13); the best of the last few frames counts.
        self._reach.append(reach)
        straight = line_k < cfg.curv_straight and kappa < 2.0 * cfg.curv_straight
        if not straight:
            self._straight_t = None
        elif self._straight_t is None:
            self._straight_t = now
        # 2026-12-13: right after a turn the next corner may be just past what
        # the camera sees (12-19 cm), so the straight must last first; and a
        # boost that a bend cuts is paid back under turn_speed, because the car
        # only coasts down and was entering a 90-degree corner at 40.
        settled = self._straight_t is not None and now - self._straight_t >= cfg.boost_settle_s
        clear = (cfg.boost_pct > 0 and straight and settled
                 and max(self._reach) >= cfg.boost_reach_m
                 and abs(near_left) <= cfg.boost_max_offset_m
                 and self._straight_frames >= cfg.straight_hold_frames)
        if not clear:
            if self._boost > 0.0 and not straight and cfg.boost_brake_s > 0:
                self._brake_until = now + cfg.boost_brake_s
                self._brake_pct = self._boost
            self._boost = 0.0
        elif last is not None:
            dt = max(0.0, min(0.2, now - last))
            self._boost = min(cfg.boost_pct, self._boost + cfg.boost_pct * dt / max(1e-3, cfg.boost_ramp_s))
        return self._boost

    def _turn_when_lost(self) -> float:
        """+1 / -1 when the line was lost while turning right / left, else 0."""
        cfg = self._cfg
        off = self._steering - STEERING_STRAIGHT                # + = right
        if cfg.lost_turn_min <= 0 or abs(off) < cfg.lost_turn_min:
            return 0.0
        return float(np.sign(off))

    def _outer_offset(self) -> float:
        """Take a sharp bend in its outer lane (m to the right of the line, - = left).

        Real runs 2026-12-13 (pink mat, and the left hairpin on paper): the
        car turned in early, entered a hairpin on its inside and, already at
        full lock, could not turn tightly enough to stay on the line; it left
        the track. Off the line to the outside the bend's radius is larger by
        the shift, so the car makes it. Grows with how tightly the seen line
        bends; held through the bend and let go slowly, so the car does not
        swing back to the inside half-way round.
        """
        cfg = self._cfg
        if cfg.bend_outer_m <= 0:
            return 0.0
        b = self._bend                                    # left +
        w = (abs(b) - cfg.bend_outer_from) / max(1e-6, cfg.bend_outer_full - cfg.bend_outer_from)
        want = cfg.bend_outer_m * max(0.0, min(1.0, w)) * float(np.sign(b))  # left bend -> outside is right, +
        if np.sign(want) != np.sign(self._outer) and self._outer:
            self._outer *= OUTER_RELEASE                  # the other way (S-bend): let go first
        elif abs(want) >= abs(self._outer):
            self._outer += 0.5 * (want - self._outer)     # move out over a few frames
        else:
            self._outer = OUTER_RELEASE * self._outer + (1 - OUTER_RELEASE) * want
        return self._outer

    def _sharp_bend(self, fwd: np.ndarray, left: np.ndarray, kappa: float) -> float:
        """Turn in early where the line bends tighter than the car can turn.

        Pursuit reacts to a bend only once it reaches the target point, ~10 cm
        ahead. A bend the car can only just make (real course, 2026-12-12: a
        90-degree corner at the end of a straight) then comes too late: the
        car reached full lock at the corner and ran off the mat. When the
        visible line itself bends at more than ``pursuit_sharp_frac`` of the
        car's tightest turn, steer at least that tightly, at once. Uses only
        the line in this frame: no map, the same on any track.
        """
        cfg, car = self._cfg, self._car
        k_max = math.tan(math.radians(car.max_steer_deg)) / car.wheelbase_m
        if cfg.pursuit_sharp_frac <= 0:
            return kappa
        b = float(np.clip(self._bend, -k_max, k_max))
        # Fade in between frac and frac + 0.2 of the tightest turn: no on/off flicker.
        w = (abs(b) / k_max - cfg.pursuit_sharp_frac) / 0.2
        w = max(0.0, min(1.0, w))
        if np.sign(kappa) != np.sign(b):
            # Pursuit wants the other way (overshoot, S-bend): the more it
            # does, the less the bend counts. Continuous, so no flicker.
            w *= max(0.0, 1.0 - abs(kappa) / (BEND_YIELD * k_max))
        # Quick to start, slow to let go: a bend read frame by frame crosses the
        # threshold back and forth, and the wheel flicked 50 <-> 85 at the entry
        # of a right bend (2026-12-13). Let go of a bend gradually, not at once.
        if self._sharp_w > 0 and np.sign(b) != self._sharp_sign:
            self._sharp_w = 0.0
        self._sharp_w = w if w >= self._sharp_w else SHARP_RELEASE * self._sharp_w
        self._sharp_sign = float(np.sign(b))
        w = self._sharp_w
        if np.sign(kappa) == np.sign(b) and abs(b) <= abs(kappa):
            return kappa
        return kappa + w * (b - kappa)

    def _predict_pose(self) -> tuple[float, float, float]:
        """Car pose (forward, left, yaw) now + command delay, relative to the frame's pose.

        Integrates the commands actually sent during the last ``latency_s``
        (each holds until the next), with the kinematic bicycle model.
        """
        cfg, car = self._cfg, self._car
        start = self._now - cfg.latency_s
        x = y = yaw = 0.0
        hist = list(self._sent)
        for i, (t, steer, speed) in enumerate(hist):
            t_end = hist[i + 1][0] if i + 1 < len(hist) else self._now
            dt = min(t_end, self._now) - max(t, start)
            if dt <= 0:
                continue
            v = self._speed_mps(speed)
            k = math.tan(math.radians(car.max_steer_deg) * (STEERING_STRAIGHT - steer) / 50.0) / car.wheelbase_m
            yaw_mid = yaw + 0.5 * v * k * dt
            x += v * dt * math.cos(yaw_mid)
            y += v * dt * math.sin(yaw_mid)
            yaw += v * k * dt
        return x, y, yaw
