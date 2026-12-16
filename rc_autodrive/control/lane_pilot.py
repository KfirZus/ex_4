"""Lane-following pilot (SRS 4.3 to 4.5, 4.9): one frame in, one drive command out.

Each frame, in order:

1. Find the dashed center line (``CenterLineDetector``) and, with
   ``far_preview``, follow its dashes on into the far floor at full resolution.
2. Steer (``steering_law``):

   - ``pursuit`` (the real car): the line is projected onto the floor; from
     where the car will be when this command lands (``CarMotion``: the
     commands of the last ``latency_s`` replayed through the measured car)
     the wheel is turned to reach the line one look-ahead ahead. A frame that
     alone sees the line bend the other way is ignored once.
   - ``image``: PD on the line's image position plus its slope (the old
     course mat, config.yaml).

3. Throttle from how much the line bends ahead (``SpeedPlan``).
4. Line lost: keep turning the way it was, follow a solid side line beside
   the lane if one is seen, else stop after lost_stop_s (FR-10 to FR-13).
5. After the command: the battery governor (turn rate measured by the camera
   against the model's) and the camera-stall hold.
"""

from __future__ import annotations

import dataclasses
import math
import time
from pathlib import Path

import cv2

import numpy as np

from rc_autodrive.config import CameraConfig, CarConfig, PilotConfig
from rc_autodrive.control.line_geometry import lane_beside, line_curvature
from rc_autodrive.control.motion import CarMotion
from rc_autodrive.control.pilot import PilotOutput
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.control.speed_plan import SpeedPlan
from rc_autodrive.control.turn_gain import TurnGain
from rc_autodrive.models import STEERING_STRAIGHT, DriveCommand, Frame
from rc_autodrive.perception.far_line import extend_far
from rc_autodrive.perception.lane import CenterLineDetector, LaneGeometry, to_ground, to_image

__all__ = ["LanePilot", "line_curvature"]

RECOVER_FRAMES = 3   # frames in a row that bring a lost line back
BEND_WHEEL = 12.0    # steering this far from straight (of 50) counts as being in a bend (governor)
MOTION_DIFF = 1.0    # mean gray change of the near floor between frames above this = the car moves
                     # (17:33-17:45 runs: standing 0.1-0.8, setting off 1.4 and up)
SAVE_EVERY_S = 5.0   # learned steering written to the memory file this often
FLIP_JUMP = 1.0      # the wanted turn swinging the other way by more than this x the tightest turn in one frame
                     # is a misread frame: held once (real run 2026-12-16 14:34, 97.77 s: one frame read a
                     # right bend as bending left and sent full left in the middle of it)


class LanePilot:
    def __init__(self, cfg: PilotConfig, cam: CameraConfig, car: CarConfig,
                 memory: Path | None = None) -> None:
        """``memory``: a file to keep the camera-learned steering in between runs (real car only)."""
        self._cfg = cfg
        self._detector = CenterLineDetector(cfg, cam)
        self._detector_cam = cam
        self._motion = CarMotion(cfg, car)
        self._memory = memory if cfg.live_curve else None
        self._saved_t: float | None = None
        if self._memory is not None and self._memory.exists():
            self._motion.load(self._memory)
        self._prev_floor: np.ndarray | None = None
        self._plan = SpeedPlan(cfg)
        self._turn = TurnGain(cam.hfov_deg)
        self._fps = cam.fps
        self._now = 0.0
        self._steering = STEERING_STRAIGHT
        self._speed = 0.0
        self._prev_err: float | None = None   # image law: last error, for the D term
        self._bend = 0.0                       # the seen line's curvature (1/m, left +), smoothed
        self._prev_kappa: float | None = None  # last frame's wanted turn (1/m), for the one-frame flip check
        self._flip_held = False
        # line lost
        self._lost_frames = 0
        self._found_streak = 0
        self._last_seen = time.monotonic()
        self._lost_turn = 0.0            # lost in a turn: -1 left, +1 right, 0 no
        self._edge_side = 0.0            # side line followed last frame (+1 left, -1 right)
        # camera stall
        self._prev_frame_t: float | None = None
        self._steady_since: float | None = None
        # shown on the screen
        self.speed_scale = 1.0           # battery governor's cut (1 = none)
        self.far_m: float | None = None  # how far ahead the far preview followed the line (m)

    def lookahead_m(self) -> float:
        """FR-47: distance covered during the latency, plus a safety margin."""
        v = self._motion.speed_mps(self._speed)
        return v * self._cfg.latency_s + self._cfg.lookahead_margin_m

    def decide(self, frame: Frame, race: RaceSnapshot, now: float | None = None) -> PilotOutput:
        now = frame.arrived_at if now is None else now
        self._now = now
        self._watch_motion(frame, now)
        out = self._decide(frame, race, now)
        out = self._govern(frame, now, out)
        out = self._after_stall(now, out)
        self._motion.record(now, out.command.steering, out.command.speed)
        self._remember(now)
        return out

    def _watch_motion(self, frame: Frame, now: float) -> None:
        """Standing start: tell the car model when the camera first sees the floor move."""
        small = cv2.resize(frame.image, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        floor = cv2.GaussianBlur(gray[54:].astype(np.float32), (3, 3), 0)
        prev, self._prev_floor = self._prev_floor, floor
        if prev is not None and self._motion.standing:
            self._motion.saw_motion(now, float(np.mean(np.abs(floor - prev))) > MOTION_DIFF)

    def _remember(self, now: float) -> None:
        """Write the learned steering to the memory file every SAVE_EVERY_S."""
        if self._memory is None:
            return
        if self._saved_t is None:
            self._saved_t = now
        elif now - self._saved_t >= SAVE_EVERY_S:
            self._saved_t = now
            self._motion.save(self._memory)

    # -- 1. the line -----------------------------------------------------------------------

    def _far_preview(self, frame: Frame, geo: LaneGeometry) -> LaneGeometry:
        """pilot.far_preview: the line followed on into the far floor, at full resolution.

        The tracked line reaches only ~12 cm ahead on the small frame, less than the
        car moves during the delay; bends showed up too late to turn (2026-12-16).
        """
        cfg = self._cfg
        self.far_m = None
        if not cfg.far_preview or frame.far is None or not geo.found or self._detector.bright_lines:
            return geo
        near = to_ground(geo.points, self._detector_cam, geo.width, geo.height)
        far = extend_far(near, frame.far, cfg, self._detector_cam)
        if not len(far):
            return geo
        self.far_m = float(far[:, 0].max())
        pts = to_image(far, self._detector_cam, geo.width, geo.height)
        return dataclasses.replace(geo, points=np.vstack([geo.points, pts]))

    # -- 2. steering --------------------------------------------------------------------------

    def _decide(self, frame: Frame, race: RaceSnapshot, now: float) -> PilotOutput:
        cfg = self._cfg
        geo = self._detector.detect(frame.image, self.lookahead_m())
        geo = self._far_preview(frame, geo)
        if geo.found and self._lost_frames > 0 and self._lost_turn and self._outside_line(geo):
            geo = dataclasses.replace(geo, near=None)   # not the center line: the bend's outer side line
        self._found_streak = self._found_streak + 1 if geo.found else 0
        # After a real loss, one lucky frame is not the line back: on the real
        # car single false finds kept resetting the stop timer and it drove on
        # at full lock for 2 s, off the mat. Need RECOVER_FRAMES in a row.
        recovering = self._lost_frames > cfg.lost_hold_frames and self._found_streak < RECOVER_FRAMES
        if not geo.found or recovering:
            return self._lost(geo, race, now)
        self._lost_frames = 0
        self._last_seen = now
        if cfg.steering_law == "pursuit":
            pursued = self._pursuit(geo, race)
            if pursued is not None:
                return pursued
        return self._image_law(geo, race)

    def _image_law(self, geo: LaneGeometry, race: RaceSnapshot) -> PilotOutput:
        """PD on the near point's image position plus the line's image slope (FR-14 to FR-19)."""
        cfg = self._cfg
        assert geo.near is not None
        half = geo.width / 2
        err = (geo.near[0] - half) / half                          # FR-8, normalised
        d_err = 0.0 if self._prev_err is None else err - self._prev_err
        self._prev_err = err
        steering = STEERING_STRAIGHT + cfg.kp * err + cfg.kd * d_err + cfg.k_slope * geo.slope
        self._steering = max(0.0, min(100.0, steering))            # FR-15
        self._speed = self._plan.for_bend(abs(geo.slope), cfg.slope_straight, cfg.slope_sharp,
                                          race, self._speed)
        cmd = DriveCommand(self._steering, self._speed)
        return PilotOutput(cmd, True, {"slope": geo.slope, "error": err}, geo)

    def _pursuit(self, geo: LaneGeometry, race: RaceSnapshot,
                 ground: np.ndarray | None = None) -> PilotOutput | None:
        """Pure pursuit on the floor-projected line (or on ``ground`` points). None = too few usable points."""
        cfg = self._cfg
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
        px, py, yaw = self._motion.predict_pose(self._now)
        if cfg.pursuit_seen_extra_m > 0 and px > 0:
            # Aim at the line the camera actually sees. Real runs 2026-12-15: the
            # 6401 resolves the dashes only ~12 cm ahead, but the predicted pose
            # (0.33 s at up to 0.29 m/s) plus the margin put the target ~18 cm out,
            # on the line extended straight past a right bend: the car steered
            # left, off the outside. Shorten the prediction so the target stays
            # within pursuit_seen_extra_m of the farthest seen point.
            room = float(fwd.max()) + cfg.pursuit_seen_extra_m - cfg.lookahead_margin_m
            if px > room:
                s = max(0.0, room) / px
                px, py, yaw = px * s, py * s, yaw * s
        cy, sy = math.cos(yaw), math.sin(yaw)
        # The target must be lookahead_margin_m away. When the camera sees
        # less line than that (a line crossing at an angle in a curve shows
        # only a dash or two, 3-5 cm of it), continue the line straight along
        # its far-end direction. Aiming at the farthest seen point instead put
        # the target 7-8 cm away and to the side: full lock one frame, full
        # lock the other way the next, and off the mat (real run 2026-12-10).
        f0, f1 = float(fwd.min()), float(fwd.max())
        reach = px + cfg.lookahead_margin_m + 0.05
        bend_before = self._bend
        seen_k = line_curvature(fwd, left)
        self._bend = 0.7 * self._bend + 0.3 * seen_k    # a short line's bend is noisy: averaged
        xs = np.linspace(f0, max(f1, reach), 120)
        ys = np.polyval(coeffs, np.minimum(xs, f1))
        beyond = xs > f1
        if beyond.any():
            tangent = float(np.polyval(np.polyder(coeffs), f1))
            ys[beyond] += tangent * (xs[beyond] - f1)
        if cfg.lane_offset_m:
            # Drive beside the line instead of on it: shift the path sideways
            # (perpendicular to it), positive = to the right of the line.
            slope = np.gradient(ys, xs)
            ys = ys - cfg.lane_offset_m * np.sqrt(1.0 + slope * slope)
        rx = (xs - px) * cy + (ys - py) * sy                    # line seen from the predicted pose
        ry = -(xs - px) * sy + (ys - py) * cy
        dist = np.hypot(rx, ry)
        ahead = np.flatnonzero((rx > 0) & (dist >= cfg.lookahead_margin_m))
        k = int(ahead[0]) if ahead.size else int(np.argmax(dist))
        tx, ty = float(rx[k]), float(ry[k])
        kappa = 2.0 * ty / max(tx * tx + ty * ty, 1e-6)        # 1/m, left positive
        if self._one_frame_flip(kappa, seen_k, bend_before):
            kappa, self._bend = float(self._prev_kappa or 0.0), bend_before  # misread frame: keep last frame's turn
        else:
            self._prev_kappa = kappa
        steering = self._motion.steering_for(kappa, self._speed)
        a = cfg.pursuit_smoothing  # 0 = raw; damps frame-to-frame jitter from the far, tiny line points
        self._steering = a * self._steering + (1.0 - a) * steering

        # Speed from how much the line itself bends ahead (not from our offset).
        # The seen line's own curvature counts too, so the car slows as a bend
        # comes into view, not only once it is steering into it.
        path_k = abs(2.0 * coeffs[0]) if order == 2 else 0.0
        bend = max(path_k, abs(kappa), abs(self._bend))
        target = self._plan.for_bend(bend, cfg.curv_straight, cfg.curv_sharp, race, self._speed)
        near_left = float(np.polyval(coeffs, float(fwd.min())))
        line_k = max(path_k, abs(self._bend))                     # the line's own bend, not our correction
        target = min(100.0, target + self._plan.boost(self._now, line_k, abs(kappa), f1, near_left))
        self._speed = self._plan.brake(self._now, target, race)
        self._prev_err = None
        cmd = DriveCommand(self._steering, self._speed)
        return PilotOutput(cmd, True, {"slope": kappa, "error": -near_left}, geo)

    def _one_frame_flip(self, kappa: float, seen_k: float, bend: float) -> bool:
        """A misread frame: in a bend, this frame alone sees the line bend the other way.

        It wants the opposite turn to the last frame, by more than FLIP_JUMP x
        the tightest turn, and the line it saw bends against the bend the car
        is in. Held for one frame only: a real change (an S-bend) is still
        there the next frame and is taken then. An overshoot correction is not
        held: there the line still bends the same way (sim, pink board: holding
        those cost 3.5 s off the board).
        """
        prev, cfg = self._prev_kappa, self._cfg
        flip = (prev is not None and not self._flip_held and kappa * prev < 0
                and abs(kappa - prev) > FLIP_JUMP * self._motion.max_curvature()
                and abs(bend) > cfg.curv_straight and seen_k * bend < 0)
        self._flip_held = flip
        return flip

    # -- 4. line lost ----------------------------------------------------------------------------

    def _lost(self, geo: LaneGeometry, race: RaceSnapshot, now: float) -> PilotOutput:
        """No center line this frame (FR-10 to FR-13)."""
        cfg = self._cfg
        if self._lost_frames == 0:
            self._lost_turn = self._turn_when_lost()
        self._lost_frames += 1
        self._prev_err = None
        self._prev_kappa = None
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

    def _turn_when_lost(self) -> float:
        """+1 / -1 when the line was lost while turning right / left, else 0."""
        cfg = self._cfg
        off = self._steering - STEERING_STRAIGHT                # + = right
        if cfg.lost_turn_min > 0 and abs(off) >= cfg.lost_turn_min:
            return float(np.sign(off))
        # Or the seen line itself was bending (sim, pink board 2026-12-15: with the
        # 0.65 s delay the wheel was only at 26 when the faint silver dashes of the
        # bottom-left U left the view; the car then drove straight off the board).
        if cfg.lost_turn_bend > 0 and abs(self._bend) >= cfg.lost_turn_bend:
            return -float(np.sign(self._bend))                 # _bend: left +
        return 0.0

    def _outside_line(self, geo: LaneGeometry) -> bool:
        """Lost in a bend, a line found far on the bend's outside is its side line.

        Sim, pink board 2026-12-15: in the bottom-left hairpin the faint silver
        dashes left the view on the inside; the next line found was the outer
        side line (silver tape, broken like dashes), and the car followed it off
        the board. The center line is on the inside or straight ahead.
        """
        cfg = self._cfg
        if cfg.lost_outside_m <= 0:
            return False
        g = to_ground(geo.points, self._detector_cam, geo.width, geo.height)
        if not len(g):
            return False
        left = float(g[np.argmin(g[:, 0]), 1])                 # + = left of the car
        outside = left * self._lost_turn                        # lost_turn +1 = right bend: outside is left
        return outside > cfg.lost_outside_m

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
        found = lane_beside(self._detector.edge_lines(self._cfg.pursuit_max_fit_m), self._cfg.edge_offset_m)
        if not found:
            self._edge_side = 0.0
            return None
        # The closest side line; but keep following the same side while it stays
        # in view (real runs 2026-12-15: switching between the left and the right
        # line frame by frame swung the wheel lock to lock).
        found.sort(key=lambda c: c[0])
        best = found[0]
        same = [c for c in found if c[1] == self._edge_side]
        if same and same[0][0] < 2.0 * best[0]:
            best = same[0]
        self._edge_side = best[1]
        return best[2], best[3]

    # -- 5. after the command --------------------------------------------------------------------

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
        if cfg.turn_gain_ok <= 0 and not cfg.live_model:
            return out
        expected = self._motion.model_rate(now - cfg.latency_s) if out.line_found else None
        self._turn.rate = math.nan                  # set again only when this frame gives a measurement
        # timed by the frame's number, not its arrival: the WiFi video arrives in bursts
        gain = self._turn.update(frame.image, frame.index / self._fps, expected)
        if cfg.live_model and expected is not None and not math.isnan(self._turn.rate):
            self._motion.live.update(expected, self._turn.rate)
            self._motion.learn(now - cfg.latency_s, self._turn.rate)
        if cfg.live_model:
            out = PilotOutput(out.command, out.line_found,
                              dict(out.debug, live_left=self._motion.live.gain(True),
                                   live_right=self._motion.live.gain(False),
                                   live_pull=math.degrees(self._motion.live.bias)), out.geometry)
        if cfg.turn_gain_ok <= 0:
            return out
        ok = cfg.turn_gain_ok
        if cfg.turn_gain_bend_ok > ok and self._in_bend(out):
            # Real runs 2026-12-15/16: the cut came in the middle of a bend (37 -> 20 %), the
            # car slowed just when it had to turn steadily, and at ~20 % it barely moves.
            # In a bend only a car far faster than the model (a fresh battery) is slowed.
            ok = cfg.turn_gain_bend_ok
        self.speed_scale = max(cfg.turn_gain_min_scale, min(1.0, ok / gain))
        # The gain is how much faster the car goes per throttle % than the model:
        # it follows the battery (~1 tired, 3-4 just charged). Shown as a meter.
        out = PilotOutput(out.command, out.line_found,
                          dict(out.debug, power=gain if self._turn.measured else None,
                               # commanded vs camera-measured turn rate (rad/s), for the web charts
                               rate_model=expected,
                               rate_meas=self._turn.rate if self._turn.fresh else None),
                          out.geometry)
        if self.speed_scale >= 1.0 or out.command.speed <= 0:
            return out
        speed = out.command.speed * self.speed_scale
        speed = max(speed, min(out.command.speed, cfg.turn_gain_min_speed))  # still moving
        cmd = DriveCommand(out.command.steering, speed)
        debug = dict(out.debug, turn_gain=gain)
        return PilotOutput(cmd, out.line_found, debug, out.geometry)

    def _in_bend(self, out: PilotOutput) -> bool:
        """The line bends, or the wheel is turned well away from straight."""
        return (abs(self._bend) > self._cfg.curv_straight
                or abs(out.command.steering - STEERING_STRAIGHT) > BEND_WHEEL)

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
