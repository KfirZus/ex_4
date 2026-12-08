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
import math
import time

import numpy as np

from rc_autodrive.config import CameraConfig, CarConfig, PilotConfig
from rc_autodrive.control.pilot import PilotOutput
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.models import STEERING_STRAIGHT, DriveCommand, Frame
from rc_autodrive.perception.lane import CenterLineDetector, LaneGeometry, to_ground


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
        self._last_seen = time.monotonic()
        self._sent: collections.deque[tuple[float, float, float]] = collections.deque(maxlen=64)
        self._now = 0.0

    def lookahead_m(self) -> float:
        """FR-47: distance covered during the latency, plus a safety margin."""
        v = self._car.max_speed_mps * self._speed / 100.0
        return v * self._cfg.latency_s + self._cfg.lookahead_margin_m

    def decide(self, frame: Frame, race: RaceSnapshot, now: float | None = None) -> PilotOutput:
        now = frame.arrived_at if now is None else now
        self._now = now
        out = self._decide(frame, race, now)
        self._sent.append((now, out.command.steering, out.command.speed))
        return out

    def _decide(self, frame: Frame, race: RaceSnapshot, now: float) -> PilotOutput:
        cfg = self._cfg
        geo = self._detector.detect(frame.image, self.lookahead_m())
        if not geo.found:
            self._lost_frames += 1
            self._prev_err = None
            if now - self._last_seen > cfg.lost_stop_s:
                self._speed = 0.0                                   # FR-13
            else:
                self._speed = min(self._speed, float(race.turn_speed))  # FR-11
            if self._lost_frames > cfg.lost_hold_frames and now - self._last_seen > cfg.lost_stop_s:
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

    def _pursuit(self, geo: LaneGeometry, race: RaceSnapshot) -> PilotOutput | None:
        """Pure pursuit on the floor-projected line. None = too few usable points."""
        cfg, car = self._cfg, self._car
        h_img = geo.height
        ground = to_ground(geo.points, self._detector_cam, geo.width, h_img)
        if len(ground):
            ground = ground[ground[:, 0] <= cfg.pursuit_max_fit_m]
        if len(ground) < cfg.min_points:
            return None
        fwd, left = ground[:, 0], ground[:, 1]
        order = 2 if fwd.max() - fwd.min() > 0.12 and len(ground) >= 2 * cfg.min_points else 1
        coeffs = np.polyfit(fwd, left, order)

        # Latency compensation (FR-46): the frame shows the car latency_s ago.
        # Replay the commands sent since then through the car model to get
        # where the car will be when this command lands, and pursue from there.
        px, py, yaw = self._predict_pose()
        cy, sy = math.cos(yaw), math.sin(yaw)
        xs = np.linspace(float(fwd.min()), float(fwd.max()), 80)
        ys = np.polyval(coeffs, xs)
        rx = (xs - px) * cy + (ys - py) * sy                    # line seen from the predicted pose
        ry = -(xs - px) * sy + (ys - py) * cy
        dist = np.hypot(rx, ry)
        ahead = np.flatnonzero((rx > 0) & (dist >= cfg.lookahead_margin_m))
        k = int(ahead[0]) if ahead.size else int(np.argmax(dist))
        tx, ty = float(rx[k]), float(ry[k])
        kappa = 2.0 * ty / max(tx * tx + ty * ty, 1e-6)        # 1/m, left positive
        target_left = ty
        wheel = math.degrees(math.atan(car.wheelbase_m * kappa))
        steering = STEERING_STRAIGHT - 50.0 * wheel / car.max_steer_deg  # steering 0 = full left
        steering = max(0.0, min(100.0, steering))                # FR-15
        a = cfg.pursuit_smoothing  # 0 = raw; damps frame-to-frame jitter from the far, tiny line points
        self._steering = a * self._steering + (1.0 - a) * steering

        # Speed from how much the line itself bends ahead (not from our offset).
        path_k = abs(2.0 * coeffs[0]) if order == 2 else 0.0
        bend = max(path_k, abs(kappa))
        frac = (bend - cfg.curv_straight) / max(1e-6, cfg.curv_sharp - cfg.curv_straight)
        frac = max(0.0, min(1.0, frac))
        target = race.straight_speed + (race.turn_speed - race.straight_speed) * frac
        self._straight_frames = self._straight_frames + 1 if bend < cfg.curv_straight else 0
        if target > self._speed and self._straight_frames < cfg.straight_hold_frames and self._speed > 0:
            target = max(self._speed, float(race.turn_speed))      # FR-19: no flicker
        self._speed = target
        near_left = float(np.polyval(coeffs, float(fwd.min())))
        self._prev_err = None
        cmd = DriveCommand(self._steering, self._speed)
        return PilotOutput(cmd, True, {"slope": kappa, "error": -near_left}, geo)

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
            v = car.max_speed_mps * speed / 100.0
            k = math.tan(math.radians(car.max_steer_deg) * (STEERING_STRAIGHT - steer) / 50.0) / car.wheelbase_m
            yaw_mid = yaw + 0.5 * v * k * dt
            x += v * dt * math.cos(yaw_mid)
            y += v * dt * math.sin(yaw_mid)
            yaw += v * k * dt
        return x, y, yaw
