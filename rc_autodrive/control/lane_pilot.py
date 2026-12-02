"""Lane-following pilot (SRS 4.3 to 4.5, 4.9).

Steering: PD on the near-point error plus a term proportional to the turn
slope, so the car starts turning as the curve begins (FR-14). Speed: full
straight speed while the slope is small, sliding down to the turn speed as
it grows (FR-17, FR-18). The slope comes from the look-ahead point, which is
placed at speed x latency + margin ahead (FR-47), so the car slows *before*
the turn. When the line is lost, the last steering is kept briefly at turn
speed, then the car stops (FR-10, FR-11, FR-13).
"""

from __future__ import annotations

import time

from rc_autodrive.config import CameraConfig, CarConfig, PilotConfig
from rc_autodrive.control.pilot import PilotOutput
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.models import STEERING_STRAIGHT, DriveCommand, Frame
from rc_autodrive.perception.lane import CenterLineDetector


class LanePilot:
    def __init__(self, cfg: PilotConfig, cam: CameraConfig, car: CarConfig) -> None:
        self._cfg = cfg
        self._car = car
        self._detector = CenterLineDetector(cfg, cam)
        self._prev_err: float | None = None
        self._steering = STEERING_STRAIGHT
        self._speed = 0.0
        self._straight_frames = 0
        self._lost_frames = 0
        self._last_seen = time.monotonic()

    def lookahead_m(self) -> float:
        """FR-47: distance covered during the latency, plus a safety margin."""
        v = self._car.max_speed_mps * self._speed / 100.0
        return v * self._cfg.latency_s + self._cfg.lookahead_margin_m

    def decide(self, frame: Frame, race: RaceSnapshot, now: float | None = None) -> PilotOutput:
        cfg = self._cfg
        now = frame.arrived_at if now is None else now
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
