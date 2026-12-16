"""Kinematic bicycle model of the car (SRS SIM-6).

Good enough at toy-car speeds, where the tires don't slide much. Steering
0..100 maps to the wheel angle; the servo turns at a limited rate; speed
0..100 % maps to a target speed reached with an acceleration limit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from rc_autodrive.config import CarConfig
from rc_autodrive.models import DriveCommand


@dataclass
class CarState:
    x: float
    y: float
    yaw: float
    speed_mps: float = 0.0
    wheel_rad: float = 0.0


class BicycleCar:
    def __init__(self, cfg: CarConfig, x: float, y: float, yaw: float, left_steer_factor: float = 1.0) -> None:
        self.cfg = cfg
        self.left_steer_factor = left_steer_factor   # a weaker left lock, like the real car
        self.state = CarState(x, y, yaw)

    def step(self, command: DriveCommand, dt: float) -> None:
        c, s = self.cfg, self.state
        # steering 0 = full left. Left is a positive (counter-clockwise) wheel angle.
        target_wheel = c.wheel_rad(command.steering)        # car.steer_curve_*: the measured shape
        if target_wheel > 0:
            target_wheel *= self.left_steer_factor
        max_dw = math.radians(c.steer_rate_dps) * dt
        s.wheel_rad += max(-max_dw, min(max_dw, target_wheel - s.wheel_rad))
        target_v = c.speed_mps(command.speed)
        max_dv = c.accel_mps2 * dt
        s.speed_mps += max(-max_dv, min(max_dv, target_v - s.speed_mps))
        s.x += s.speed_mps * math.cos(s.yaw) * dt
        s.y += s.speed_mps * math.sin(s.yaw) * dt
        s.yaw += s.speed_mps / c.wheelbase_m * math.tan(s.wheel_rad) * dt
