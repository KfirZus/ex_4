"""The car's measured moves, for planning (milestone 10).

Built from the ``simcar:`` block of the config, which the calibration run writes
from the real car (python -m rc_autodrive.calib run). The planner asks two things:

* which steering command gives a path curvature (1/m, + = left), with the car's
  own pull to the right taken out, and
* how long to hold a throttle to travel a distance, counting the coasting after
  the throttle drops to 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from rc_autodrive.config import SimCarConfig
from rc_autodrive.models import STEERING_STRAIGHT


def _interp(table: tuple[tuple[float, float], ...], x: float) -> float:
    xs, ys = zip(*table)
    return float(np.interp(x, xs, ys))


@dataclass(frozen=True)
class Move:
    steering: float          # 0..100, 50 straight
    throttle: float          # %
    hold_s: float            # throttle on this long
    distance_m: float        # planned travel, including coasting
    curvature: float         # planned path curvature (1/m, + = left)


class CarModel:
    def __init__(self, car: SimCarConfig) -> None:
        self.car = car

    @property
    def pull_curvature(self) -> float:
        return math.radians(self.car.pull_dps) / self.car.pull_ref_mps

    @property
    def max_right(self) -> float:
        """Tightest right curvature (positive number)."""
        return max(s for _, s in self.car.steer_right) / self.car.right_lock_radius_m

    @property
    def max_left(self) -> float:
        return max(s for _, s in self.car.steer_left) / self.car.right_lock_radius_m

    def curvature_of(self, steering: float) -> float:
        """The path curvature a steering command gives, pull included."""
        pct = min(100.0, abs(steering - STEERING_STRAIGHT) * 2.0)
        if steering >= STEERING_STRAIGHT:
            share = -_interp(self.car.steer_right, pct)
        else:
            share = _interp(self.car.steer_left, pct)
        return share / self.car.right_lock_radius_m + self.pull_curvature

    def steering_for(self, kappa: float) -> float:
        """Steering command (0..100) for a path curvature (pull compensated, clamped)."""
        k = kappa - self.pull_curvature
        share = k * self.car.right_lock_radius_m
        if share >= 0:      # left
            table = self.car.steer_left
            share = min(share, max(s for _, s in table))
        else:
            table = self.car.steer_right
            share = min(-share, max(s for _, s in table))
        # invert the (pct -> share) table on its rising part
        pcts, shares = zip(*table)
        sh = np.maximum.accumulate(np.asarray(shares))
        idx = int(np.searchsorted(sh, share * 0.999999))
        idx = min(max(idx, 1), len(sh) - 1)
        a, b = sh[idx - 1], sh[idx]
        pct = pcts[idx - 1] + (pcts[idx] - pcts[idx - 1]) * ((share - a) / (b - a) if b > a else 1.0)
        pct = float(min(100.0, max(0.0, pct)))
        return STEERING_STRAIGHT + (pct / 2.0 if k < 0 else -pct / 2.0)

    def speed(self, throttle: float) -> float:
        c = self.car
        x0, v0 = c.speed_curve[0]
        if throttle >= x0:
            return _interp(c.speed_curve, throttle)
        if throttle >= c.keep_rolling_pct and x0 > c.keep_rolling_pct:
            return v0 * (0.5 + 0.5 * (throttle - c.keep_rolling_pct) / (x0 - c.keep_rolling_pct))
        return 0.0

    @property
    def go_throttle(self) -> float:
        """A sure start from a stop, still slow (calibration: breakaway + 5 %)."""
        return self.car.breakaway_pct + 5.0

    def throttle_for_speed(self, v: float) -> float:
        xs, ys = zip(*self.car.speed_curve)
        ys_m = np.maximum.accumulate(np.asarray(ys))
        return float(np.interp(v, ys_m, xs))

    def coast_m(self, v: float) -> float:
        return v * v / (2.0 * self.car.coast_decel_mps2)

    def hold_for(self, distance_m: float, throttle: float) -> float:
        """Throttle-on time that travels ``distance_m`` from a stop (with the coasting)."""
        v = max(self.speed(throttle), 1e-3)
        t = (distance_m - self.coast_m(v)) / v + self.car.speed_tau_s
        return float(max(0.12, t))

    def distance_for(self, hold_s: float, throttle: float) -> float:
        """How far a throttle-on time takes the car from a stop (``hold_for`` inverted)."""
        v = self.speed(throttle)
        return float(max(0.0, v * (hold_s - self.car.speed_tau_s) + self.coast_m(v)))

    def plan(self, distance_m: float, kappa: float, throttle: float | None = None) -> Move:
        thr = self.go_throttle if throttle is None else throttle
        steering = self.steering_for(kappa)
        return Move(steering, thr, self.hold_for(distance_m, thr), distance_m,
                    self.curvature_of(steering))

    @property
    def latency_s(self) -> float:
        return self.car.command_delay_s + self.car.video_delay_s
