"""The simulated car: how the real WLtoys car answers a command (milestone 3).

What it copies from the real car (measured Dec 2026, see ``SimCarConfig``):

* Delay: a command reaches the wheels ``command_delay_s`` later, and a camera
  frame reaches the PC ``video_delay_s`` after it was taken. Together they are
  the 0.65-0.80 s seen between a command and visible motion.
* Stiction: from a standstill nothing moves below ``breakaway_pct``; once
  rolling it keeps going down to ``keep_rolling_pct``. Throttle 0 coasts to a
  stop at ``coast_decel_mps2``, so a stop is not instant.
* Steering: nonlinear and different per side (left is weaker), from the
  calibration drive's tables; the servo needs ``steer_full_s`` to reach full
  lock; with the wheel centered the car still pulls right (``pull_dps``).
* Spread: each move (start from a standstill) draws a random speed factor and
  steering factor, so the same command never lands exactly the same place.
  Seeded, so a run repeats exactly.

The model is kinematic (no sliding): at toy speeds the wheels grip.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from rc_autodrive.config import SimCarConfig
from rc_autodrive.models import STEERING_STRAIGHT, DriveCommand
from rc_autodrive.world.board import Board, Label
from rc_autodrive.world.pose import Pose


def _interp(table: tuple[tuple[float, float], ...], x: float) -> float:
    xs = [p[0] for p in table]
    ys = [p[1] for p in table]
    return float(np.interp(x, xs, ys))


@dataclass
class CarState:
    pose: Pose
    speed_mps: float = 0.0
    wheel: float = 0.0          # servo position: -1 full left .. +1 full right (command scale)
    rolling: bool = False
    odometer_m: float = 0.0
    yaw_rate: float = 0.0       # rad/s, + = left
    moves: int = 0              # starts from a standstill


class SimCar:
    """One car on one board. ``step`` advances it; commands arrive after the delay."""

    def __init__(self, cfg: SimCarConfig, start: Pose, board: Board | None = None) -> None:
        self.cfg = cfg
        self.board = board
        self.state = CarState(start)
        self._rng = np.random.default_rng(cfg.seed)
        self._speed_gain = 1.0
        self._steer_gain = 1.0
        self._queue: list[tuple[float, DriveCommand]] = []
        self._active = DriveCommand.neutral()
        self.time_s = 0.0
        self._labels = board.label_map(0.002, 0.05) if board is not None else None

    # -- commands -------------------------------------------------------------
    def send(self, command: DriveCommand) -> None:
        """The PC sends a command now; the car acts on it ``command_delay_s`` later."""
        self._queue.append((self.time_s + self.cfg.command_delay_s, command))

    @property
    def active(self) -> DriveCommand:
        """The command the wheels are following right now."""
        return self._active

    # -- the car's answer to a command ----------------------------------------
    def target_speed(self, throttle_pct: float) -> float:
        """Steady speed (m/s) a throttle gives once rolling, before the move's spread."""
        c = self.cfg
        x0, v0 = c.speed_curve[0]
        if throttle_pct >= x0:
            v = _interp(c.speed_curve, throttle_pct)
        elif throttle_pct >= c.keep_rolling_pct and x0 > c.keep_rolling_pct:
            # between keep-rolling and the curve: half the curve's first speed at keep-rolling
            v = v0 * (0.5 + 0.5 * (throttle_pct - c.keep_rolling_pct) / (x0 - c.keep_rolling_pct))
        else:
            v = 0.0
        return v * c.battery

    def curvature(self, wheel: float) -> float:
        """Path curvature (1/m, + = left) for a servo position, without the pull."""
        c = self.cfg
        pct = min(100.0, abs(wheel) * 100.0)
        if wheel >= 0:
            frac = -_interp(c.steer_right, pct)
        else:
            frac = _interp(c.steer_left, pct)
        return frac / c.right_lock_radius_m

    @property
    def pull_curvature(self) -> float:
        return math.radians(self.cfg.pull_dps) / self.cfg.pull_ref_mps

    def step(self, dt: float) -> None:
        c, s = self.cfg, self.state
        self.time_s += dt
        while self._queue and self._queue[0][0] <= self.time_s + 1e-9:
            self._active = self._queue.pop(0)[1]
        cmd = self._active
        # servo
        target_wheel = (cmd.steering - STEERING_STRAIGHT) / STEERING_STRAIGHT
        max_dw = dt / c.steer_full_s
        s.wheel += max(-max_dw, min(max_dw, target_wheel - s.wheel))
        # throttle with stiction
        thr = cmd.speed
        drive = thr >= c.keep_rolling_pct and (s.rolling or thr >= c.breakaway_pct)
        if drive and not s.rolling:
            s.rolling = True
            s.moves += 1
            self._speed_gain = float(np.clip(1.0 + c.speed_noise * self._rng.standard_normal(),
                                             0.5, 1.5))
            self._steer_gain = float(np.clip(1.0 + c.steer_noise * self._rng.standard_normal(),
                                             0.5, 1.5))
        if drive:
            v_t = self.target_speed(thr) * self._speed_gain
            s.speed_mps += (v_t - s.speed_mps) * min(1.0, dt / c.speed_tau_s)
        else:
            s.speed_mps = max(0.0, s.speed_mps - c.coast_decel_mps2 * dt)
            if s.speed_mps == 0.0:
                s.rolling = False
        # kinematic move along an arc
        kappa = self.curvature(s.wheel) * self._steer_gain + self.pull_curvature
        v = s.speed_mps
        s.yaw_rate = v * kappa
        p = s.pose
        mid = p.yaw + 0.5 * s.yaw_rate * dt
        s.pose = Pose(p.x + v * math.cos(mid) * dt, p.y + v * math.sin(mid) * dt,
                      p.yaw + s.yaw_rate * dt)
        s.odometer_m += v * dt

    # -- where the car is -----------------------------------------------------
    @property
    def on_board(self) -> bool:
        """Is the car's center still on the board (not past its edge)?"""
        if self._labels is None:
            return True
        lab = self._labels.at(np.array([[self.state.pose.x, self.state.pose.y]]))[0]
        return int(lab) != int(Label.OFF_BOARD)

    def lane_offset(self) -> tuple[float, float]:
        """(distance along the middle line, signed offset from it; + = left)."""
        if self.board is None:
            return 0.0, 0.0
        idx, off = self.board.nearest(np.array([[self.state.pose.x, self.state.pose.y]]))
        return float(self.board.s[idx[0]]), float(off[0])
