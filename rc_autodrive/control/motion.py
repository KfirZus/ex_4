"""How the car moves for a command: the car model, corrected live (FR-46, FR-47).

The pilot sees each frame ``latency_s`` late (real car: 0.65-0.9 s, mostly the
WiFi video). It steers from where the car WILL be when its command lands: the
commands sent since the frame are replayed through a kinematic bicycle model.
That model is the measured car (``car.speed_curve``, ``car.steer_curve_*``),
and with ``pilot.live_model`` also what the camera measured while driving: how
much faster than the model the car turns on each side, and its pull with the
wheel straight (``LiveModel``), and per steering size (``live_curve``).

Standing start: after a stop the car counts as standing until the camera
sees the floor move. Then it is taken to have started when that frame was
taken (``latency_s`` earlier) and to reach its speed over START_RAMP_S.
Real runs 2026-12-16 17:33-17:38: from a standstill the model had the car
already turning 19 deg into the first corner while it was only setting off.
"""

from __future__ import annotations

import collections
import json
import logging
import math
import time
from pathlib import Path

import numpy as np

from rc_autodrive.config import CarConfig, PilotConfig
from rc_autodrive.control.live_model import LiveModel

# live_curve: steering sizes (% of full lock from straight) that get their own correction
SIZE_EDGES = np.array([0.0, 6.0, 10.0, 14.0, 20.0, 28.0, 40.0, 65.0, 100.01])
CURVE_RATE = 0.06        # learning rate per measured frame (~1 s of frames in that size to move most of the way)
CURVE_MIN_RATE = 0.05    # rad/s (3 deg/s): turns slower than this the model expects are not measured
CURVE_RANGE = (0.15, 2.5)
CURVE_STEADY_S = 0.2     # the command must have been in the same size this long (the car settled)
STAND_S = 0.5            # throttle 0 this long = the car stands
START_RAMP_S = 0.4       # from moving off to full speed (17:33-17:38: the floor's motion grew over ~0.4 s)
START_GIVE_UP_S = 0.6    # driving this much longer than latency_s and still no motion seen: assume it moves

log = logging.getLogger(__name__)


class CarMotion:
    def __init__(self, cfg: PilotConfig, car: CarConfig) -> None:
        self._cfg = cfg
        self._car = car
        self.live = LiveModel()          # the real speed and left/right steering, measured while driving
        self._sent: collections.deque[tuple[float, float, float]] = collections.deque(maxlen=64)
        # live_curve: real turn / the model's, per steering size, [left, right]
        self.size_gain = np.ones((2, len(SIZE_EDGES) - 1))
        # standing start
        self.standing = True
        self._start_t: float | None = None    # when the car set off (command time), once seen moving
        self._stop_since: float | None = 0.0  # throttle 0 since then
        self._go_since: float | None = None   # throttle on since then (while standing)

    def speed_mps(self, throttle_pct: float) -> float:
        """Speed model: car.speed_curve / max_speed_mps (measured on the car) at this throttle %."""
        return self._car.speed_mps(throttle_pct)

    def curvature(self, steering: float) -> float:
        """Path curvature (1/m, left +) the car model gives for this steering command."""
        return math.tan(self._car.wheel_rad(steering)) / self._car.wheelbase_m

    @staticmethod
    def _size(steering: float) -> tuple[int, int]:
        """(side 0 left / 1 right, size bin) of a steering command."""
        off = 2.0 * (steering - 50.0)                   # + = right, % of full lock
        b = int(np.searchsorted(SIZE_EDGES, abs(off), side="right")) - 1
        return (1 if off > 0 else 0), max(0, min(len(SIZE_EDGES) - 2, b))

    def true_curvature(self, steering: float) -> float:
        """curvature(), times what live_curve measured for this steering size."""
        k = self.curvature(steering)
        if not self._cfg.live_curve or k == 0.0:
            return k
        side, b = self._size(steering)
        return k * float(self.size_gain[side, b])

    def learn(self, t: float, measured_rate: float) -> None:
        """live_curve: the camera measured ``measured_rate`` (rad/s, left +) for the command in force at ``t``.

        The 16:30 run of 2026-12-16: small right commands turned 6-11 deg/s, the
        table said 17-31; the delay prediction then had the car turning into a
        corner it was driving straight past. One table fits no car and battery:
        each steering size learns its own correction from the camera.
        """
        if not self._cfg.live_curve or math.isnan(measured_rate):
            return
        cmd = None
        for i, (t0, st, sp) in enumerate(self._sent):
            if t0 > t:
                break
            cmd = (i, t0, st, sp)
        if cmd is None:
            return
        i, t0, steer, speed = cmd
        if self._moving_share(t - CURVE_STEADY_S) < 1.0:
            return                                              # setting off: not a steady turn
        size = self._size(steer)
        # The same size held for CURVE_STEADY_S before t: the car has settled into that turn
        hist = list(self._sent)
        j = i
        while hist[j][0] > t - CURVE_STEADY_S:
            if j == 0 or self._size(hist[j - 1][1]) != size:
                return
            j -= 1
        v = self.speed_mps(speed)
        k = self.curvature(steer)
        sv, sk = self.split(k > 0)
        expected = v * sv * k * sk                              # before this size's correction
        if abs(expected) < CURVE_MIN_RATE or v <= 0:
            return
        ratio = (measured_rate - self.pull()) / expected
        ratio = min(CURVE_RANGE[1], max(CURVE_RANGE[0], ratio))
        g = self.size_gain[size]
        self.size_gain[size] = g + CURVE_RATE * (ratio - g)

    def max_curvature(self) -> float:
        """The tighter full-lock curvature (1/m) of the two sides."""
        return math.tan(self._car.lock_rad()) / self._car.wheelbase_m

    def split(self, left: bool) -> tuple[float, float]:
        """The measured turn gain split into (speed factor, curvature factor).

        The camera sees only the turn rate = speed x curvature. A charged battery
        makes the car faster (2026-12-12: ~4x), a steering that does more than
        the model curves harder (2026-12-15: small commands turned 2.5x the model,
        while full lock turned less): live_speed_share of the gain is put on the speed.
        """
        g = self.live.gain(left) if self._cfg.live_model else 1.0
        share = self._cfg.live_speed_share
        return g ** share, g ** (1.0 - share)

    def pull(self) -> float:
        """Turn rate (rad/s, left +) the car makes with the wheel straight (live_model; else 0)."""
        return self.live.bias if self._cfg.live_model else 0.0

    def record(self, now: float, steering: float, speed: float) -> None:
        """A command sent at ``now``; it holds until the next one."""
        self._sent.append((now, steering, speed))
        if speed <= 0:
            self._go_since = None
            if self._stop_since is None:
                self._stop_since = now
            if now - self._stop_since >= STAND_S:
                self.standing, self._start_t = True, None
            return
        self._stop_since = None
        if self.standing:
            if self._go_since is None:
                self._go_since = now
            elif now - self._go_since > self._cfg.latency_s + START_GIVE_UP_S:
                self._set_off(self._go_since)          # the camera never saw it: assume it went

    def saw_motion(self, now: float, moving: bool) -> None:
        """The camera's frame at ``now`` (taken latency_s earlier) shows the floor moving or not."""
        if moving and self.standing and self._go_since is not None:
            self._set_off(max(self._go_since, now - self._cfg.latency_s))

    def _set_off(self, t: float) -> None:
        self.standing, self._start_t = False, t

    def _moving_share(self, t: float) -> float:
        """0..1: how much of its speed the car has at command time ``t`` (standing start)."""
        if self.standing:
            return 0.0
        if self._start_t is None:
            return 1.0
        return max(0.0, min(1.0, (t - self._start_t) / START_RAMP_S))

    # -- live_curve memory between runs ----------------------------------------------------

    def save(self, path: Path) -> None:
        data = {"size_gain": self.size_gain.round(4).tolist(), "size_edges": SIZE_EDGES.tolist(),
                "live": self.live.state(), "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            tmp.replace(path)
        except OSError as exc:
            log.warning("could not save the learned steering to %s: %s", path, exc)

    def load(self, path: Path) -> bool:
        """Start from what earlier runs learned. False if there is nothing usable."""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            gain = np.array(data["size_gain"], float)
            if gain.shape != self.size_gain.shape or data.get("size_edges") != SIZE_EDGES.tolist():
                return False
            self.size_gain = np.clip(gain, *CURVE_RANGE)
            self.live.load(data["live"])
        except (OSError, ValueError, KeyError, TypeError):
            return False
        log.info("learned steering loaded from %s (saved %s)", path, data.get("saved", "?"))
        return True

    def model_rate(self, t: float) -> float:
        """Turn rate (rad/s, left +) the plain car model expects from the command in force at ``t``."""
        steer = speed = None
        for t0, st, sp in self._sent:
            if t0 > t:
                break
            steer, speed = st, sp
        if steer is None or speed is None:
            return 0.0
        return self.speed_mps(speed) * self.curvature(steer)

    def steering_for(self, kappa: float, throttle_pct: float) -> float:
        """The steering command (0..100) that makes the car really drive this curvature (1/m, left +).

        live_model: the car's measured pull is taken back, and the wheel asked
        for is the one that, with the turn response measured on that side,
        gives the curve. car.steer_curve_*: the command that really gives that
        wheel angle (the real steering is far from linear).
        """
        car = self._car
        v = self.speed_mps(throttle_pct)
        k = kappa - (self.pull() / (v * self.split(kappa > 0)[0]) if v > 0.01 else 0.0)
        k /= self.split(k > 0)[1]
        steering = max(0.0, min(100.0, car.steering_for(math.atan(car.wheelbase_m * k))))   # FR-15
        if not self._cfg.live_curve or k == 0.0:
            return steering
        # live_curve: the command whose measured curvature is k; the corrected table may not rise
        # everywhere, so the smallest command reaching k (else the one turning hardest that way)
        side = -1.0 if k > 0 else 1.0                              # left = below 50
        cands = 50.0 + side * np.linspace(0.0, 50.0, 101)
        ks = np.array([abs(self.true_curvature(float(s))) for s in cands])
        reach = np.flatnonzero(ks >= abs(k))
        j = int(reach[0]) if reach.size else int(np.argmax(ks))
        if j > 0 and reach.size:                                   # between the two sizes around k
            k0, k1 = ks[j - 1], ks[j]
            f = (abs(k) - k0) / (k1 - k0) if k1 > k0 else 1.0
            return float(cands[j - 1] + f * (cands[j] - cands[j - 1]))
        return float(cands[j])

    def predict_pose(self, now: float) -> tuple[float, float, float]:
        """Car pose (forward, left, yaw) at ``now`` relative to its pose ``latency_s`` earlier.

        Integrates the commands actually sent in between (each holds until the
        next) with the kinematic bicycle model, turning as the car really turns.
        """
        start = now - self._cfg.latency_s
        x = y = yaw = 0.0
        hist = list(self._sent)
        for i, (t, steer, speed) in enumerate(hist):
            t_end = hist[i + 1][0] if i + 1 < len(hist) else now
            dt = min(t_end, now) - max(t, start)
            if dt <= 0:
                continue
            v = self.speed_mps(speed) * self._moving_share(max(t, start) + 0.5 * dt)
            k = self.true_curvature(steer)
            sv, sk = self.split(k > 0)
            rate = v * sv * k * sk + (self.pull() if v > 0 else 0.0)
            yaw_mid = yaw + 0.5 * rate * dt
            x += v * sv * dt * math.cos(yaw_mid)
            y += v * sv * dt * math.sin(yaw_mid)
            yaw += rate * dt
        return x, y, yaw
