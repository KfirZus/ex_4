"""Lateral controllers: they turn a path into a curvature command (1/m, left +).

Three laws, picked with ``pilot.steering``:

* ``pursuit`` - pure pursuit with a look-ahead that grows with speed, as on
  F1TENTH cars: L = clip(l0 + kv * v, l_min, l_max). Short at low speed for
  accuracy, long at high speed for stability.
* ``lqr`` - Apollo's lateral controller idea, scaled down: a feedback gain on
  (lateral error, heading error) from a discrete LQR, plus a feedforward of
  the path's own curvature so a steady bend needs no error to be held
  (Apollo calls it the open-loop part). The full-size version also models tire
  slip; at toy speeds the kinematic error model is enough.
* ``mpc`` - Apollo's MPC idea: plan the next N commands against the path's
  curvature ahead (a preview), with the steering lock as a hard limit and a
  penalty on changing the wheel, and use the first one. It sees a bend coming
  and turns in smoothly instead of reacting to the error.

All three run from the pose the car will have when the command lands
(``Predictor``), which is how the WiFi and camera delay is paid back.
"""

from __future__ import annotations

import collections
import math
from functools import lru_cache

import numpy as np
import numpy.typing as npt

from rc_autodrive.config import CarConfig, PilotConfig
from rc_autodrive.control.path import LocalPath
from rc_autodrive.models import STEERING_STRAIGHT

FloatArray = npt.NDArray[np.float64]


def kappa_max(car: CarConfig) -> float:
    """Tightest curvature the car can drive (1/m)."""
    return math.tan(math.radians(car.max_steer_deg)) / car.wheelbase_m


def steering_for(kappa: float, car: CarConfig) -> float:
    """Curvature -> steering 0..100 (0 = full left), the inverse of the car model."""
    wheel = math.degrees(math.atan(car.wheelbase_m * kappa))
    return max(0.0, min(100.0, STEERING_STRAIGHT - 50.0 * wheel / car.max_steer_deg))


def kappa_for(steering: float, car: CarConfig) -> float:
    return math.tan(math.radians(car.max_steer_deg) * (STEERING_STRAIGHT - steering) / 50.0) / car.wheelbase_m


class Predictor:
    """Where the car will be when this command lands, relative to the frame's pose.

    The frame shows the car ``latency_s`` ago. Replaying the commands sent
    since then through the kinematic model gives the pose to steer from.
    Commands are kept as (time, curvature, speed m/s).
    """

    def __init__(self, latency_s: float) -> None:
        self.latency_s = latency_s
        self._hist: collections.deque[tuple[float, float, float]] = collections.deque(maxlen=128)

    def record(self, t: float, kappa: float, v: float) -> None:
        self._hist.append((t, kappa, v))

    def pose(self, now: float) -> tuple[float, float, float]:
        start = now - self.latency_s
        x = y = yaw = 0.0
        hist = list(self._hist)
        for i, (t, k, v) in enumerate(hist):
            t_end = hist[i + 1][0] if i + 1 < len(hist) else now
            dt = min(t_end, now) - max(t, start)
            if dt <= 0:
                continue
            mid = yaw + 0.5 * v * k * dt
            x += v * dt * math.cos(mid)
            y += v * dt * math.sin(mid)
            yaw += v * k * dt
        return x, y, yaw

    def travelled(self, since: float, now: float) -> tuple[float, float]:
        """(distance m, heading change rad) driven between two times, by the commands."""
        ds = dpsi = 0.0
        hist = list(self._hist)
        for i, (t, k, v) in enumerate(hist):
            t_end = hist[i + 1][0] if i + 1 < len(hist) else now
            dt = min(t_end, now) - max(t, since)
            if dt > 0:
                ds += v * dt
                dpsi += v * k * dt
        return ds, dpsi


# -- pure pursuit (F1TENTH) ------------------------------------------------------
def pursuit_lookahead(v: float, cfg: PilotConfig) -> float:
    return min(cfg.pp_max_m, max(cfg.pp_min_m, cfg.pp_l0_m + cfg.pp_kv_s * v))


def pure_pursuit(path: LocalPath, v: float, cfg: PilotConfig) -> float:
    ld = pursuit_lookahead(v, cfg)
    d = np.hypot(path.x, path.y)
    ahead = np.flatnonzero((path.x > 0) & (d >= ld))
    k = int(ahead[0]) if ahead.size else int(np.argmax(d))
    tx, ty = float(path.x[k]), float(path.y[k])
    return 2.0 * ty / max(tx * tx + ty * ty, 1e-6)


# -- LQR (Apollo-style feedback + feedforward) ------------------------------------
def _error_model(v: float, dt: float) -> tuple[FloatArray, FloatArray]:
    """x = (lateral error, heading error); input = commanded minus path curvature.
    e_y' = v e_psi, e_psi' = v u, held for dt (exact discretisation)."""
    a = np.array([[1.0, v * dt], [0.0, 1.0]])
    b = np.array([[0.5 * v * v * dt * dt], [v * dt]])
    return a, b


@lru_cache(maxsize=256)
def lqr_gain(v_q: float, dt: float, q_y: float, q_psi: float, r: float) -> tuple[float, float]:
    """Discrete LQR gain for speed v (cached per speed step): solve the Riccati equation."""
    a, b = _error_model(v_q, dt)
    q = np.diag([q_y, q_psi])
    p = q.copy()
    for _ in range(500):
        bp = b.T @ p
        k = np.linalg.solve(np.array([[r]]) + bp @ b, bp @ a)
        p_new = q + a.T @ p @ (a - b @ k)
        if np.max(np.abs(p_new - p)) < 1e-9 * max(1.0, float(np.max(np.abs(p)))):
            p = p_new
            break
        p = p_new
    k = np.linalg.solve(np.array([[r]]) + b.T @ p @ b, b.T @ p @ a)
    return float(k[0, 0]), float(k[0, 1])


def lqr(path: LocalPath, v: float, dt: float, cfg: PilotConfig) -> float:
    e_y, e_psi, i = path.errors()
    kap = path.kappa
    # Feedforward: the path's curvature a little ahead (the wheel needs time to get there).
    j = min(len(kap) - 1, i + max(1, int(round(v * cfg.lqr_preview_s / path.ds))))
    k_ff = float(np.mean(kap[i:j + 1]))
    v_q = max(cfg.lqr_min_speed_mps, round(v / 0.02) * 0.02)
    k1, k2 = lqr_gain(v_q, round(dt, 4), cfg.lqr_q_lat, cfg.lqr_q_head, cfg.lqr_r)
    return k_ff - (k1 * e_y + k2 * e_psi)


# -- MPC (Apollo-style, preview of the path's curvature) ---------------------------
def mpc(path: LocalPath, v: float, dt: float, cfg: PilotConfig, k_lim: float, k_prev: float) -> float:
    """Box-constrained linear MPC on the error model, solved as a small dense QP.

    State x_k = (e_y, e_psi). Command u_k = curvature, the path ahead has
    curvature r_k at the distance the car reaches at step k. Minimise
    sum x' Q x + r (u - r_k)^2 + r_d (u_k - u_k-1)^2 with |u| <= k_lim.
    """
    n = cfg.mpc_steps
    v = max(v, cfg.lqr_min_speed_mps)
    if cfg.mpc_horizon_m > 0:          # a slow car: stretch the steps to cover the horizon
        dt = max(dt, cfg.mpc_horizon_m / (n * v))
    e_y, e_psi, i = path.errors()
    kap = path.kappa
    idx = np.minimum(len(kap) - 1, i + np.round(v * dt * np.arange(n) / path.ds).astype(int))
    ref = kap[idx]
    a, b = _error_model(v, dt)
    # x_k+1 = A x_k + B (u_k - ref_k): stack as X = F x0 + G W with W = U - ref.
    f = np.zeros((2 * n, 2))
    g = np.zeros((2 * n, n))
    ak = np.eye(2)
    for k in range(n):
        ak = a @ ak
        f[2 * k:2 * k + 2] = ak
        for j in range(k + 1):
            g[2 * k:2 * k + 2, j] = (np.linalg.matrix_power(a, k - j) @ b)[:, 0]
    qd = np.tile([cfg.lqr_q_lat, cfg.lqr_q_head], n)
    d = np.eye(n) - np.eye(n, k=-1)                     # u_k - u_k-1
    h = g.T @ (qd[:, None] * g) + cfg.lqr_r * np.eye(n) + cfg.mpc_r_rate * d.T @ d
    x0 = np.array([e_y, e_psi])
    e0 = np.zeros(n)
    e0[0] = k_prev
    lin = g.T @ (qd * (f @ x0)) + cfg.mpc_r_rate * d.T @ (d @ ref - e0)
    lo, hi = -k_lim - ref, k_lim - ref
    w = np.clip(np.linalg.solve(h, -lin), lo, hi)
    step = 1.0 / float(np.linalg.eigvalsh(h).max())
    for _ in range(cfg.mpc_iters):                      # projected gradient for the limits
        w = np.clip(w - step * (h @ w + lin), lo, hi)
    return float(w[0] + ref[0])
