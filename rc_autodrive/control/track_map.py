"""A map of the track, learned on the first lap, and a racing line on it.

F1TENTH cars map the track with a lidar first and plan a racing line and a
speed profile on the map. This car has one low camera and no odometer, so the
map here is the track's curvature along its length, kappa(s), recorded from
what the car drives:

* recording: every frame adds the distance and the curvature driven (from the
  commands through the car model). The lap is closed when the newest stretch
  of curvature repeats the stretch at the start: the car is back where it
  began. Distances are in the car model's units; a wrong speed calibration
  scales them all alike, so the map stays consistent with itself.
* localization: on later laps the position s is dead-reckoned and corrected
  by matching the last stretch of driven curvature against the map.
* racing line: sideways offsets n(s) within the lane that minimise the
  curvature the car drives (the minimum-curvature line of F1TENTH), and the
  speed profile on it. The car can see only ~0.5 m ahead; the map tells it a
  corner is coming long before.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from rc_autodrive.config import PilotConfig
from rc_autodrive.control.speed_profile import speed_profile

FloatArray = npt.NDArray[np.float64]


def _norm_corr(a: FloatArray, b: FloatArray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b) / den if den > 1e-12 else 0.0


def _smooth(a: FloatArray, n: int, periodic: bool = False) -> FloatArray:
    """Moving average over n samples: the driven curvature carries the steering's jitter."""
    if n <= 1 or len(a) < n:
        return np.asarray(a, np.float64)
    h = n // 2
    pad = np.concatenate([a[-h:], a, a[:h]]) if periodic else np.pad(a, h, mode="edge")
    return np.convolve(pad, np.ones(n) / n, mode="valid")[:len(a)]


def min_curvature_offsets(kappa: FloatArray, ds: float, n_max: float, smooth: float = 1e-3,
                          iters: int = 3000) -> FloatArray:
    """Sideways offsets n(s) (m, left +, |n| <= n_max) that minimise the curvature driven.

    Small-offset model of a closed lap: the offset path bends
    kappa + n'' + kappa^2 n. Minimise its sum of squares, plus a little n'^2
    for a smooth line, inside the lane: a box-constrained quadratic program,
    solved with accelerated projected gradient (FISTA), a few hundred
    variables, no solver library needed.
    """
    n = len(kappa)
    eye = np.eye(n)
    d2 = (np.roll(eye, 1, axis=1) - 2 * eye + np.roll(eye, -1, axis=1)) / (ds * ds)
    d1 = (np.roll(eye, -1, axis=1) - eye) / ds
    m = d2 + np.diag(kappa * kappa)
    h = m.T @ m + smooth * d1.T @ d1 + 1e-6 * eye
    g = m.T @ kappa
    step = 1.0 / float(np.linalg.eigvalsh(h).max())
    x = np.zeros(n)
    y = x.copy()
    t = 1.0
    for _ in range(iters):
        x_new = np.clip(y - step * (h @ y + g), -n_max, n_max)
        t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        y = x_new + (t - 1.0) / t_new * (x_new - x)
        x, t = x_new, t_new
    return x


@dataclass(frozen=True)
class LapMap:
    ds: float
    kappa: FloatArray          # curvature of the lane center driven on lap 1
    offset: FloatArray         # racing line: sideways offset from the center, left +
    kappa_line: FloatArray     # curvature of the racing line
    v: FloatArray              # speed profile on the racing line, m/s

    @property
    def length_m(self) -> float:
        return len(self.kappa) * self.ds

    def at(self, arr: FloatArray, s: FloatArray | float) -> FloatArray:
        idx = (np.round(np.asarray(s) / self.ds).astype(int)) % len(arr)
        return arr[idx]


class TrackMap:
    def __init__(self, cfg: PilotConfig, lane_room_m: float, v_max: float, a_lat: float,
                 a_acc: float, a_dec: float) -> None:
        self._cfg = cfg
        self.ds = cfg.map_ds_m
        self._room = lane_room_m
        self._limits = (v_max, a_lat, a_acc, a_dec)
        self._kappa: list[float] = []      # recorded, one per ds
        self._acc_s = 0.0
        self._acc_k = 0.0
        self.map: LapMap | None = None
        self.s = 0.0                       # position along the map (meters, model units)
        self.confidence = 0.0
        self._recent: list[float] = []     # driven curvature since the last match, one per ds
        self._since_match = 0.0
        self._ready = False
        self._win = max(1, int(round(cfg.map_smooth_m / self.ds)))
        self._since_check = 0.0

    @property
    def ready(self) -> bool:
        """The map is used while the matches hold up (with some hysteresis, so a single
        poor match on a featureless stretch does not switch the racing line off and on)."""
        return self.map is not None and self._ready

    def _update_ready(self) -> None:
        lim = self._cfg.map_min_match
        self._ready = self.map is not None and self.confidence >= (lim - 0.2 if self._ready else lim)

    def update(self, ds: float, dpsi: float, valid: bool = True) -> None:
        """Feed what the car drove since the last call (distance m, heading change rad)."""
        if ds <= 0:
            return
        self._acc_s += ds
        self._acc_k += dpsi
        while self._acc_s >= self.ds:
            k = self._acc_k / self._acc_s if valid else math.nan
            self._acc_s -= self.ds
            self._acc_k = k * self._acc_s if valid else 0.0
            self._sample(k)

    def _sample(self, k: float) -> None:
        if self.map is None:
            self._kappa.append(0.0 if math.isnan(k) else k)
            self._try_close()
            return
        self.s = (self.s + self.ds) % self.map.length_m
        self._recent.append(0.0 if math.isnan(k) else k)
        self._recent = self._recent[-int(self._cfg.map_match_m / self.ds):]
        self._since_match += self.ds
        if self._since_match >= self._cfg.map_rematch_m:
            self._since_match = 0.0
            self._localize()

    def _try_close(self) -> None:
        """The lap is closed when everything driven since L meters ago repeats what was
        driven before: the correlation over the whole overlap, not just the newest
        stretch, and only once the overlap is a good part of the lap. A track that
        repeats a shape (two equal hairpins) matches a short stretch at the wrong L;
        it does not match over a third of a lap.

        All lap lengths are scored at once with an FFT (the curvature is centred
        on its mean once, not per window), every ``map_check_m`` of driving: the
        per-length loop of the first version took 45-115 ms on the real car,
        every 10 cm (log 2026-12-20).
        """
        cfg = self._cfg
        w = int(cfg.map_match_m / self.ds)
        n = len(self._kappa)
        if n * self.ds < cfg.map_min_lap_m + cfg.map_match_m:
            return
        self._since_check += self.ds
        if self._since_check < cfg.map_check_m:
            return
        self._since_check = 0.0
        k = _smooth(np.asarray(self._kappa), self._win)
        if np.std(k[-w:]) < 0.2:          # a straight matches every straight: wait for a bend
            return
        c = k - k.mean()
        size = 1 << int(math.ceil(math.log2(2 * n)))
        f = np.fft.rfft(c, size)
        cross = np.fft.irfft(f * np.conj(f), size)[:n]          # sum_i c[i + L] c[i]
        sq = np.concatenate([[0.0], np.cumsum(c * c)])
        lags = np.arange(n)
        den = np.sqrt((sq[n] - sq[lags]) * sq[n - lags])         # |c[L:]| |c[:n-L]|
        corr = np.where(den > 1e-12, cross / np.maximum(den, 1e-12), 0.0)
        lo = int(cfg.map_min_lap_m / self.ds)
        hi = n - w
        if hi <= lo:
            return
        best_l = lo + int(np.argmax(corr[lo:hi + 1]))
        best = float(corr[best_l])
        if best < cfg.map_close_corr or n - best_l < max(w, cfg.map_confirm_frac * best_l):
            return
        lap_k = np.asarray(self._kappa)[n - best_l:]   # the last full lap, ending where the car is now
        turn = float(np.sum(lap_k)) * self.ds
        if abs(abs(turn) - 2 * math.pi) < cfg.map_turn_tol * 2 * math.pi:
            self._build(lap_k, position=0.0)
        elif n * self.ds > cfg.map_max_record_m:
            self._kappa = self._kappa[-int(cfg.map_max_record_m / 2 / self.ds):]   # give up the oldest half

    def _build(self, lap: FloatArray, position: float) -> None:
        cfg = self._cfg
        v_max, a_lat, a_acc, a_dec = self._limits
        kap = _smooth(lap, self._win, periodic=True)
        # Raceline on a coarser grid (the solver is dense), back to ds.
        step = max(1, int(round(cfg.raceline_ds_m / self.ds)))
        coarse = kap[::step]
        n_max = max(0.0, self._room)
        off_c = min_curvature_offsets(coarse, step * self.ds, n_max) if n_max > 0 and cfg.raceline else np.zeros_like(coarse)
        h = step * self.ds
        k_line_c = coarse + (np.roll(off_c, -1) - 2 * off_c + np.roll(off_c, 1)) / (h * h) + coarse ** 2 * off_c
        grid = np.arange(len(kap))
        knots = np.arange(len(coarse)) * step
        off = np.interp(grid, knots, off_c, period=len(kap))
        k_line = np.interp(grid, knots, k_line_c, period=len(kap))
        v = speed_profile(k_line, self.ds, v_max, a_lat, a_acc, a_dec, closed=True)
        self.map = LapMap(self.ds, kap, off, k_line, v)
        self.s = position
        self.confidence = 1.0
        self._ready = True
        self._recent = list(lap[-int(cfg.map_match_m / self.ds):])

    def _localize(self) -> None:
        """Correct s by matching the last stretch driven against the map, near the guess."""
        assert self.map is not None
        cfg = self._cfg
        rec = np.asarray(self._recent)
        w = len(rec)
        if w < 10 or np.std(rec) < 0.2:
            return                         # on a straight there is nothing to match
        # What the car drives is the racing line once it is in use, the center before.
        m = self.map.kappa_line if self._cfg.raceline and self._ready else self.map.kappa
        rec = _smooth(rec, self._win)
        n = len(m)
        guess = int(round(self.s / self.ds))
        span = int(cfg.map_search_m / self.ds)
        best, best_end = -1.0, guess
        for end in range(guess - span, guess + span + 1):
            idx = np.arange(end - w + 1, end + 1) % n
            c = _norm_corr(rec, m[idx])
            if c > best:
                best, best_end = c, end
        self.confidence = 0.7 * self.confidence + 0.3 * max(0.0, best)
        if best >= cfg.map_min_match:
            self.s = (best_end % n) * self.ds
        self._update_ready()

    def ahead(self, arr_name: str, dist: FloatArray) -> FloatArray:
        """Map values at these distances ahead of the car's position."""
        assert self.map is not None
        return self.map.at(getattr(self.map, arr_name), self.s + dist)
