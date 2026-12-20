"""The line ahead as a path on the floor, in the car's frame (x forward, y left, meters).

Everything the controllers need comes from here: the path from the detected
line (or from an edge line, a half lane width inside it), shifted sideways
for a racing line, seen from where the car will be when the command lands,
and the car's lateral and heading error to it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def _curvature(x: FloatArray, y: FloatArray) -> FloatArray:
    dx, dy = np.gradient(x), np.gradient(y)
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    return (dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-12)


@dataclass(frozen=True)
class LocalPath:
    x: FloatArray          # samples every ``ds`` along the path, near to far
    y: FloatArray
    seen_m: float          # arc length actually seen; beyond it the path is extrapolated
    ds: float

    @classmethod
    def from_floor(cls, fwd: FloatArray, left: FloatArray, reach_m: float, ds: float = 0.01,
                   max_order: int = 2) -> "LocalPath | None":
        """Fit left = poly(forward) through floor points; extend straight past the last point.

        The camera sees only so far: past the farthest point the path goes on
        along its end direction, so a target point can always be placed, and
        ``seen_m`` remembers where the real line ends (the speed planner must
        not trust what lies beyond).
        """
        if len(fwd) < 4:
            return None
        span = float(fwd.max() - fwd.min())
        order = 2 if span > 0.12 and len(fwd) >= 12 and max_order >= 2 else 1
        coeffs = np.polyfit(fwd, left, order)
        f0, f1 = float(fwd.min()), float(fwd.max())
        f0 = min(f0, 0.0)                               # start at (or behind) the car
        xs = np.arange(f0, max(f1, reach_m) + ds, ds)
        ys = np.polyval(coeffs, np.minimum(xs, f1))
        beyond = xs > f1
        if beyond.any():
            tangent = float(np.polyval(np.polyder(coeffs), f1))
            ys[beyond] += tangent * (xs[beyond] - f1)
        path = cls._resampled(xs, ys, ds, 0.0)
        seen = float(np.sum(np.hypot(np.diff(xs[~beyond]), np.diff(ys[~beyond])))) if (~beyond).sum() > 1 else 0.0
        return LocalPath(path.x, path.y, seen, ds)

    @staticmethod
    def _resampled(x: FloatArray, y: FloatArray, ds: float, seen: float) -> "LocalPath":
        seg = np.hypot(np.diff(x), np.diff(y))
        s = np.concatenate([[0.0], np.cumsum(seg)])
        if s[-1] <= ds:
            return LocalPath(x, y, seen, ds)
        s_new = np.arange(0.0, s[-1], ds)
        return LocalPath(np.interp(s_new, s, x), np.interp(s_new, s, y), seen, ds)

    @property
    def s(self) -> FloatArray:
        return np.arange(len(self.x)) * self.ds

    @property
    def heading(self) -> FloatArray:
        return np.unwrap(np.arctan2(np.gradient(self.y), np.gradient(self.x)))

    @property
    def kappa(self) -> FloatArray:
        """Curvature (1/m, left +), lightly smoothed: second differences of a fit are noisy."""
        k = _curvature(self.x, self.y)
        if len(k) > 7:
            k = np.convolve(np.pad(k, 3, mode="edge"), np.ones(7) / 7, mode="valid")
        return k

    def shifted(self, offset: float | FloatArray) -> "LocalPath":
        """The path moved sideways by ``offset`` (m, left +; one value or one per sample)."""
        h = self.heading
        off = np.broadcast_to(np.asarray(offset, np.float64), self.x.shape)
        p = self._resampled(self.x - off * np.sin(h), self.y + off * np.cos(h), self.ds, self.seen_m)
        return LocalPath(p.x, p.y, self.seen_m, self.ds)

    def seen_from(self, px: float, py: float, yaw: float) -> "LocalPath":
        """The same path in the frame of a car at (px, py, yaw) of this frame."""
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = self.x - px, self.y - py
        return LocalPath(dx * c + dy * s, -dx * s + dy * c, self.seen_m, self.ds)

    def nearest_index(self) -> int:
        """The path point nearest the car (the origin), searching forward from the start."""
        return int(np.argmin(self.x * self.x + self.y * self.y))

    def errors(self) -> tuple[float, float, int]:
        """(lateral error, heading error, index): the car's offset from the path (m, car left
        of the path +) and its heading relative to the path (rad, car turned left +)."""
        i = self.nearest_index()
        th = float(self.heading[i])
        e_y = float(self.x[i] * math.sin(th) - self.y[i] * math.cos(th))
        e_psi = float(-math.atan2(math.sin(th), math.cos(th)))
        return e_y, e_psi, i

    def ahead(self, i: int) -> "LocalPath":
        """The part of the path from index ``i`` on."""
        return LocalPath(self.x[i:], self.y[i:], max(0.0, self.seen_m - i * self.ds), self.ds)
