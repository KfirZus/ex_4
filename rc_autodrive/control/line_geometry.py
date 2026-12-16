"""Floor geometry of the seen lines (meters, forward / left of the car)."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np


def line_curvature(fwd: np.ndarray, left: np.ndarray, min_chord_m: float = 0.05) -> float:
    """Curvature (1/m, left positive) of the floor line through these points, near to far.

    The points are turned so the chord (first to last point) is the x axis,
    then a parabola is fitted and its curvature taken mid-chord, so the line
    may run in any direction. The old fit of left = f(forward), read at the
    far end, broke down where the line runs nearly across the car (entering,
    or seen from inside, a tight bend): it read a 0.08 m bend as ~2 /m, and in
    the right bend of 2026-12-12 it read the line as bending LEFT (+10..+15 /m),
    which swung the wheel to full left at the exit. 0 when the line is too short.
    """
    if len(fwd) < 6:
        return 0.0
    x, y = np.asarray(fwd, float), np.asarray(left, float)
    dx, dy = x[-1] - x[0], y[-1] - y[0]
    chord = math.hypot(dx, dy)
    if chord < min_chord_m:
        return 0.0
    ux, uy = dx / chord, dy / chord
    along = (x - x[0]) * ux + (y - y[0]) * uy
    side = -(x - x[0]) * uy + (y - y[0]) * ux          # left of the chord positive
    a2, a1, _ = np.polyfit(along, side, 2)
    slope = 2.0 * a2 * chord / 2 + a1                   # mid-chord: near the parabola's vertex
    return float(2.0 * a2 / (1.0 + slope * slope) ** 1.5)


def lane_beside(edges: Iterable[np.ndarray], offset_m: float
                ) -> list[tuple[float, float, np.ndarray, np.ndarray]]:
    """For each side line: (distance to it, side +1 left / -1 right, the smoothed line, the lane middle).

    The lane middle is the line moved ``offset_m`` toward the car (the car's
    lane is on its side of its own edge line), only the part ahead of the car.
    """
    found: list[tuple[float, float, np.ndarray, np.ndarray]] = []
    for g in edges:
        mean = g.mean(axis=0)
        c = g - mean
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        a, b = c @ vt[0], c @ vt[1]
        coef = np.polyfit(a, b, 2)
        aa = np.linspace(float(a.min()), float(a.max()), 30)
        bb = np.polyval(coef, aa)
        pts = mean + np.outer(aa, vt[0]) + np.outer(bb, vt[1])          # smoothed line
        tan = np.outer(np.ones_like(aa), vt[0]) + np.outer(np.polyval(np.polyder(coef), aa), vt[1])
        tan /= np.linalg.norm(tan, axis=1, keepdims=True)
        normal = np.stack([-tan[:, 1], tan[:, 0]], axis=1)
        i = int(np.argmin(np.hypot(pts[:, 0], pts[:, 1])))
        side = float(np.sign(np.dot(-pts[i], normal[i])))               # the car's side of it
        if side == 0.0:
            continue
        center = pts + side * offset_m * normal
        center = center[center[:, 0] > 0.0]
        if len(center) >= 6:
            found.append((float(np.hypot(*pts[i])), float(np.sign(pts[i][1])) or 1.0, pts, center))
    return found
