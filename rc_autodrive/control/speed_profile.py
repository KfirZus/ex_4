"""Speed planning along a path: as fast as the bends allow, slowing down before them.

The F1TENTH and Apollo way, in a few lines: the speed a bend allows is
sqrt(a_lat / |curvature|); a forward pass caps how fast the car can gain
speed and a backward pass makes it start braking early enough for every
bend ahead. The car on this project has no brake (it only coasts), so
``a_dec`` is how fast it slows with the throttle off.

What the camera does not see is not known to be straight: the planner is
told the speed it must be able to reach at the end of the seen line
(``v_end``), the turn speed with no map, the map's speed with one. That is
what keeps the car from speeding toward a corner just past its view.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def curvature_speed(kappa: FloatArray, a_lat: float, v_max: float) -> FloatArray:
    k = np.maximum(np.abs(kappa), 1e-6)
    return np.minimum(v_max, np.sqrt(a_lat / k))


def speed_profile(kappa: FloatArray, ds: float, v_max: float, a_lat: float, a_acc: float,
                  a_dec: float, v_start: float | None = None, v_end: float | None = None,
                  closed: bool = False) -> FloatArray:
    """Fastest speed at each sample (m/s) within the bend, acceleration and braking limits."""
    v = curvature_speed(np.asarray(kappa, np.float64), a_lat, v_max)
    n = len(v)
    if n == 0:
        return v
    if closed:                       # a lap: run the passes over three laps, keep the middle one
        v3 = speed_profile(np.tile(kappa, 3), ds, v_max, a_lat, a_acc, a_dec)
        return v3[n:2 * n]
    if v_end is not None:
        v[-1] = min(v[-1], v_end)
    if v_start is not None:
        v[0] = min(v[0], v_start)
    for i in range(n - 1):                               # can only speed up so fast
        v[i + 1] = min(v[i + 1], np.sqrt(v[i] ** 2 + 2.0 * a_acc * ds))
    for i in range(n - 2, -1, -1):                       # must slow down in time
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2.0 * a_dec * ds))
    return v
