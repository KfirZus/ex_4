"""A car pose on the board and the board <-> car frame transforms.

Board frame: x right, y up (meters), origin at the board's bottom-left corner,
seen from above. Car frame: x forward, y left. ``yaw`` is the car's heading,
counter-clockwise from the board's +x axis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float   # radians

    def to_car(self, pts: FloatArray) -> FloatArray:
        """(N, 2) board points -> the same points in this car's frame."""
        d = np.asarray(pts, dtype=np.float64).reshape(-1, 2) - (self.x, self.y)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)

    def to_board(self, pts: FloatArray) -> FloatArray:
        """(N, 2) car-frame points -> board points."""
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.stack([self.x + c * p[:, 0] - s * p[:, 1],
                         self.y + s * p[:, 0] + c * p[:, 1]], axis=1)

    def moved(self, forward_m: float, left_m: float = 0.0, turn_rad: float = 0.0) -> "Pose":
        """This pose moved by a car-frame step, then turned."""
        (x, y), = self.to_board(np.array([[forward_m, left_m]]))
        return Pose(float(x), float(y), self.yaw + turn_rad)
