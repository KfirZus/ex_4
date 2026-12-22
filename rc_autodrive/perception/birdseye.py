"""Bird's-eye (top-down) view of the floor in front of the car (milestone 6).

The camera sits 3 cm above the board, so the picture is squeezed hard in depth. The
lane is found in a top-down grid instead: every line keeps its real width (2-5 mm)
and every bend its real shape, wherever it is in the picture.

Grid: ``res`` meters per pixel, rows from far (top) to near (bottom), columns from
left to right. Car frame: x forward, y left, origin under the lens.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.camera.model import CameraModel
from rc_autodrive.config import CameraConfig

FloatArray = npt.NDArray[np.float64]


class BirdsEyeView:
    def __init__(self, camera: CameraConfig, image_size: tuple[int, int],
                 x_range: tuple[float, float] = (0.04, 0.42), y_half_m: float = 0.25,
                 res: float = 0.002) -> None:
        w, h = image_size
        self.image_size = (w, h)
        self.model = CameraModel(replace(camera, width_px=w, height_px=h))
        self.x_near, self.x_far = x_range
        self.y_half = y_half_m
        self.res = res
        rows = int(round((self.x_far - self.x_near) / res)) + 1
        cols = int(round(2 * y_half_m / res)) + 1
        self.shape = (rows, cols)
        r, c = np.mgrid[0:rows, 0:cols].astype(np.float64)
        pts = np.stack([(self.x_far - r * res).ravel(), (self.y_half - c * res).ravel()], axis=1)
        uv, ok = self.model.ground_to_pixel(pts)
        ok &= self.model.in_image(uv)
        self._mx = np.where(ok, uv[:, 0], -1).reshape(rows, cols).astype(np.float32)
        self._my = np.where(ok, uv[:, 1], -1).reshape(rows, cols).astype(np.float32)
        valid = ok.reshape(rows, cols).astype(np.uint8)
        self.valid = cv2.erode(valid, np.ones((3, 3), np.uint8)).astype(bool)
        # image pixels per grid pixel, across: how sharp the picture is at each row
        self.px_per_cell = np.zeros(rows)
        for i in range(rows):
            row = self._mx[i][self.valid[i]]
            self.px_per_cell[i] = float(np.median(np.abs(np.diff(row)))) if len(row) > 2 else 0.0

    # -- grid <-> car frame -------------------------------------------------------------
    def to_car(self, rc: FloatArray) -> FloatArray:
        """(N, 2) grid (row, col) -> (N, 2) car (x, y) meters."""
        rc = np.asarray(rc, dtype=np.float64).reshape(-1, 2)
        return np.stack([self.x_far - rc[:, 0] * self.res, self.y_half - rc[:, 1] * self.res], axis=1)

    def to_grid(self, xy: FloatArray) -> FloatArray:
        """(N, 2) car (x, y) -> (N, 2) float grid (row, col)."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        return np.stack([(self.x_far - xy[:, 0]) / self.res, (self.y_half - xy[:, 1]) / self.res], axis=1)

    def warp(self, image: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
        """Gray top-down picture (0-255 float); cells the camera does not see are 0."""
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        out = cv2.remap(gray.astype(np.float32), self._mx, self._my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[~self.valid] = 0
        return out

    def warp_labels(self, labels: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        """A per-pixel label image (sim truth) in the same grid (nearest pixel)."""
        return cv2.remap(labels, self._mx, self._my, cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=255)


@lru_cache(maxsize=8)
def _cached(camera: CameraConfig, size: tuple[int, int]) -> BirdsEyeView:
    return BirdsEyeView(camera, size)


def view_for(camera: CameraConfig, image: npt.NDArray[np.uint8]) -> BirdsEyeView:
    """The grid for this camera and image size (built once, then reused)."""
    return _cached(camera, (image.shape[1], image.shape[0]))
