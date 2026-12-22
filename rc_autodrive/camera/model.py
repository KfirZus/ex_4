"""The car's camera as geometry: a pixel to a point on the board, and back.

Milestone 1 of the center-line redesign. The same model is used by the
perception (bird's-eye view, distances) and by the new simulator (rendering),
so the two can never disagree about where a line appears.

Frames used here:

* **car frame**: x forward, y left, z up, in meters; origin on the board under
  the car's reference point. The lens sits at ``(forward_m, 0, height_m)``.
* **camera frame**: X right, Y down, Z along the lens axis (OpenCV's).
  ``pitch_deg`` > 0 tilts the lens down; the real car's lens looks straight
  ahead (pitch 0, horizon at mid-frame).
* **pixels**: u to the right, v down, (0, 0) at the top-left pixel's center.

Two lens models:

* ``pinhole``: r = f * tan(theta).
* ``fisheye``: OpenCV's equidistant model,
  r = f * theta_d, theta_d = theta * (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8),
  so ``cv2.fisheye`` can fit the same four numbers on real frames (Milestone 3).

For both, f comes from ``hfov_deg``: the left and right image edges are
``hfov/2`` from the axis (before distortion).
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from rc_autodrive.config import CameraConfig

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

_MAX_THETA = math.radians(89.0)   # rays this far off the axis or more are not seen


class CameraModel:
    """Projects car-frame points to pixels and pixels to the board (z = 0)."""

    def __init__(self, cfg: CameraConfig) -> None:
        self.cfg = cfg
        self.width = int(cfg.width_px)
        self.height = int(cfg.height_px)
        self.cx = (self.width - 1) / 2.0
        self.cy = (self.height - 1) / 2.0
        half = math.radians(cfg.hfov_deg) / 2.0
        if cfg.model == "fisheye":
            self.f = (self.width / 2.0) / half
        else:
            self.f = (self.width / 2.0) / math.tan(half)
        self.k = np.asarray(cfg.distortion, dtype=np.float64)
        p = math.radians(cfg.pitch_deg)
        self._cp, self._sp = math.cos(p), math.sin(p)
        self.lens = np.array([cfg.forward_m, 0.0, cfg.height_m])

    # -- car frame <-> camera frame ---------------------------------------------
    def car_to_camera(self, pts: FloatArray) -> FloatArray:
        """(N, 3) car-frame points -> (N, 3) camera-frame points."""
        d = np.asarray(pts, dtype=np.float64) - self.lens
        x0, y0, z0 = -d[:, 1], -d[:, 2], d[:, 0]          # level camera
        return np.stack([x0, self._cp * y0 - self._sp * z0, self._sp * y0 + self._cp * z0], axis=1)

    def camera_to_car_dir(self, rays: FloatArray) -> FloatArray:
        """(N, 3) camera-frame directions -> car-frame directions (no translation)."""
        x, y, z = rays[:, 0], rays[:, 1], rays[:, 2]
        y0 = self._cp * y + self._sp * z
        z0 = -self._sp * y + self._cp * z
        return np.stack([z0, -x, -y0], axis=1)

    # -- lens -------------------------------------------------------------------
    def _distort(self, theta: FloatArray) -> FloatArray:
        t2 = theta * theta
        k1, k2, k3, k4 = self.k
        return theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

    def _undistort(self, theta_d: FloatArray) -> FloatArray:
        """Solve theta from theta_d (Newton; the polynomial rises over the field of view)."""
        theta = theta_d.copy()
        if not np.any(self.k):
            return theta
        k1, k2, k3, k4 = self.k
        for _ in range(20):
            t2 = theta * theta
            f = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - theta_d
            df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
            theta = theta - f / np.where(np.abs(df) < 1e-9, 1e-9, df)
        return theta

    def project_camera(self, pc: FloatArray) -> tuple[FloatArray, BoolArray]:
        """(N, 3) camera-frame points -> (N, 2) pixels and a mask of the ones in view."""
        x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]
        r = np.hypot(x, y)
        theta = np.arctan2(r, z)
        ok = theta < _MAX_THETA
        if self.cfg.model == "fisheye":
            rd = self.f * self._distort(theta)
        else:
            rd = self.f * np.tan(np.minimum(theta, _MAX_THETA))
        scale = np.where(r > 1e-12, rd / np.maximum(r, 1e-12), 0.0)
        uv = np.stack([self.cx + scale * x, self.cy + scale * y], axis=1)
        ok &= self.in_image(uv)
        return uv, ok

    def pixel_rays(self, uv: FloatArray) -> FloatArray:
        """(N, 2) pixels -> (N, 3) unit rays in the camera frame."""
        uv = np.asarray(uv, dtype=np.float64)
        xd = (uv[:, 0] - self.cx) / self.f
        yd = (uv[:, 1] - self.cy) / self.f
        rd = np.hypot(xd, yd)
        if self.cfg.model == "fisheye":
            theta = self._undistort(rd)
        else:
            theta = np.arctan(rd)
        s = np.where(rd > 1e-12, np.sin(theta) / np.maximum(rd, 1e-12), 1.0)
        return np.stack([xd * s, yd * s, np.cos(theta)], axis=1)

    def in_image(self, uv: FloatArray) -> BoolArray:
        u, v = uv[:, 0], uv[:, 1]
        return (u >= -0.5) & (u <= self.width - 0.5) & (v >= -0.5) & (v <= self.height - 0.5)

    # -- the board ----------------------------------------------------------------
    def ground_to_pixel(self, pts: FloatArray) -> tuple[FloatArray, BoolArray]:
        """(N, 2) board points in the car frame (x forward, y left) -> pixels, in-view mask."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        p3 = np.column_stack([pts, np.zeros(len(pts))])
        return self.project_camera(self.car_to_camera(p3))

    def pixel_to_ground(self, uv: FloatArray) -> tuple[FloatArray, BoolArray]:
        """(N, 2) pixels -> (N, 2) board points in the car frame, and a mask of the rays
        that hit the board in front of the lens (pixels above the horizon do not)."""
        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        d = self.camera_to_car_dir(self.pixel_rays(uv))
        down = d[:, 2] < -1e-9
        t = np.where(down, -self.lens[2] / np.where(down, d[:, 2], -1.0), np.nan)
        pts = self.lens[None, :2] + t[:, None] * d[:, :2]
        return pts, down & np.isfinite(t) & (t > 0)

    def horizon_v(self) -> float:
        """Image row of the horizon straight ahead (the center column). Board points
        only appear below it; with a fisheye the horizon bends away from the center."""
        far = np.array([[1e6, 0.0, self.lens[2]]])
        uv, _ = self.project_camera(self.car_to_camera(far))
        return float(uv[0, 1])
