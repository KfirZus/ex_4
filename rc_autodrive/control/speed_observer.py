"""How fast the car really goes, measured from the camera.

The throttle-to-speed model is only right for one battery state: charged, the
real car went 3-4 times faster per throttle % than on a tired battery. A
pilot that thinks the car is slower than it is predicts the delay wrong and
plans bends too fast. This observer measures it.

On a straight stretch the floor slides toward the camera by exactly the
distance driven. The floor just ahead is warped to a top view (fixed per
camera, so a lookup table), and consecutive top views are registered with
phase correlation; the shift is the distance driven in that frame interval.
Its ratio to what the model says the commands should have driven is the
speed gain, smoothed over many frames. Bends are skipped: there the floor
also rotates, which a pure shift cannot describe.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.config import CameraConfig


class SpeedObserver:
    def __init__(self, cam: CameraConfig, size: tuple[int, int], near_m: float = 0.15,
                 far_m: float = 0.6, half_width_m: float = 0.2, m_per_px: float = 0.004) -> None:
        w, h = size
        self.m_per_px = m_per_px
        rows = int(round((far_m - near_m) / m_per_px))
        cols = int(round(2 * half_width_m / m_per_px))
        fwd = far_m - (np.arange(rows) + 0.5) * m_per_px          # top row = farthest
        left = half_width_m - (np.arange(cols) + 0.5) * m_per_px  # left column = leftmost
        fw, lf = np.meshgrid(fwd, left, indexing="ij")
        # floor point -> image pixel (pinhole, the same model as perception.lane)
        pitch = math.radians(cam.pitch_deg)
        cp, sp = math.cos(pitch), math.sin(pitch)
        f = (w / 2) / math.tan(math.radians(cam.hfov_deg) / 2)
        zc = fw * cp + cam.height_m * sp                         # depth along the optical axis
        yc = (cam.height_m * cp - fw * sp) / zc                  # down
        xc = -lf / zc                                            # right
        self._map_x = (w / 2 + f * xc).astype(np.float32)
        self._map_y = (h / 2 + f * yc).astype(np.float32)
        self._win = cv2.createHanningWindow((cols, rows), cv2.CV_32F)
        self._prev: npt.NDArray[np.float32] | None = None
        self.gain = 1.0
        self.samples = 0

    def top_view(self, image: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        top = cv2.remap(gray, self._map_x, self._map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        return top - float(top.mean())

    def update(self, image: npt.NDArray[np.uint8], model_ds: float | None) -> float:
        """Feed a frame and the distance the model says was driven since the last one
        (None: turning, or unknown). Returns the speed gain (real / model)."""
        top = self.top_view(image)
        prev, self._prev = self._prev, top
        if prev is None or model_ds is None or model_ds < 2 * self.m_per_px:
            return self.gain
        (dx, dy), response = cv2.phaseCorrelate(prev, top, self._win)
        if response < 0.15 or abs(dx) > 3:                      # no texture, or turning
            return self.gain
        measured = dy * self.m_per_px                            # floor moves down = toward the car
        ratio = measured / model_ds
        if 0.2 < ratio < 6.0:
            self.samples += 1
            a = 0.2 if self.samples < 10 else 0.05
            self.gain += a * (ratio - self.gain)
        return self.gain
