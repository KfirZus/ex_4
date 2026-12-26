"""How far the car really turned, measured from the video.

The car model assumes one turning speed for full lock; the real car's changes with the
battery and the floor (about 30 deg/s on 2026-12-22, 50-55 deg/s on 2026-12-25). The room
above the board only shifts sideways in the picture when the car turns, so following points
in it from one picture to the next gives the turn without knowing any distance.
"""

from __future__ import annotations

import collections
import math

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.camera.model import CameraModel
from rc_autodrive.config import CameraConfig

SCALE = 0.5              # points are followed in a picture this much smaller
SKY_PX = 12              # stay this far above the horizon (small picture)
MIN_POINTS = 8           # fewer points than this: this step is not measured
RATE_S = 0.40            # the turning speed is taken over this long (pictures arrive unevenly)
MISSED_SHARE = 0.34      # more of the turn than this not measured: do not trust it
MAX_GAP_S = 0.30         # pictures further apart than this are not compared


class YawMeter:
    """``start`` at the beginning of a turn, then ``update`` with every picture."""

    def __init__(self, camera: CameraConfig) -> None:
        self._camera = camera
        self._model: CameraModel | None = None
        self._size = (0, 0)
        self._prev: npt.NDArray[np.uint8] | None = None
        self._prev_t = 0.0
        self.start()

    def start(self) -> None:
        self.turned = 0.0                    # rad since ``start``, + = left
        self.missed = 0                      # steps that could not be measured
        self._steps: collections.deque[tuple[float, float]] = collections.deque(maxlen=60)
        self._prev = None

    @property
    def ok(self) -> bool:
        """Measured well enough to trust: most of the turn so far."""
        return len(self._steps) >= 3 and self.missed <= 1 + MISSED_SHARE * len(self._steps)

    @property
    def rate(self) -> float:
        """Turning speed now (rad/s, + = left)."""
        if len(self._steps) < 2:
            return 0.0
        t_end = self._steps[-1][0]
        near = [x for x in self._steps if t_end - x[0] <= RATE_S]
        dt = near[-1][0] - near[0][0]
        return sum(x[1] for x in near[1:]) / dt if dt > 1e-3 else 0.0

    def update(self, image: npt.NDArray[np.uint8], t: float) -> None:
        """The picture that arrived at time ``t`` (s)."""
        h, w = image.shape[:2]
        if self._model is None or self._size != (w, h):
            from dataclasses import replace
            self._model = CameraModel(replace(self._camera, width_px=w, height_px=h))
            self._size = (w, h)
            self._prev = None
        bottom = int(self._model.horizon_v() * SCALE)
        if bottom <= SKY_PX + 30:
            return
        top = image[:min(h, int(bottom / SCALE) + 40)]        # nothing below is looked at
        small = cv2.resize(top, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        prev, prev_t = self._prev, self._prev_t
        self._prev, self._prev_t = g, t
        if prev is None or prev.shape != g.shape:
            return
        step = self._step(prev, g, bottom) if 0.0 < t - prev_t <= MAX_GAP_S else None
        if step is None:
            self.missed += 1                 # too blurred: it goes on turning as it did
            step = self.rate * min(t - prev_t, MAX_GAP_S) if t > prev_t else 0.0
        self.turned += step
        self._steps.append((t, step))

    def _step(self, a: npt.NDArray[np.uint8], b: npt.NDArray[np.uint8], bottom: int) -> float | None:
        mask = np.zeros_like(a)
        mask[5:bottom - SKY_PX] = 255
        p0 = cv2.goodFeaturesToTrack(a, 80, 0.01, 10, mask=mask)
        if p0 is None or len(p0) < MIN_POINTS:
            return None
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03)
        p1, s1, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=3, criteria=crit)
        back, s2, _ = cv2.calcOpticalFlowPyrLK(b, a, p1, None, winSize=(21, 21), maxLevel=3, criteria=crit)
        ok = (s1.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm((back - p0).reshape(-1, 2), axis=1) < 0.7)
        if int(ok.sum()) < MIN_POINTS:
            return None
        assert self._model is not None
        az = [np.arctan2(r[:, 1], r[:, 0]) for r in (
            self._model.camera_to_car_dir(self._model.pixel_rays(p.reshape(-1, 2)[ok] / SCALE)) for p in (p0, p1))]
        d = float(np.median(az[0] - az[1]))
        return d if abs(d) < math.radians(40.0) else None
