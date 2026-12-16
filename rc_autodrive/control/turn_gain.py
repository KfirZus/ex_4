"""How much harder the real car turns than the car model, measured while driving.

The car's speed at a given throttle byte depends on the battery: after a
charge the 6401 ran ~4x faster than on the run the model was calibrated on
(0.06-0.08 m/s instead of 0.017 at 35 %, turning 100-137 deg/s instead of
~35). With ~0.35 s of delay the pilot then sees each turn far too late,
swings from full lock to full lock, the image smears and the line is lost
(real runs 2026-12-12).

The turn rate needs no model: the room above the horizon slides sideways in
the image as the car turns (phase correlation, as in ``calibrate``). It is
compared with the turn rate the car model expects from the commands sent
``latency_s`` earlier. The ratio (least squares with forgetting, so a few
seconds of driving decide it) is the gain: 1 = the car behaves like the
model, 3 = it covers three times the distance the model expects.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import numpy.typing as npt

BAND = (0.03, 0.47)     # image rows above the horizon: the room, far away (pitch 0)
FORGET = 0.985          # per frame: about the last 2.5 s count
MIN_INFO = 0.1          # (rad/s)^2 of expected turning, summed (~6 frames of a 30 deg/s turn), before the gain moves off 1
MIN_RESPONSE = 0.08     # phase-correlation peak below this: a blank or smeared view, no measurement
MAX_RATE = math.radians(400.0)   # faster than this is a hand or a bump, not driving
GAIN_RANGE = (0.5, 6.0)


class TurnGain:
    def __init__(self, hfov_deg: float) -> None:
        self._hfov = math.radians(hfov_deg)
        self._prev: npt.NDArray[np.float32] | None = None
        self._prev_t = 0.0
        self._hann: npt.NDArray[np.float32] | None = None
        self._num = 0.0
        self._den = 0.0
        self.gain = 1.0
        self.measured = False     # True once enough turning was seen to trust the gain
        self.rate = 0.0           # last measured turn rate, rad/s, left positive
        self.fresh = False        # True when the last update() measured a rate (web charts)

    def reset(self) -> None:
        self._prev = None

    def update(self, image: npt.NDArray[np.uint8], t: float, expected_rate: float | None) -> float:
        """Feed one frame (BGR or gray) taken at ``t`` and the model's turn rate
        (rad/s, left positive) for the motion that frame shows. Returns the gain.

        ``expected_rate`` None: the frame only becomes the reference for the
        next one (line lost: the car may be spinning off the mat or lifted)."""
        self.fresh = False
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        h, w = gray.shape[:2]
        band = gray[int(h * BAND[0]):int(h * BAND[1])].astype(np.float32)
        prev, prev_t = self._prev, self._prev_t
        self._prev, self._prev_t = band, t
        dt = t - prev_t
        if prev is None or prev.shape != band.shape or not 0.005 < dt < 0.3:
            return self.gain
        if self._hann is None or self._hann.shape != band.shape:
            self._hann = cv2.createHanningWindow((band.shape[1], band.shape[0]), cv2.CV_32F)
        (dx, _), response = cv2.phaseCorrelate(prev, band, self._hann)
        f_px = (w / 2) / math.tan(self._hfov / 2)
        rate = math.atan(dx / f_px) / dt           # scene moves right = car turns left
        if expected_rate is None or response < MIN_RESPONSE or abs(rate) > MAX_RATE:
            return self.gain
        self.rate = rate
        self.fresh = True
        self._num = FORGET * self._num + rate * expected_rate
        self._den = FORGET * self._den + expected_rate * expected_rate
        if self._den * dt > MIN_INFO * 0.04:        # enough turning seen (scaled to ~25 fps)
            g = self._num / self._den
            self.gain = float(np.clip(g, *GAIN_RANGE))
            self.measured = True
        return self.gain
