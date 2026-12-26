"""Light reading for the live window: how bright the board is and how dark its lines look.

The camera evens out the brightness by itself, so in dimmer light the paper stays bright
but moving pictures smear, and the black lines turn grey. That is what loses the lane
(2026-12-25: lines 0.35-0.5 in the turns that failed, 0.7-0.8 when all went well), so the
reading shows both.
"""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

DARK = 110.0              # paper below this (0-255): too dark
BRIGHT = 235.0            # ... above this: washed out
GLARE_SHARE = 0.04        # this share of the board at full white: a lamp's reflection
FAINT = 0.45              # lines less dark than this against the paper
SMOOTH = 0.4              # weight of the newest reading
EVERY = 3                 # pictures per reading: it changes slowly, the time belongs to the driving


class LightMeter:
    def __init__(self) -> None:
        self.paper = 0.0          # brightness of the paper, 0-255
        self.lines = 0.0          # how much darker than the paper the lines are, 0-1
        self.glare = 0.0          # share of the board at full white
        self._n = 0
        self._skip = 0

    def update(self, image: npt.NDArray[np.uint8]) -> None:
        self._skip = (self._skip + 1) % EVERY
        if self._n and self._skip:
            return
        h = image.shape[0]
        near = image[int(0.6 * h):int(0.9 * h)]
        g = near.max(axis=2) if near.ndim == 3 else near
        g = cv2.resize(g, (640, 110), interpolation=cv2.INTER_AREA)
        paper = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
        depth = 1.0 - g.astype(np.float32) / np.maximum(paper, 1)
        a = 1.0 if self._n == 0 else SMOOTH
        self._n += 1
        self.paper += a * (float(np.median(paper)) - self.paper)
        self.lines += a * (float(np.percentile(depth, 99.5)) - self.lines)
        self.glare += a * (float((g >= 250).mean()) - self.glare)

    @property
    def verdict(self) -> tuple[str, bool]:
        """(what to tell the operator, all well?)"""
        if self._n == 0:
            return "no picture yet", False
        if self.paper < DARK:
            return "TOO DARK: add light", False
        if self.glare > GLARE_SHARE or self.paper > BRIGHT:
            return "GLARE on the board", False
        if self.lines < FAINT:
            return "LINES FAINT: blur / dim", False
        return "good", True
