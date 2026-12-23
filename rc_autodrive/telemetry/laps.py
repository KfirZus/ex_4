"""Run timer and lap counter for the live run, from the camera alone.

There is no finish line to see, so the counter remembers the **view at the start** (the
room above the board, in a small grey picture) and counts a lap when the car has been
away and that view comes back. On the 2026-12-22 real runs the view matched 0.65-0.95 on
the straight the car started from and at most ~0.55 anywhere else on the lap.

* The lap line is where the start straight comes into view again, so the first lap (from
  the start, wherever on the straight that was) is not exactly as long as the later ones.
* Lap times are good to about a second, not to a tenth.
* A lap is counted by where the car looks from: also when it drove part of it off the lines.
* If the start view shows nothing to recognise (the simulator's empty room), laps are not
  counted and the window says so.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import numpy.typing as npt

SMALL = (160, 90)          # the small grey picture
TOP_ROWS = 60              # ... of which the room above the board
SHIFT = (14, 6)            # the start view may come back shifted this much (heading, pitch)
START_FRAMES = 5           # the start view is the mean of this many frames
MATCH = 0.62               # the start view is back
AWAY = 0.45                # the start view is gone
HITS = 3                   # frames in a row for either
MIN_DRIVE_M = 1.2          # least driving in a lap, by the car model (the real car may do half of it) ...
MIN_TURN_DEG = 200.0       # ... and least net turning, by the car model
MIN_STD = 6.0              # a start view flatter than this (grey levels) cannot be recognised


@dataclass
class LapCounter:
    """Feed every frame in AUTO; read ``laps``, ``lap_times``, ``run_s`` and ``lap_s``."""

    laps: int = 0
    lap_times: list[float] = field(default_factory=list)
    can_count: bool = True
    match: float = 0.0

    def __post_init__(self) -> None:
        self._t0: float | None = None
        self._t = 0.0
        self._t_lap = 0.0
        self._views: list[npt.NDArray[np.float32]] = []
        self._start: npt.NDArray[np.float32] | None = None
        self._away = False
        self._hits = 0
        self._hit_t = 0.0
        self._odo = 0.0
        self._yaw = 0.0

    @property
    def run_s(self) -> float:
        return 0.0 if self._t0 is None else self._t - self._t0

    @property
    def lap_s(self) -> float:
        return 0.0 if self._t0 is None else self._t - self._t_lap

    @staticmethod
    def _small(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
        s = cv2.resize(image, SMALL, interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY) if s.ndim == 3 else s
        return g[:TOP_ROWS].astype(np.float32)

    def update(self, image: npt.NDArray[np.uint8], t: float, odometer_m: float, yaw_deg: float) -> bool:
        """One frame at time ``t`` (s). ``odometer_m`` and ``yaw_deg`` (not wrapped): the car
        model's. True when this frame completed a lap."""
        if self._t0 is None:
            self._t0 = self._t_lap = t
            self._odo, self._yaw = odometer_m, yaw_deg
        self._t = t
        if not self.can_count:
            return False
        g = self._small(image)
        if self._start is None:
            self._views.append(g)
            if len(self._views) >= START_FRAMES:
                dx, dy = SHIFT
                self._start = np.mean(self._views, axis=0).astype(np.float32)[dy:-dy, dx:-dx]
                self._views.clear()
                self.can_count = float(self._start.std()) >= MIN_STD
            return False
        self.match = float(cv2.matchTemplate(g, self._start, cv2.TM_CCOEFF_NORMED).max())
        hit = self.match >= MATCH if self._away else self.match <= AWAY
        if not hit:
            self._hits = 0
            return False
        if self._hits == 0:
            self._hit_t = t
        self._hits += 1
        if self._hits < HITS:
            return False
        if not self._away:
            self._away, self._hits = True, 0
            return False
        if odometer_m - self._odo < MIN_DRIVE_M or abs(yaw_deg - self._yaw) < MIN_TURN_DEG:
            return False
        self.laps += 1
        self.lap_times.append(self._hit_t - self._t_lap)
        self._t_lap, self._odo, self._yaw = self._hit_t, odometer_m, yaw_deg
        self._away, self._hits = False, 0
        return True


def clock_text(s: float) -> str:
    """75.32 -> '1:15.3'"""
    tenths = int(round(max(s, 0.0) * 10))
    return f"{tenths // 600}:{tenths % 600 // 10:02d}.{tenths % 10}"
