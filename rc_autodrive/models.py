"""Plain data models shared by every layer.

Steering and speed are kept in readable units (SRS NFR-16): steering 0..100
(0 = full left, 50 = straight, 100 = full right) and speed 0..100 % of the
throttle range. Only the HAL packet builder turns them into car bytes (FR-42).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import numpy.typing as npt

STEERING_STRAIGHT = 50.0


class Mode(str, Enum):
    """Race state shown on screen (SRS FR-32)."""

    WAITING = "waiting"   # launched, car still until G (FR-25)
    AUTO = "auto"
    MANUAL = "manual"
    STOPPED = "stopped"   # e-stop, timer end or watchdog trip


@dataclass(frozen=True)
class DriveCommand:
    """One steering + speed request, clipped to the legal range (FR-15)."""

    steering: float = STEERING_STRAIGHT
    speed: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "steering", min(100.0, max(0.0, float(self.steering))))
        object.__setattr__(self, "speed", min(100.0, max(0.0, float(self.speed))))

    @classmethod
    def neutral(cls) -> "DriveCommand":
        """Stop and center: the only command that is always safe."""
        return cls(STEERING_STRAIGHT, 0.0)

    @property
    def is_neutral(self) -> bool:
        return self.speed == 0.0 and self.steering == STEERING_STRAIGHT


@dataclass(frozen=True)
class FarStrip:
    """Full-resolution pixels of the far floor (pilot.far_preview).

    ``image`` holds rows ``row0`` .. ``row0 + image.shape[0]`` of a frame of
    ``full_size`` (width, height); the real camera passes its whole 1280x720
    frame (row0 0), the simulator renders only the band.
    """

    image: npt.NDArray[np.uint8]
    row0: int
    full_size: tuple[int, int]


@dataclass(frozen=True)
class Frame:
    """A camera image plus when it arrived, so stale frames can be skipped (FR-36)."""

    image: npt.NDArray[np.uint8]
    index: int
    arrived_at: float  # time.monotonic() seconds
    far: FarStrip | None = None   # the far floor at full resolution, when the source has it

    def age_s(self, now: float) -> float:
        return now - self.arrived_at
