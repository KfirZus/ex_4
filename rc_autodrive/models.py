"""Plain data models shared by every layer.

Steering and speed are kept in readable units (SRS NFR-16): steering 0..100
(0 = full left, 50 = straight, 100 = full right) and speed 0..100 % of the
throttle range. Only the HAL packet builder turns them into car bytes (FR-42).
"""

from __future__ import annotations

import math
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
        steering, speed = float(self.steering), float(self.speed)
        # A NaN/inf from a bad geometry frame must never reach the car: max(0, nan) is 0,
        # which would be full left. Not a number = the safe command (straight, stopped).
        if not math.isfinite(steering) or not math.isfinite(speed):
            steering, speed = STEERING_STRAIGHT, 0.0
        object.__setattr__(self, "steering", min(100.0, max(0.0, steering)))
        object.__setattr__(self, "speed", min(100.0, max(0.0, speed)))

    @classmethod
    def neutral(cls) -> "DriveCommand":
        """Stop and center: the only command that is always safe."""
        return cls(STEERING_STRAIGHT, 0.0)

    @property
    def is_neutral(self) -> bool:
        return self.speed == 0.0 and self.steering == STEERING_STRAIGHT


@dataclass(frozen=True)
class Frame:
    """A camera image plus when it arrived, so stale frames can be skipped (FR-36).

    Two clocks: ``arrived_at`` says how old a frame is (staleness), and
    ``stream_time_s`` (index / fps) says when the camera took it. Motion and turn
    rates must use the stream clock: RTSP frames arrive in bursts (15 ms / 100 ms
    gaps on the real car), and timing by arrival made measured turn rates swing
    from -15 to -300 deg/s (2026-12-16 lesson).
    """

    image: npt.NDArray[np.uint8]
    index: int
    arrived_at: float  # time.monotonic() seconds
    full: npt.NDArray[np.uint8] | None = None   # the frame at the stream's own size, if resized
    fps: float = 25.0                            # the camera's frame rate (stream clock)

    @property
    def stream_time_s(self) -> float:
        """When the camera took this frame, counted from the first frame (index / fps)."""
        return self.index / self.fps

    @property
    def full_image(self) -> npt.NDArray[np.uint8]:
        """The largest version of the picture there is: perception works on this."""
        return self.full if self.full is not None else self.image

    def age_s(self, now: float) -> float:
        return now - self.arrived_at
