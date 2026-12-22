"""Hardware abstraction interfaces.

The control code talks only to these two interfaces (SIM-10 in the SRS):
"give me the newest frame" and "apply this steering and speed". Real car,
simulator and mock are interchangeable behind them.
"""

from __future__ import annotations

import abc
import threading
import time

import numpy as np
import numpy.typing as npt

from rc_autodrive.models import DriveCommand, Frame


class DriveOutput(abc.ABC):
    """Sends steering/speed to a car. Must be safe to call from several threads."""

    @abc.abstractmethod
    def send(self, command: DriveCommand) -> None:
        """Apply one command. Fire-and-forget: callers re-send at the heartbeat rate."""

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release sockets or handles."""


class Camera(abc.ABC):
    """A video source that always offers its newest frame (SRS FR-34)."""

    def __init__(self) -> None:
        self.buffer = LatestFrameBuffer()

    @abc.abstractmethod
    def start(self) -> None:
        """Open the source and start the reader thread. Raise on failure (FR-3)."""

    @abc.abstractmethod
    def stop(self) -> None:
        """Stop the reader thread and release the source."""


class LatestFrameBuffer:
    """Holds exactly one frame: a new frame replaces the old one, never queues.

    Why: processing frames in order would make the car react to where it was,
    not where it is (SRS 2.2 "Fresh frames only", FR-34/35).
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: Frame | None = None
        self._next_index = 0
        self.fps = 25.0   # set by the camera from its stream; the frame clock uses it

    def put(self, image: npt.NDArray[np.uint8],
            full: npt.NDArray[np.uint8] | None = None) -> Frame:
        with self._cond:
            frame = Frame(image=image, index=self._next_index, arrived_at=time.monotonic(),
                          full=full, fps=self.fps)
            self._next_index += 1
            self._frame = frame
            self._cond.notify_all()
            return frame

    def latest(self) -> Frame | None:
        with self._cond:
            return self._frame

    def wait_newer(self, last_index: int, timeout_s: float) -> Frame | None:
        """Block until a frame newer than ``last_index`` exists (FR-35), or time out."""
        with self._cond:
            ok = self._cond.wait_for(
                lambda: self._frame is not None and self._frame.index > last_index,
                timeout=timeout_s,
            )
            return self._frame if ok else None

    def flush(self) -> int:
        """Forget frames that arrived before now (FR-37). Returns the index to wait past."""
        with self._cond:
            return self._next_index - 1
