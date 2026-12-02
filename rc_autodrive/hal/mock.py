"""Mock backend: test the whole control loop on any PC, no car or WiFi.

The camera draws a synthetic top-of-track picture (grey floor, dashed white
center line) at a fixed frame rate; the drive output just records commands.
It can also simulate a camera dropout so the watchdog can be tested.
"""

from __future__ import annotations

import collections
import threading
import time

import numpy as np
import numpy.typing as npt

from rc_autodrive.hal.base import Camera, DriveOutput
from rc_autodrive.models import DriveCommand


class MockDriveOutput(DriveOutput):
    """Keeps the last commands in memory so tests can inspect what the car got."""

    def __init__(self, history: int = 2000) -> None:
        self._lock = threading.Lock()
        self.sent: collections.deque[tuple[float, DriveCommand]] = collections.deque(maxlen=history)

    def send(self, command: DriveCommand) -> None:
        with self._lock:
            self.sent.append((time.monotonic(), command))

    @property
    def last(self) -> DriveCommand | None:
        with self._lock:
            return self.sent[-1][1] if self.sent else None

    def count(self) -> int:
        with self._lock:
            return len(self.sent)


class MockCamera(Camera):
    def __init__(self, size: tuple[int, int] = (320, 240), fps: float = 20.0) -> None:
        super().__init__()
        self._size = size
        self._period = 1.0 / fps
        self._running = threading.Event()
        self._paused = threading.Event()  # set -> simulate a dropped stream
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._running.set()
        self._thread = threading.Thread(target=self._run, name="mock-camera", daemon=True)
        self._thread.start()

    def pause(self, paused: bool = True) -> None:
        """Stop producing frames, like a WiFi dropout (for watchdog tests)."""
        if paused:
            self._paused.set()
        else:
            self._paused.clear()

    def _draw(self, tick: int) -> npt.NDArray[np.uint8]:
        w, h = self._size
        img = np.full((h, w, 3), 70, dtype=np.uint8)
        cx, dash, gap = w // 2, 24, 16
        offset = (tick * 4) % (dash + gap)  # dashes scroll down as the car "moves"
        for y in range(-dash - gap + offset, h, dash + gap):
            img[max(0, y):max(0, y + dash), cx - 3:cx + 3] = 230
        return img

    def _run(self) -> None:
        tick = 0
        next_t = time.monotonic()
        while self._running.is_set():
            if not self._paused.is_set():
                self.buffer.put(self._draw(tick))
                tick += 1
            next_t += self._period
            time.sleep(max(0.0, next_t - time.monotonic()))

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
