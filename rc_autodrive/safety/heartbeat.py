"""Heartbeat command sender.

Why a heartbeat: UDP packets can be lost and the car expects a steady stream
of commands, so the current command is re-sent at a fixed rate (>= 20 Hz,
SRS NFR-3) even when no new frame has arrived. The control loop only *sets*
the command; this thread owns the sending.

Why a latch: once the watchdog or the operator stops the car, nothing the
control loop does may move it again until the operator re-arms with G.

Why a throttle ramp: the car runs on a 3.7 V 100 mAh cell. A jump from stop
to cruise throttle draws a current spike that can sag the battery and reset
the WiFi/camera board, so throttle may only rise at
``safety.throttle_ramp_pct_per_s``. Lowering the throttle or stopping is
always immediate: the ramp never delays a stop.
"""

from __future__ import annotations

import logging
import threading
import time

from rc_autodrive.config import SafetyConfig
from rc_autodrive.hal.base import DriveOutput
from rc_autodrive.models import DriveCommand

log = logging.getLogger(__name__)


class CommandSender:
    def __init__(self, drive: DriveOutput, heartbeat_hz: float, safety: SafetyConfig) -> None:
        self._drive = drive
        self._period = 1.0 / heartbeat_hz
        self._safety = safety
        self._lock = threading.Lock()
        self._command = DriveCommand.neutral()
        self._latched = True  # start latched: the car stays still until G (FR-25)
        self._ramp_rate = safety.throttle_ramp_pct_per_s
        self._out_speed = 0.0                 # throttle actually sent, after the ramp
        self._ramp_t = time.monotonic()
        self._last_beat = time.monotonic()
        self._running = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def period_s(self) -> float:
        return self._period

    @property
    def latched(self) -> bool:
        with self._lock:
            return self._latched

    @property
    def last_beat(self) -> float:
        with self._lock:
            return self._last_beat

    def current(self) -> DriveCommand:
        """The command actually going to the car right now (latch and ramp applied)."""
        with self._lock:
            now = time.monotonic()
            dt, self._ramp_t = now - self._ramp_t, now
            if self._latched:
                self._out_speed = 0.0
                return DriveCommand.neutral()
            target = self._command.speed
            if target <= self._out_speed:
                self._out_speed = target          # slowing down / stopping: no delay
            else:
                self._out_speed = min(target, self._out_speed + self._ramp_rate * dt)
            return DriveCommand(self._command.steering, self._out_speed)

    def set_command(self, command: DriveCommand) -> None:
        """Called by the control loop. Ignored (kept neutral) while latched."""
        with self._lock:
            self._command = command

    def latch_neutral(self) -> None:
        """Force stop-and-center until ``release``. Safe to call from any thread."""
        with self._lock:
            self._latched = True
            self._command = DriveCommand.neutral()
            self._out_speed = 0.0

    def release(self) -> None:
        """Operator re-arm (G key). The next command still comes from the loop."""
        with self._lock:
            self._command = DriveCommand.neutral()
            self._latched = False
            self._out_speed = 0.0
            self._ramp_t = time.monotonic()

    def stop_burst(self) -> None:
        """Send stop-and-center several times in a row (SRS FR-30, NFR-6).

        Sent directly, not through the heartbeat thread, so it still works if
        that thread is the part that hung. Repeated because UDP may drop one.
        """
        neutral = DriveCommand.neutral()
        for _ in range(self._safety.stop_burst_count):
            self._drive.send(neutral)
            time.sleep(self._safety.stop_burst_interval_s)

    def start(self) -> None:
        self._running.set()
        self._thread = threading.Thread(target=self._run, name="heartbeat", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        next_t = time.monotonic()
        while self._running.is_set():
            self._drive.send(self.current())
            with self._lock:
                self._last_beat = time.monotonic()
            next_t += self._period
            delay = next_t - time.monotonic()
            if delay < 0:  # fell behind (laptop busy): resync instead of bursting
                next_t = time.monotonic()
                delay = 0.0
            time.sleep(delay)

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
