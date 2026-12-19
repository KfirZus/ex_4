"""Safety watchdog: stops the car when anything stops behaving.

It runs in its own thread and trips when, while the car is allowed to move:

* the control loop has not checked in for ``loop_stall_timeout_s`` (a hang or
  a very slow frame would otherwise leave the last steering command active);
* no new camera frame has arrived for ``frame_timeout_s`` (SRS FR-4, FR-13:
  driving blind is never safe);
* the heartbeat thread itself has stopped sending (the car might keep its
  last command, so a stop burst is sent directly);
* the operator pressed the emergency stop (FR-28).

A trip latches the command sender to neutral, sends a stop burst at once
(stopped within 0.5 s, NFR-6) and stays tripped until the operator re-arms.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from enum import Enum

from rc_autodrive.config import SafetyConfig
from rc_autodrive.hal.base import LatestFrameBuffer
from rc_autodrive.safety.heartbeat import CommandSender

log = logging.getLogger(__name__)


class TripReason(str, Enum):
    LOOP_STALL = "control loop stalled"
    FRAME_TIMEOUT = "camera frames stopped"
    HEARTBEAT_STALL = "heartbeat sender stalled"
    EMERGENCY_STOP = "emergency stop"
    RACE_END = "race timer ended"
    PILOT_ERROR = "pilot kept failing"
    WATCHDOG_ERROR = "watchdog check failed"
    SHUTDOWN = "program exit"


_PLANNED = {TripReason.RACE_END, TripReason.SHUTDOWN}


class Watchdog:
    def __init__(
        self,
        cfg: SafetyConfig,
        sender: CommandSender,
        frames: LatestFrameBuffer,
        on_trip: Callable[[TripReason], None] | None = None,
    ) -> None:
        self._cfg = cfg
        self._sender = sender
        self._frames = frames
        self._on_trip = on_trip
        self._lock = threading.Lock()
        self._armed = False
        self._trip: TripReason | None = None
        self._last_pet = time.monotonic()
        self._armed_at = time.monotonic()
        self._running = threading.Event()
        self._thread: threading.Thread | None = None

    # -- called by other threads ------------------------------------------
    def pet(self) -> None:
        """The control loop calls this every iteration to prove it is alive."""
        with self._lock:
            self._last_pet = time.monotonic()

    def arm(self) -> None:
        """Start guarding (the car may move). Clears an earlier trip."""
        with self._lock:
            self._armed = True
            self._trip = None
            now = time.monotonic()
            self._last_pet = now
            self._armed_at = now
        self._sender.release()
        log.info("watchdog armed")

    def disarm(self) -> None:
        """Car is held neutral on purpose (waiting / stopped): nothing to guard."""
        with self._lock:
            self._armed = False
        self._sender.latch_neutral()

    def trip(self, reason: TripReason) -> None:
        """Stop the car now. Idempotent: only the first reason is kept."""
        with self._lock:
            first = self._trip is None
            if first:
                self._trip = reason
            self._armed = False
        self._sender.latch_neutral()
        if not first:
            return
        level = logging.INFO if reason in _PLANNED else logging.ERROR
        log.log(level, "car stopped", extra={"reason": reason.value})
        self._sender.stop_burst()
        if self._on_trip is not None:
            self._on_trip(reason)

    @property
    def tripped(self) -> TripReason | None:
        with self._lock:
            return self._trip

    @property
    def armed(self) -> bool:
        with self._lock:
            return self._armed

    # -- the watchdog thread ------------------------------------------------
    def check_once(self, now: float | None = None) -> TripReason | None:
        """One check; returns the reason it tripped for, if any. Public for tests."""
        now = time.monotonic() if now is None else now
        with self._lock:
            if not self._armed:
                return None
            last_pet, armed_at = self._last_pet, self._armed_at
        reason: TripReason | None = None
        frame = self._frames.latest()
        frame_t = frame.arrived_at if frame is not None else armed_at
        if now - last_pet > self._stall_limit(now):
            reason = TripReason.LOOP_STALL
        elif now - max(frame_t, armed_at) > self._cfg.frame_timeout_s:
            reason = TripReason.FRAME_TIMEOUT
        elif now - self._sender.last_beat > 3 * self._sender.period_s + 0.1:
            reason = TripReason.HEARTBEAT_STALL
        if reason is not None:
            self.trip(reason)
        return reason

    def _stall_limit(self, now: float) -> float:
        """How long the loop may go quiet. Short while the car may be moving; longer
        once zero throttle has been going out for a while (the car has coasted to a
        stop), when a slow frame (the stop-and-go pilot looking at its still frames)
        cannot move it anywhere. The heartbeat keeps sending that zero throttle."""
        c = self._cfg
        if now - self._sender.still_since >= c.still_after_s:
            return max(c.loop_stall_timeout_s, c.still_stall_timeout_s)
        return c.loop_stall_timeout_s

    def start(self) -> None:
        self._running.set()
        self._thread = threading.Thread(target=self._run, name="watchdog", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        period = 1.0 / self._cfg.watchdog_hz
        while self._running.is_set():
            try:
                self.check_once()
            except Exception:  # the watchdog must never die silently
                log.exception("watchdog check failed; stopping car")
                self._sender.latch_neutral()
                try:
                    self.trip(TripReason.WATCHDOG_ERROR)   # so the race shows STOPPED, not AUTO
                except Exception:
                    log.exception("watchdog trip failed")
            time.sleep(period)

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
