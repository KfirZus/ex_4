"""Main control loop: one decision per new frame (SRS FR-16).

Runs in its own thread. It is driven by frame arrival, not a fixed timer:
the camera sets the pace (15+ fps, NFR-2), and the heartbeat thread keeps
packets flowing at 20 Hz in between. Each frame is processed at most once
(FR-35) and frames older than ``max_frame_age_ms`` are skipped (FR-36),
because steering on an old picture steers toward where the car used to be.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

from rc_autodrive.control.pilot import Pilot, PilotOutput
from rc_autodrive.control.race import RaceSnapshot, RaceState
from rc_autodrive.hal.base import LatestFrameBuffer
from rc_autodrive.models import DriveCommand, Frame, Mode
from rc_autodrive.safety import CommandSender, TripReason, Watchdog
from rc_autodrive.telemetry.recorder import CsvRecorder

log = logging.getLogger(__name__)

_WAIT_TIMEOUT_S = 0.05  # short, so the loop keeps petting the watchdog without frames
_SLOW_FRAME_MS = 150.0  # frames slower than this are logged with where the time went


@dataclass(frozen=True)
class LoopStatus:
    """What the screen shows (SRS FR-32). Replaced as a whole each frame."""

    frame: Frame | None = None
    command: DriveCommand = field(default_factory=DriveCommand.neutral)
    pilot: PilotOutput | None = None
    frame_age_ms: float = 0.0
    proc_ms: float = 0.0
    processed: int = 0
    skipped_stale: int = 0


class ControlLoop:
    def __init__(
        self,
        frames: LatestFrameBuffer,
        pilot: Pilot,
        race: RaceState,
        sender: CommandSender,
        watchdog: Watchdog,
        max_frame_age_ms: float,
        recorder: CsvRecorder | None = None,
        max_pilot_errors: int = 5,
    ) -> None:
        self._frames = frames
        self._pilot = pilot
        self._race = race
        self._sender = sender
        self._watchdog = watchdog
        self._max_age_s = max_frame_age_ms / 1000.0
        self._recorder = recorder
        self._max_errors = max_pilot_errors
        self.pilot_errors = 0   # pilot exceptions in a row
        self._lock = threading.Lock()
        self._status = LoopStatus()
        self._manual = DriveCommand.neutral()
        self._flush = False
        self._running = threading.Event()
        self._thread: threading.Thread | None = None

    # -- called from the UI thread --------------------------------------------
    @property
    def status(self) -> LoopStatus:
        with self._lock:
            return self._status

    def set_manual(self, command: DriveCommand) -> None:
        with self._lock:
            self._manual = command

    @property
    def manual(self) -> DriveCommand:
        with self._lock:
            return self._manual

    def request_fresh_start(self) -> None:
        """Drop frames that arrived before the start key (FR-37)."""
        with self._lock:
            self._flush = True

    # -- the loop -----------------------------------------------------------
    def start(self) -> None:
        self._running.set()
        self._thread = threading.Thread(target=self._run, name="control-loop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _run(self) -> None:
        last_index = -1
        processed = skipped = 0
        while self._running.is_set():
            with self._lock:
                if self._flush:
                    last_index = max(last_index, self._frames.flush())
                    self._flush = False
            frame = self._frames.wait_newer(last_index, _WAIT_TIMEOUT_S)
            self._watchdog.pet()
            if frame is None:
                continue
            last_index = frame.index
            t0 = time.monotonic()
            t0_fine = time.perf_counter()   # monotonic() ticks every ~16 ms on Windows
            age_s = frame.age_s(t0)
            if age_s > self._max_age_s:
                skipped += 1
                continue

            if self._race.timer_expired(t0):
                self._watchdog.trip(TripReason.RACE_END)  # FR-27: stop + center

            race = self._race.snapshot(t0)
            p0 = time.perf_counter()
            out = self._decide(frame, race)
            pilot_ms = (time.perf_counter() - p0) * 1000.0
            if race.mode is Mode.AUTO:
                command = out.command
            elif race.mode is Mode.MANUAL:
                command = self.manual
            else:
                command = DriveCommand.neutral()
            self._sender.set_command(command)
            sent = self._sender.current()

            proc_ms = (time.perf_counter() - t0_fine) * 1000.0
            processed += 1
            if proc_ms > _SLOW_FRAME_MS:
                # where a slow frame went: in the pilot, or outside it (logging, locks, the OS)
                log.warning("slow frame", extra={"frame": frame.index, "proc_ms": round(proc_ms),
                                                 "pilot_ms": round(pilot_ms)})
            if self._recorder is not None:
                self._recorder.write(
                    frame=frame.index, wheel=sent.steering, speed=sent.speed,
                    mode=race.mode.value, frame_age_ms=age_s * 1000.0,
                    proc_ms=proc_ms, pilot_ms=pilot_ms, line_found=out.line_found,
                    debug=out.debug, trip=self._trip_text(),
                )
            with self._lock:
                self._status = LoopStatus(frame, sent, out, age_s * 1000.0, proc_ms,
                                          processed, skipped)

    def _trip_text(self) -> str:
        reason = self._watchdog.tripped
        return "" if reason is None else reason.value

    def _decide(self, frame: Frame, race: RaceSnapshot) -> PilotOutput:
        """The pilot's decision; a crash in it stops the car instead of the loop thread.

        Lesson from the old branch: one bad frame (odd geometry, a NaN) killed the
        thread, the heartbeat kept sending the last AUTO command until the watchdog
        saw the stall, and manual driving was dead until a restart.
        """
        try:
            out = self._pilot.decide(frame, race)
        except Exception:
            self.pilot_errors += 1
            if self.pilot_errors == 1 or self.pilot_errors % 50 == 0:
                log.exception("pilot failed; neutral this frame", extra={"in_a_row": self.pilot_errors})
            if self.pilot_errors >= self._max_errors and race.mode is Mode.AUTO:
                self._watchdog.trip(TripReason.PILOT_ERROR)
            return PilotOutput(DriveCommand.neutral(), False, {"pilot_error": 1.0})
        self.pilot_errors = 0
        return out
