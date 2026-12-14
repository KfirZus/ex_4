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
from rc_autodrive.control.race import RaceState
from rc_autodrive.hal.base import LatestFrameBuffer
from rc_autodrive.models import DriveCommand, Frame, Mode
from rc_autodrive.safety import CommandSender, TripReason, Watchdog
from rc_autodrive.telemetry.recorder import CsvRecorder

log = logging.getLogger(__name__)

_WAIT_TIMEOUT_S = 0.05  # short, so the loop keeps petting the watchdog without frames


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
    ) -> None:
        self._frames = frames
        self._pilot = pilot
        self._race = race
        self._sender = sender
        self._watchdog = watchdog
        self._max_age_s = max_frame_age_ms / 1000.0
        self._recorder = recorder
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
            age_s = frame.age_s(t0)
            if age_s > self._max_age_s:
                skipped += 1
                continue

            if self._race.timer_expired(t0):
                self._watchdog.trip(TripReason.RACE_END)  # FR-27: stop + center

            race = self._race.snapshot(t0)
            out = self._pilot.decide(frame, race)
            if race.mode is Mode.AUTO:
                command = out.command
            elif race.mode is Mode.MANUAL:
                command = self.manual
            else:
                command = DriveCommand.neutral()
            self._sender.set_command(command)
            sent = self._sender.current()

            proc_ms = (time.monotonic() - t0) * 1000.0
            processed += 1
            if self._recorder is not None:
                self._recorder.write(
                    frame=frame.index, wheel=sent.steering, speed=sent.speed,
                    mode=race.mode.value, frame_age_ms=age_s * 1000.0,
                    proc_ms=proc_ms, line_found=out.line_found,
                    power=out.debug.get("power"),
                )
            with self._lock:
                self._status = LoopStatus(frame, sent, out, age_s * 1000.0, proc_ms,
                                          processed, skipped)
