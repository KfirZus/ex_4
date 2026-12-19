"""Wires the layers together and runs the operator window (SRS 6.2 keys).

Threads: camera reader, control loop, heartbeat sender, watchdog. The main
thread only draws the window and reads keys, because OpenCV windows must
live on the main thread on macOS.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from rc_autodrive.config import AppConfig, config_fingerprint
from rc_autodrive.control.lane_pilot import LanePilot
from rc_autodrive.control.loop import ControlLoop
from rc_autodrive.control.pilot import Pilot
from rc_autodrive.control.race import RaceState
from rc_autodrive.hal import create_backend
from rc_autodrive.models import STEERING_STRAIGHT, DriveCommand, Mode
from rc_autodrive.safety import CommandSender, TripReason, Watchdog
from rc_autodrive.telemetry.recorder import CsvRecorder

log = logging.getLogger(__name__)

KEY_GUIDE = "G start | X stop | M auto/manual | 1/2 straight -/+ | 3/4 turn -/+ | WASDC SPACE manual | P shot | Q quit"
MANUAL_STEER_STEP = 5.0  # steering units per key press in manual mode


@dataclass
class RunSummary:
    processed: int
    skipped_stale: int
    commands_sent: int | None
    trip: TripReason | None
    log_path: str


class App:
    def __init__(self, cfg: AppConfig, pilot: Pilot | None = None,
                 cfg_path: str | None = None) -> None:
        self.cfg = cfg
        self.camera, self.drive = create_backend(cfg)
        self.race = RaceState(cfg.race)
        self.sender = CommandSender(self.drive, cfg.timing.heartbeat_hz, cfg.safety)
        self.watchdog = Watchdog(cfg.safety, self.sender, self.camera.buffer, self._on_trip)
        self.recorder = CsvRecorder(cfg.logging.record_dir)
        pilot = pilot or LanePilot(cfg.pilot, cfg.camera, cfg.car)
        self.pilot = pilot
        self.recorder.write_meta({
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "backend": cfg.backend.value,
            "pilot": type(pilot).__name__, "config_path": cfg_path,
            "config_hash": config_fingerprint(cfg),
        })
        set_recording = getattr(self.camera, "set_recording", None)
        if cfg.logging.record_camera and callable(set_recording):
            set_recording(self.recorder.run_dir / "camera.mp4")
        self._hook_stop_log(pilot)
        self.loop = ControlLoop(self.camera.buffer, pilot, self.race,
                                self.sender, self.watchdog, cfg.timing.max_frame_age_ms,
                                self.recorder)

    def _hook_stop_log(self, pilot: Pilot) -> None:
        """Stop-and-go: one stops.csv row per stop, and the driver view at each stop as
        runs/<t>/stops/stop_NNNN.jpg (what it saw, labels, the planned move)."""
        if not hasattr(pilot, "on_stop") or not hasattr(pilot, "view"):
            return
        prev = pilot.on_stop
        folder = self.recorder.run_dir / "stops"

        def hook(rec, fused, frame) -> None:
            if prev:
                prev(rec, fused, frame)
            try:
                self.recorder.write_stop(rec, frame.index)
                if self.cfg.logging.record_stop_views:
                    import cv2

                    from rc_autodrive.ui.driver_view import render_view
                    folder.mkdir(exist_ok=True)
                    img = render_view(frame.image, pilot.view, self.cfg)
                    cv2.imwrite(str(folder / f"stop_{rec.index:04d}.jpg"), img,
                                [cv2.IMWRITE_JPEG_QUALITY, 80])
            except Exception:   # logging must never stop the car
                log.exception("stop log failed")
        pilot.on_stop = hook

    def _on_trip(self, reason: TripReason) -> None:
        self.race.set_mode(Mode.STOPPED)

    # -- operator actions (keys) ------------------------------------------------
    def start_race(self) -> None:
        self.loop.request_fresh_start()
        self.loop.set_manual(DriveCommand.neutral())
        self.race.start_race()
        on_start = getattr(self.pilot, "on_start", None)   # e.g. the calibration's next part
        if callable(on_start):
            on_start()
        self.watchdog.arm()
        log.info("race started", extra={"duration_s": self.cfg.race.duration_s})

    def emergency_stop(self) -> None:
        self.watchdog.trip(TripReason.EMERGENCY_STOP)

    def handle_key(self, key: int) -> bool:
        """Apply one key press. Returns False when the operator wants to quit."""
        ch = chr(key).lower() if 0 <= key < 256 else ""
        manual = self.loop.manual
        if key == 27 or ch == "q":
            return False
        if ch == "g":
            self.start_race()
        elif ch == "x":
            self.emergency_stop()
        elif ch == "m":
            log.info("mode", extra={"mode": self.race.toggle_manual().value})
        elif ch in "12":
            self.race.adjust_straight(-1 if ch == "1" else 1)
        elif ch in "34":
            self.race.adjust_turn(-1 if ch == "3" else 1)
        elif ch == "a":
            self.loop.set_manual(DriveCommand(manual.steering - MANUAL_STEER_STEP, manual.speed))
        elif ch == "d":
            self.loop.set_manual(DriveCommand(manual.steering + MANUAL_STEER_STEP, manual.speed))
        elif ch == "c":
            self.loop.set_manual(DriveCommand(STEERING_STRAIGHT, manual.speed))
        elif ch == "w":
            self.loop.set_manual(DriveCommand(manual.steering, self.race.snapshot().turn_speed))
        elif ch in ("s", " "):  # no reverse in this project: S also stops the throttle
            self.loop.set_manual(DriveCommand(manual.steering, 0.0))
        elif ch == "p":
            self._screenshot()
        return True

    def _screenshot(self) -> None:
        import cv2
        frame = self.loop.status.frame
        if frame is not None:
            path = self.recorder.run_dir / f"shot_{frame.index:06d}.png"
            cv2.imwrite(str(path), frame.image)
            log.info("screenshot saved", extra={"path": str(path)})

    # -- lifecycle ------------------------------------------------------------
    def _start_threads(self) -> None:
        self.camera.start()
        self.sender.start()
        self.watchdog.start()
        self.loop.start()

    def _shutdown(self) -> None:
        """Always ends with stop-and-center, whatever happened (FR-30)."""
        self.watchdog.trip(TripReason.SHUTDOWN)
        self.sender.latch_neutral()
        self.sender.stop_burst()
        for part in (self.loop, self.watchdog, self.sender, self.camera):
            try:
                part.stop()
            except Exception:
                log.exception("error while stopping", extra={"part": type(part).__name__})
        self.drive.close()
        self.recorder.close()

    def summary(self) -> RunSummary:
        status = self.loop.status
        count = getattr(self.drive, "count", None)
        return RunSummary(status.processed, status.skipped_stale,
                          count() if callable(count) else None,
                          self.watchdog.tripped, str(self.recorder.path))

    def run_headless(self, duration_s: float, auto_start: bool = True) -> RunSummary:
        """Run without a window (tests, CI, a PC with no display)."""
        self._start_threads()
        try:
            if auto_start:
                self.start_race()
            end = time.monotonic() + duration_s
            while time.monotonic() < end and not getattr(self.pilot, "finished", False):
                time.sleep(0.05)
        finally:
            summary = self.summary()
            self._shutdown()
        return summary

    def run_window(self) -> RunSummary:
        """Until Q/Esc, or until the pilot says it has finished (``pilot.finished``)."""
        import cv2
        self._start_threads()
        try:
            while not getattr(self.pilot, "finished", False):
                self._draw()
                key = cv2.waitKey(15)
                if key != -1 and not self.handle_key(key & 0xFF):
                    break
        except KeyboardInterrupt:
            log.info("ctrl+c received")
        finally:
            summary = self.summary()
            self._shutdown()
            cv2.destroyAllWindows()
        return summary

    def _draw(self) -> None:
        import cv2

        from rc_autodrive.telemetry.overlay import draw_overlay
        status = self.loop.status
        if status.frame is None:
            return
        race = self.race.snapshot()
        geo = status.pilot.geometry if status.pilot else None
        slope = status.pilot.debug.get("slope", 0.0) if status.pilot else 0.0
        lines = [
            f"{race.mode.value}  {race.time_left_s:4.1f}s left  straight {race.straight_speed}% turn {race.turn_speed}%",
            f"slope {slope:+.2f}  age {status.frame_age_ms:3.0f}ms  proc {status.proc_ms:4.1f}ms"
            + ("" if status.pilot and status.pilot.line_found else "  NO LINE"),
        ]
        status_lines = getattr(self.camera, "status_lines", None)
        if callable(status_lines):
            lines += status_lines()
        if self.watchdog.tripped:
            lines.append(f"STOPPED: {self.watchdog.tripped.value}")
        banner = getattr(self.pilot, "banner", "")   # what the operator must do now
        view = getattr(self.pilot, "view", None)       # the stop-and-go pilot's driver view
        if view is not None:
            from rc_autodrive.ui.driver_view import render_view
            img = render_view(status.frame.image, view, self.cfg)
        else:
            img = draw_overlay(status.frame.image, geo, status.command, lines)
        if banner:
            for i, text in enumerate(banner.split("\n")):
                org = (10, img.shape[0] // 2 + 34 * i)
                cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
                            cv2.LINE_AA)
        cv2.putText(img, KEY_GUIDE, (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("RC Auto-Driver", img)
