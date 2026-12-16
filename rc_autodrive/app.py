"""Wires the layers together and runs the operator window (SRS 6.2 keys).

Threads: camera reader, control loop, heartbeat sender, watchdog. The main
thread only draws the window and reads keys, because OpenCV windows must
live on the main thread on macOS.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from rc_autodrive.config import AppConfig
from rc_autodrive.control.lane_pilot import LanePilot
from rc_autodrive.control.loop import ControlLoop
from rc_autodrive.control.pilot import Pilot
from rc_autodrive.control.race import RaceState
from rc_autodrive.hal import create_backend
from rc_autodrive.manual_drive import KeyHold, ManualDriver
from rc_autodrive.models import STEERING_STRAIGHT, DriveCommand, Mode
from rc_autodrive.safety import CommandSender, TripReason, Watchdog
from rc_autodrive.telemetry.recorder import CsvRecorder

log = logging.getLogger(__name__)

KEY_GUIDE = ("G start | X stop | M auto/manual | 1/2 straight -/+ | 3/4 turn -/+ | "
             "manual: hold W drive, S/SPACE brake, A/D steer | P shot | Q quit")
WINDOW_TITLE = "RC Auto-Driver"

# The same physical keys on the Hebrew keyboard layout, so the controls work
# without switching the layout to English first (Alt+Shift).
_HEBREW_KEYS = {
    "ע": "g", "ס": "x", "צ": "m", "'": "w", "ש": "a", "ד": "s",
    "ג": "d", "ב": "c", "פ": "p", "/": "q",
}


def key_to_char(key: int) -> str:
    """Turn a cv2.waitKey code into a lowercase English key letter ('' if unknown).

    With a Hebrew layout Windows reports the Hebrew letter, either as a
    Unicode code (> 255) or as a Windows-1255 byte (0xE0..0xFA).
    """
    if key < 0:
        return ""
    key &= 0xFFFF  # some OpenCV builds add modifier bits (e.g. NumLock) above this
    if key > 255:
        ch = chr(key)
    elif 0xE0 <= key <= 0xFA:
        ch = bytes([key]).decode("cp1255", errors="ignore")
    else:
        ch = chr(key)
    return _HEBREW_KEYS.get(ch, ch.lower())


@dataclass
class RunSummary:
    processed: int
    skipped_stale: int
    commands_sent: int | None
    trip: TripReason | None
    log_path: str


# Battery meter. The car reports nothing, but the pilot measures how fast it
# really turns against the car model (TurnGain): that ratio follows the
# battery - ~1 on the tired battery the model was made on, 3-4 just charged
# (real runs 2026-12-12/13). It is a measurement of the car's power, not volts.
# Where 0 % and 100 % sit: pilot.battery_power_empty / _full (calibrate them:
# note the value just after a full charge and when the car gets sluggish).


def battery_text(power: float | None, empty: float = 0.6, full: float = 3.0) -> str:
    if power is None:
        return "battery: ? (measured after a few turns)"
    level = min(1.0, max(0.0, (power - empty) / max(1e-6, full - empty)))
    bar = "#" * round(level * 10) + "-" * (10 - round(level * 10))
    note = "  LOW - charge soon" if level < 0.15 else ""
    return f"battery ~{level * 100:3.0f}% [{bar}] power x{power:.1f}{note}"


class App:
    def __init__(self, cfg: AppConfig, pilot: Pilot | None = None) -> None:
        self.cfg = cfg
        self.camera, self.drive = create_backend(cfg)
        self.race = RaceState(cfg.race)
        self.sender = CommandSender(self.drive, cfg.timing.heartbeat_hz, cfg.safety)
        self.watchdog = Watchdog(cfg.safety, self.sender, self.camera.buffer, self._on_trip)
        self.recorder = CsvRecorder(cfg.logging.record_dir)
        if cfg.logging.record_camera and hasattr(self.camera, "set_recording"):
            self.camera.set_recording(self.recorder.run_dir / "camera.mp4")
        # the real car keeps what the camera learned about its steering between runs
        memory = Path(cfg.logging.record_dir) / "learned_steering.json" if cfg.backend.value == "udp" else None
        if pilot is None and cfg.step.enabled:
            from rc_autodrive.control.step_pilot import StepPilot
            pilot = StepPilot(cfg.pilot, cfg.step, cfg.camera, cfg.car,
                              timed_settle=cfg.backend.value != "udp",
                              ramp_pct_per_s=cfg.safety.throttle_ramp_pct_per_s)
            log.info("stop-and-go pilot (step.enabled)")
        pilot = pilot or LanePilot(cfg.pilot, cfg.camera, cfg.car, memory=memory)
        self.pilot = pilot
        self.loop = ControlLoop(self.camera.buffer, pilot, self.race,
                                self.sender, self.watchdog, cfg.timing.max_frame_age_ms,
                                self.recorder)
        self.manual_driver = ManualDriver(KeyHold(WINDOW_TITLE))

    def _on_trip(self, reason: TripReason) -> None:
        self.race.set_mode(Mode.STOPPED)

    # -- operator actions (keys) ------------------------------------------------
    def start_race(self) -> None:
        self.loop.request_fresh_start()
        self.loop.set_manual(DriveCommand.neutral())
        self.race.start_race()
        self.watchdog.arm()
        log.info("race started", extra={"duration_s": self.cfg.race.duration_s})

    def emergency_stop(self) -> None:
        self.watchdog.trip(TripReason.EMERGENCY_STOP)
        self.manual_driver.reset()

    def tick_manual(self) -> None:
        """Manual mode: turn the held W/A/S/D keys into the manual command (call often)."""
        race = self.race.snapshot()
        if race.mode is not Mode.MANUAL:
            return
        cmd = self.manual_driver.update(self.loop.manual, race.straight_speed)
        self.loop.set_manual(cmd)

    def toggle_manual(self) -> Mode:
        """M key: switch auto/manual, or start/stop free manual driving."""
        mode = self.race.toggle_manual()
        self.manual_driver.reset()
        if mode is Mode.MANUAL:
            self.loop.set_manual(DriveCommand.neutral())  # never inherit an old speed
            if not self.watchdog.armed:
                self.watchdog.arm()  # releases the stop latch so manual keys move the car
        elif mode is Mode.WAITING:
            self.loop.set_manual(DriveCommand.neutral())
            self.watchdog.disarm()   # back to standing still, latched neutral
        log.info("mode", extra={"mode": mode.value})
        return mode

    def handle_key(self, key: int) -> bool:
        """Apply one key press. Returns False when the operator wants to quit."""
        ch = key_to_char(key)
        if key == 27 or ch == "q":
            return False
        if ch == "g":
            self.start_race()
        elif ch == "x":
            self.emergency_stop()
        elif ch == "m":
            self.toggle_manual()
        elif ch in ("1", "2"):
            self.race.adjust_straight(-1 if ch == "1" else 1)
        elif ch in ("3", "4"):
            self.race.adjust_turn(-1 if ch == "3" else 1)
        elif ch in ("w", "a", "s", "d", " "):
            # Game controls, held: W drive, S / SPACE brake (no reverse), A / D steer.
            self.manual_driver.keys.press(ch)
            self.tick_manual()
        elif ch == "c":
            self.loop.set_manual(DriveCommand(STEERING_STRAIGHT, self.loop.manual.speed))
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
            while time.monotonic() < end:
                time.sleep(0.05)
        finally:
            summary = self.summary()
            self._shutdown()
        return summary

    def run_window(self) -> RunSummary:
        import cv2
        self._start_threads()
        try:
            while True:
                self._draw()
                key = cv2.waitKey(15)
                if key != -1 and not self.handle_key(key):
                    break
                self.tick_manual()
        except KeyboardInterrupt:
            log.info("ctrl+c received")
        finally:
            summary = self.summary()
            self._shutdown()
            cv2.destroyAllWindows()
        return summary

    def run_web(self, host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True) -> RunSummary:
        """The operator window as a local web page (rc_autodrive.web), no OpenCV window."""
        import webbrowser

        from rc_autodrive.web.server import WebConsole
        console = WebConsole(self, host, port)
        self._start_threads()
        console.start()
        print(f"\n  Web console: {console.url}   (Ctrl+C or the Quit button to stop)\n", flush=True)
        if open_browser:
            webbrowser.open(console.url)
        try:
            while not console.quit_requested.is_set():
                console.tick()
                time.sleep(0.015)
        except KeyboardInterrupt:
            log.info("ctrl+c received")
        finally:
            summary = self.summary()
            self._shutdown()
            console.stop()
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
        free = race.mode is Mode.MANUAL and not self.race.race_running
        no_limit = free or race.time_left_s == float("inf")
        timer = "free drive, no timer" if no_limit else f"{race.time_left_s:4.1f}s left"
        lines = [
            f"{race.mode.value}  {timer}  straight {race.straight_speed}% turn {race.turn_speed}%",
            f"slope {slope:+.2f}  age {status.frame_age_ms:3.0f}ms  proc {status.proc_ms:4.1f}ms"
            + ("" if status.pilot and status.pilot.line_found
               else "  GUARDRAIL" if status.pilot and status.pilot.debug.get("edge") else "  NO LINE"),
        ]
        power = status.pilot.debug.get("power") if status.pilot else None
        if power is not None:
            self._power = power
        if self.cfg.backend.value == "sim":
            # The sim car has no battery: it always behaves like the car model, so the
            # meter would sit at a fixed ~20 % (power x1.0, the tired-battery calibration).
            lines.append("battery: n/a in the simulator")
        else:
            lines.append(battery_text(getattr(self, "_power", None),
                                      self.cfg.pilot.battery_power_empty, self.cfg.pilot.battery_power_full))
        for source in (self.camera, self.drive):
            status_lines = getattr(source, "status_lines", None)
            if callable(status_lines):
                lines += status_lines()
        if self.watchdog.tripped:
            lines.append(f"STOPPED: {self.watchdog.tripped.value}")
        img = draw_overlay(status.frame.image, geo, status.command, lines,
                           debug=status.pilot.debug if status.pilot else None)
        cv2.putText(img, KEY_GUIDE, (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW_TITLE, img)
