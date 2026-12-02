"""End-to-end on the mock backend: threads, heartbeat, watchdog, CSV."""

import csv
import time
from dataclasses import replace
from pathlib import Path

from rc_autodrive.app import App
from rc_autodrive.config import AppConfig, RaceConfig, LoggingConfig
from rc_autodrive.control.pilot import PilotOutput
from rc_autodrive.hal.mock import MockCamera, MockDriveOutput
from rc_autodrive.models import DriveCommand, Mode
from rc_autodrive.safety import TripReason


class StraightPilot:
    def decide(self, frame, race):  # type: ignore[no-untyped-def]
        return PilotOutput(DriveCommand(50, race.straight_speed), line_found=True)


def cfg(tmp_path: Path, duration: float = 60.0) -> AppConfig:
    return replace(AppConfig(),
                   race=RaceConfig(duration_s=duration, speeds_file=str(tmp_path / "s.json")),
                   logging=LoggingConfig(record_dir=str(tmp_path / "runs")))


def test_headless_run_heartbeat_and_csv(tmp_path: Path) -> None:
    app = App(cfg(tmp_path), pilot=StraightPilot())
    summary = app.run_headless(1.0)
    assert summary.processed >= 15                      # ~20 fps mock camera
    assert summary.commands_sent is not None and summary.commands_sent >= 18  # 20 Hz heartbeat
    drive = app.drive
    assert isinstance(drive, MockDriveOutput)
    assert drive.last is not None and drive.last.is_neutral  # exit ends neutral (FR-30)
    rows = list(csv.DictReader(Path(summary.log_path).open()))
    assert rows and set(rows[0]) >= {"time_s", "frame", "wheel", "speed"}
    assert any(float(r["speed"]) > 0 for r in rows)


def test_race_timer_stops_car_fr27(tmp_path: Path) -> None:
    app = App(cfg(tmp_path, duration=0.4), pilot=StraightPilot())
    app.run_headless(1.0)
    assert app.watchdog.tripped is TripReason.RACE_END
    assert app.race.snapshot().mode is Mode.STOPPED


def test_camera_dropout_stops_car_fr4(tmp_path: Path) -> None:
    app = App(replace(cfg(tmp_path)), pilot=StraightPilot())
    cam = app.camera
    assert isinstance(cam, MockCamera)
    app._start_threads()  # noqa: SLF001
    try:
        app.start_race()
        time.sleep(0.3)
        assert not app.sender.current().is_neutral
        cam.pause()
        t0 = time.monotonic()
        while app.watchdog.tripped is None and time.monotonic() - t0 < 3:
            time.sleep(0.01)
        assert app.watchdog.tripped is TripReason.FRAME_TIMEOUT
        assert time.monotonic() - t0 < app.cfg.safety.frame_timeout_s + 0.5
        assert app.sender.current().is_neutral
    finally:
        app._shutdown()  # noqa: SLF001


def test_keys_emergency_stop_and_speeds(tmp_path: Path) -> None:
    app = App(cfg(tmp_path), pilot=StraightPilot())
    app.handle_key(ord("2"))
    assert app.race.snapshot().straight_speed == 65
    for _ in range(10):
        app.handle_key(ord("4"))
    assert app.race.snapshot().turn_speed <= app.race.snapshot().straight_speed  # FR-23
    app.watchdog.arm()
    app.handle_key(ord("x"))
    assert app.watchdog.tripped is TripReason.EMERGENCY_STOP
    assert app.handle_key(ord("q")) is False
    app.recorder.close()
