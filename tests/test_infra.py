"""Milestone 0: the proven infrastructure fixes ported from the old branches.

Each test pins down one lesson from the real runs (see the redesign plan,
"Lessons learned"), so it cannot quietly come back.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rc_autodrive.config import (
    CameraConfig, ConfigError, LaneConfig, SafetyConfig, LiveConfig, config_fingerprint,
    load_config, validate,
)
from rc_autodrive.control.loop import ControlLoop
from rc_autodrive.control.pilot import PilotOutput
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.hal.base import LatestFrameBuffer
from rc_autodrive.hal.mock import MockDriveOutput
from rc_autodrive.logging_setup import setup_logging
from rc_autodrive.models import DriveCommand, Frame, Mode
from rc_autodrive.safety import CommandSender, TripReason, Watchdog
from rc_autodrive.telemetry.recorder import CsvRecorder

ROOT = Path(__file__).resolve().parents[1]
SAFETY = SafetyConfig(stop_burst_count=2, stop_burst_interval_s=0.001)


# -- logging never blocks the control loop (2026-12-17: 1-2 s stalls) -----------
class _SlowStream:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def write(self, text: str) -> None:
        time.sleep(0.3)                      # a console paused by a click or selection
        self.lines.append(text)

    def flush(self) -> None:
        pass


def test_logging_goes_through_a_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    slow = _SlowStream()
    real_handler = logging.StreamHandler
    monkeypatch.setattr(logging, "StreamHandler", lambda: real_handler(slow))
    setup_logging("INFO")
    try:
        t0 = time.perf_counter()
        logging.getLogger("test").info("step planned", extra={"stretch_cm": 6})
        assert time.perf_counter() - t0 < 0.05
        assert isinstance(logging.getLogger().handlers[0], logging.handlers.QueueHandler)
    finally:
        from rc_autodrive import logging_setup
        logging_setup._stop_listener()      # flushes the queue through the slow stream
        logging.getLogger().handlers[:] = []
    assert any("step planned" in line for line in slow.lines)


# -- frames are timed by the stream clock, not by arrival (2026-12-16) ----------
def test_frame_clock_uses_index_and_fps() -> None:
    buf = LatestFrameBuffer()
    buf.fps = 25.0
    frames = [buf.put(np.zeros((4, 4, 3), np.uint8)) for _ in range(3)]
    time.sleep(0.01)                        # arrival gaps must not matter
    frames.append(buf.put(np.zeros((4, 4, 3), np.uint8)))
    assert [f.stream_time_s for f in frames] == pytest.approx([0.0, 0.04, 0.08, 0.12])


def test_frame_keeps_the_full_size_picture() -> None:
    small, full = np.zeros((180, 320, 3), np.uint8), np.ones((720, 1280, 3), np.uint8)
    frame = LatestFrameBuffer().put(small, full)
    assert frame.full_image is full and frame.image is small
    assert Frame(small, 0, 0.0).full_image is small


# -- a NaN can never reach the car as full left ---------------------------------
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_command_is_neutral(bad: float) -> None:
    assert DriveCommand(bad, 40).is_neutral
    assert DriveCommand(70, bad).is_neutral


# -- a pilot crash stops the car, not the loop thread --------------------------
class _CrashingPilot:
    def __init__(self) -> None:
        self.calls = 0

    def decide(self, frame: Frame, race: RaceSnapshot) -> PilotOutput:
        self.calls += 1
        raise ValueError("bad geometry")


def _loop(pilot: object) -> tuple[ControlLoop, Watchdog]:
    sender = CommandSender(MockDriveOutput(), 20.0, SAFETY)
    frames = LatestFrameBuffer()
    wd = Watchdog(SAFETY, sender, frames)
    wd.arm()
    return ControlLoop(frames, pilot, None, sender, wd, 100.0, max_pilot_errors=3), wd  # type: ignore[arg-type]


def test_pilot_exception_gives_neutral_then_trips() -> None:
    loop, wd = _loop(_CrashingPilot())
    race = RaceSnapshot(Mode.AUTO, 60.0, 40, 40)
    frame = Frame(np.zeros((4, 4, 3), np.uint8), 0, time.monotonic())
    logging.disable(logging.CRITICAL)
    try:
        for _ in range(2):
            assert loop._decide(frame, race).command.is_neutral
        assert wd.tripped is None
        loop._decide(frame, race)
    finally:
        logging.disable(logging.NOTSET)
    assert wd.tripped is TripReason.PILOT_ERROR


# -- a failing watchdog check still stops the car and shows STOPPED -------------
def test_watchdog_error_trips() -> None:
    trips: list[TripReason] = []
    sender = CommandSender(MockDriveOutput(), 20.0, SAFETY)
    wd = Watchdog(replace(SAFETY, watchdog_hz=200.0), sender, LatestFrameBuffer(), trips.append)
    wd.arm()

    def broken(now: float | None = None) -> None:
        raise RuntimeError("boom")

    wd.check_once = broken  # type: ignore[method-assign]
    logging.disable(logging.CRITICAL)
    try:
        wd.start()
        deadline = time.monotonic() + 1.0
        while not trips and time.monotonic() < deadline:
            time.sleep(0.01)
        wd.stop()
    finally:
        logging.disable(logging.NOTSET)
    assert trips and trips[0] is TripReason.WATCHDOG_ERROR
    assert sender.current().is_neutral


# -- each run says what it was --------------------------------------------------
def test_recorder_writes_meta_and_pilot_time(tmp_path: Path) -> None:
    rec = CsvRecorder(tmp_path)
    rec.write_meta({"pilot": "StepPilot", "config_hash": "abc"})
    rec.write(frame=1, wheel=50, speed=0, mode="auto", frame_age_ms=3, proc_ms=4,
              line_found=True, pilot_ms=2.5)
    rec.close()
    assert json.loads((rec.run_dir / "meta.json").read_text())["pilot"] == "StepPilot"
    rows = list(csv.DictReader(rec.path.open()))
    assert rows[0]["pilot_ms"] == "2.50"


def test_recorder_logs_what_the_pilot_saw_and_why_it_stopped(tmp_path: Path) -> None:
    """The 2026-12-19 audit had to recompute perception offline: the log had no phase,
    level, offset or trip reason."""
    from types import SimpleNamespace as NS
    rec = CsvRecorder(tmp_path)
    rec.write(frame=7, wheel=80, speed=0, mode="stopped", frame_age_ms=3, proc_ms=4,
              line_found=True, pilot_ms=480,
              debug={"phase": 1.0, "level": 5.0, "offset_cm": -2.5, "heading_deg": 17.0,
                     "stops": 12.0}, trip="control loop stalled")
    move = NS(steering=80.0, throttle=31.0, hold_s=0.4, distance_m=0.1, curvature=-5.0)
    stop = NS(index=12, level=NS(name="FULL"), offset_m=-0.025, heading_deg=17.0, w=0.06,
              move=move, target=(0.1, -0.02), cycle_s=1.9, reasons=["a", "b"])
    rec.write_stop(stop, 7)
    rec.close()
    row = list(csv.DictReader(rec.path.open()))[0]
    assert (row["phase"], row["level"], row["offset_cm"], row["trip"]) == \
        ("1.00", "5.00", "-2.50", "control loop stalled")
    srow = list(csv.DictReader((rec.run_dir / "stops.csv").open()))[0]
    assert srow["level"] == "FULL" and srow["steering"] == "80.0" and srow["reasons"] == "a | b"


# -- the center-line profile and its checks -------------------------------------
def test_live_profile_loads() -> None:
    cfg = load_config(ROOT / "config.live.yaml")
    assert cfg.lane.half_width_m == pytest.approx(0.055)
    assert cfg.lane.dash_m == pytest.approx(0.05) and cfg.lane.gap_m == pytest.approx(0.05)
    assert cfg.camera.model == "fisheye" and cfg.camera.pitch_deg == pytest.approx(-1.65)
    assert cfg.camera.height_m == pytest.approx(0.030)
    assert cfg.camera.width_px == 1280 and cfg.camera.fps == 25.0
    assert cfg.live.latency_s == pytest.approx(0.72)


def test_fingerprint_follows_the_settings() -> None:
    cfg = load_config(ROOT / "config.live.yaml")
    assert config_fingerprint(cfg) == config_fingerprint(load_config(ROOT / "config.live.yaml"))
    other = replace(cfg, lane=replace(cfg.lane, half_width_m=0.05))
    assert config_fingerprint(other) != config_fingerprint(cfg)


@pytest.mark.parametrize("change", [
    {"lane": LaneConfig(half_width_m=0.04)},                       # below its own minimum
    {"lane": LaneConfig(half_width_m=0.07, half_width_max_m=0.065)},  # above its maximum
    {"lane": LaneConfig(line_width_m=0.0)},
    {"live": LiveConfig(video_delay_s=0.9, latency_s=0.7)},      # video part above the total
    {"live": LiveConfig(speed_min_mps=0.3, speed_max_mps=0.2)},
    {"live": LiveConfig(car_half_width_m=0.0)},
    {"live": LiveConfig(lost_stop_s=0.1, lost_slow_s=0.3)},
    {"live": LiveConfig(restart_frames=0)},
    {"camera": CameraConfig(model="pinhole", hfov_deg=175)},
    {"camera": CameraConfig(model="zoom")},
    {"camera": CameraConfig(pitch_deg=-40)},
    {"camera": CameraConfig(distortion=(0.1, 0.0))},               # type: ignore[arg-type]
])
def test_bad_values_are_rejected(change: dict[str, object]) -> None:
    cfg = load_config(ROOT / "config.live.yaml")
    with pytest.raises(ConfigError):
        validate(replace(cfg, **change))


def test_unknown_key_in_new_section_rejected(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("lane:\n  half_widht_m: 0.05\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="half_widht_m"):
        load_config(path)
