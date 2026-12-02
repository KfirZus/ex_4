"""Simulator and lane pilot (SRS section 8 tests T-S2 to T-S7)."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from rc_autodrive.config import AppConfig, CameraConfig, LoggingConfig, PilotConfig, RaceConfig
from rc_autodrive.control.lane_pilot import LanePilot
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.models import DriveCommand, Frame, Mode
from rc_autodrive.perception.lane import CenterLineDetector, ground_row
from rc_autodrive.sim.benchmark import run
from rc_autodrive.sim.car_model import BicycleCar
from rc_autodrive.sim.world import SimWorld


def test_render_size_and_line_in_middle() -> None:
    world = SimWorld(AppConfig())
    img = world.render()
    assert img.shape == (240, 320, 3) and img.dtype == np.uint8
    geo = CenterLineDetector(PilotConfig(), CameraConfig()).detect(img, 0.3)
    assert geo.found and geo.near is not None
    assert abs(geo.near[0] - 160) < 20   # car starts on the center line


def test_ground_row_moves_up_with_distance() -> None:
    cam = CameraConfig()
    rows = [ground_row(d, cam, 320, 240) for d in (0.3, 0.6, 1.2, 3.0)]
    assert rows == sorted(rows, reverse=True)
    assert 0 < rows[-1] < rows[0] <= 240


def test_car_model_turn_direction_and_speed_limit() -> None:
    cfg = AppConfig().car
    car = BicycleCar(cfg, 0.0, 0.0, 0.0)
    for _ in range(400):
        car.step(DriveCommand(steering=0, speed=100), 0.005)  # full left
    assert car.state.yaw > 0                                   # counter-clockwise = left
    assert car.state.speed_mps <= cfg.max_speed_mps + 1e-9


def test_lost_line_stops_after_timeout_fr13() -> None:
    pilot = LanePilot(PilotConfig(), CameraConfig(), AppConfig().car)
    race = RaceSnapshot(Mode.AUTO, 60, 60, 35)
    blank = np.full((240, 320, 3), 60, np.uint8)
    first = pilot.decide(Frame(blank, 0, 0.0), race, now=0.1)
    assert not first.line_found
    late = pilot.decide(Frame(blank, 1, 0.0), race, now=2.0)
    assert late.command.speed == 0.0


def test_benchmark_oval_laps_and_records(tmp_path: Path) -> None:
    cfg = replace(AppConfig(), sim=replace(AppConfig().sim, track="oval"),
                  logging=LoggingConfig(record_dir=str(tmp_path)))
    result = run(cfg, duration_s=20.0, video_dir=tmp_path / "bench")
    assert result.score.laps >= 1
    assert result.score.out_of_lane_s == 0.0
    for name in ("original.mp4", "overlay.mp4", "log.csv"):
        assert (tmp_path / "bench" / name).stat().st_size > 0
    rows = (tmp_path / "bench" / "log.csv").read_text().splitlines()
    assert rows[0] == "time_s,frame,wheel,speed" and len(rows) > 400


def test_sim_backend_through_app(tmp_path: Path) -> None:
    from rc_autodrive.app import App
    from rc_autodrive.config import Backend
    cfg = replace(AppConfig(), backend=Backend.SIM,
                  race=RaceConfig(speeds_file=str(tmp_path / "s.json")),
                  logging=LoggingConfig(record_dir=str(tmp_path / "runs")))
    app = App(cfg)
    summary = app.run_headless(2.0)
    assert summary.processed > 20
    world = app.camera.world  # type: ignore[attr-defined]
    assert world.car.state.speed_mps < 0.05 or world.score.samples > 0
    assert world.score.max_offset_m < cfg.sim.lane_half_width_m
