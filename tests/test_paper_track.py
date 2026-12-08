"""Paper track profile: black lines on white paper, low level camera (No. 6401)."""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from rc_autodrive.config import load_config
from rc_autodrive.perception.lane import CenterLineDetector, ground_row, to_ground
from rc_autodrive.sim.benchmark import run
from rc_autodrive.sim.world import SimWorld

PAPER = Path(__file__).resolve().parents[1] / "config.paper.yaml"


def test_paper_profile_loads_and_renders_16_9() -> None:
    cfg = load_config(str(PAPER))
    assert cfg.pilot.line_color == "auto" and cfg.pilot.steering_law == "pursuit"
    img = SimWorld(cfg).render()
    assert img.shape == (180, 320, 3)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert gray[-1].mean() > 150             # white paper under the car
    assert gray[-5:, 150:170].min() < 90     # black dash in the middle


def test_to_ground_inverts_ground_row() -> None:
    cam = load_config(str(PAPER)).camera
    for d in (0.06, 0.12, 0.3):
        row = ground_row(d, cam, 320, 180)
        fwd, left = to_ground(np.array([[160.0, row]]), cam, 320, 180)[0]
        assert abs(fwd - d) < 1e-6 and abs(left) < 1e-9
    assert len(to_ground(np.array([[160.0, 80.0]]), cam, 320, 180)) == 0   # above the horizon


def test_dark_line_found_on_paper() -> None:
    cfg = load_config(str(PAPER))
    geo = CenterLineDetector(cfg.pilot, cfg.camera).detect(SimWorld(cfg).render(), 0.12)
    assert geo.found and geo.near is not None and abs(geo.near[0] - 160) < 15


def test_solid_edge_line_is_not_taken_for_the_center_line() -> None:
    cfg = load_config(str(PAPER))
    img = np.full((180, 320, 3), 210, np.uint8)
    cv2.line(img, (60, 179), (150, 95), (20, 20, 20), 4)          # solid edge, left
    assert not CenterLineDetector(cfg.pilot, cfg.camera).detect(img, 0.12).found
    for y in range(179, 95, -20):                                  # dashed center line: 8 px dash, 12 px gap
        cv2.line(img, (200 - (179 - y) // 4, y), (200 - (179 - y + 8) // 4, y - 8), (20, 20, 20), 4)
    geo = CenterLineDetector(cfg.pilot, cfg.camera).detect(img, 0.12)
    assert geo.found and geo.near is not None and geo.near[0] > 150


def test_pursuit_drives_the_hairpin_track() -> None:
    cfg = load_config(str(PAPER))
    cfg = replace(cfg, sim=replace(cfg.sim, track="paper_hairpin"))
    result = run(cfg, duration_s=25.0, stop_on_exit=True)
    assert result.score.time_s >= 24.9           # never left the lane
    assert result.score.laps >= 1
    assert result.score.max_offset_m < 0.5 * cfg.sim.lane_half_width_m


def test_replay_runs_a_video_through_the_pilot(tmp_path: Path) -> None:
    from rc_autodrive.replay import main as replay_main
    cfg = load_config(str(PAPER))
    world = SimWorld(cfg)
    video = tmp_path / "clip.mp4"
    wr = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"mp4v"), 25.0, (1280, 720))
    for _ in range(10):
        wr.write(cv2.resize(world.render(), (1280, 720)))   # like the car's 16:9 stream
    wr.release()
    cfg_file = tmp_path / "cfg.yaml"
    text = PAPER.read_text(encoding="utf-8").replace("record_dir: runs", f"record_dir: {tmp_path.as_posix()}/runs")
    cfg_file.write_text(text, encoding="utf-8")
    assert replay_main([str(video), "--config", str(cfg_file), "--no-window"]) == 0
    logs = list((tmp_path / "runs").glob("replay_clip_*/log.csv"))
    assert len(logs) == 1
    rows = logs[0].read_text(encoding="utf-8").splitlines()
    assert len(rows) == 11 and rows[1].split(",")[2] == "1"   # header + 10 frames, line found


def test_diagonal_edge_line_and_floor_are_not_the_center_line() -> None:
    """Course-video failures: a slanted solid edge (wide per row, so the row
    tracker saw fake gaps) and dark floor beyond the paper were followed."""
    cfg = load_config(str(PAPER))
    img = np.full((180, 320, 3), 200, np.uint8)
    cv2.line(img, (20, 179), (300, 110), (20, 20, 20), 5)        # shallow solid edge line
    img[100:140, 280:] = (90, 90, 90)                               # wood floor beyond the paper
    assert not CenterLineDetector(cfg.pilot, cfg.camera).detect(img, 0.12).found


def test_auto_mode_finds_white_dashes_on_dark_asphalt() -> None:
    """Course video 12: a printed road mat, white lines on dark asphalt, with
    yellow paint and a solid white edge line. Auto mode must follow the dashes."""
    cfg = load_config(str(PAPER))
    img = np.full((180, 320, 3), (70, 55, 45), np.uint8)               # dark blue-gray asphalt (BGR)
    for y in range(179, 95, -20):                                        # white dashed center line
        cv2.line(img, (160 + (179 - y) // 6, y), (160 + (179 - y + 9) // 6, y - 9), (235, 235, 235), 4)
    cv2.line(img, (20, 179), (120, 100), (235, 235, 235), 4)            # solid white edge line
    cv2.rectangle(img, (250, 120), (319, 179), (40, 200, 230), -1)      # yellow paint (BGR)
    det = CenterLineDetector(cfg.pilot, cfg.camera)
    geo = det.detect(img, 0.12)
    assert det.bright_lines                                              # it saw a dark track
    assert geo.found and geo.near is not None and 150 < geo.near[0] < 190


def test_auto_mode_rejects_edge_line_and_paint_without_dashes() -> None:
    cfg = load_config(str(PAPER))
    img = np.full((180, 320, 3), (70, 55, 45), np.uint8)
    cv2.line(img, (20, 179), (300, 110), (235, 235, 235), 5)            # only a solid edge line
    cv2.rectangle(img, (130, 140), (190, 179), (40, 200, 230), -1)      # and yellow paint
    assert not CenterLineDetector(cfg.pilot, cfg.camera).detect(img, 0.12).found
