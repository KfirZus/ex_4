"""The live fast run: strict lane finding on white and pink boards, and the live pilot."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rc_autodrive.config import load_config
from rc_autodrive.perception.live_lane import LiveLaneFinder
from rc_autodrive.sim.render import Effects, Renderer
from rc_autodrive.world.board import Board

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    return load_config(ROOT / "config.live.yaml")


def _finder(cfg, board: Board) -> LiveLaneFinder:
    # middle_gap_max_m is set per board (config.live.yaml holds the 12-17 board's 6.5 cm),
    # as the simulator test run sets it
    from dataclasses import replace

    from rc_autodrive.sim.livetest import narrowest
    lane = replace(cfg.lane, half_width_min_m=narrowest(board))
    return LiveLaneFinder(cfg.camera, lane, cfg.live.line_contrast, cfg.live.view_far_m,
                          middle_gap_max_m=board.lane.gap_m + 0.005)


def _near_error(board: Board, pose, track, arc_m: float = 0.08) -> float:
    """Worst distance of the found middle from the true middle over its first ``arc_m``."""
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(track.center, axis=0), axis=1))])
    _, off = board.nearest(pose.to_board(track.center[arc <= arc_m]))
    return float(np.abs(off).max())


@pytest.mark.parametrize("name", ["white_1", "pink_1"])
def test_lane_found_on_the_middle_line_all_round_the_board(cfg, name: str) -> None:
    """Every 10 cm of the lap, car up to 1.5 cm off the middle and 14 degrees turned:
    the lane is found nearly everywhere, and where it is found its near part is on the
    middle line (never one line over, which is ~6 cm)."""
    board = Board.load(name, cfg.lane)
    r = Renderer(board, cfg.camera, (640, 360))
    finder = _finder(cfg, board)
    rng = np.random.default_rng(1)
    found, errs = 0, []
    ss = np.arange(0.0, board.length_m, 0.10)
    for s in ss:
        pose = board.pose_at(float(s), rng.uniform(-0.015, 0.015), rng.uniform(-0.25, 0.25))
        track = finder.find(r.render(pose, Effects.real_like(int(s * 100))).image)
        if track.ok:
            found += 1
            errs.append(_near_error(board, pose, track))
    errs_a = np.array(errs)
    assert found >= 0.9 * len(ss)
    assert np.mean(errs_a < 0.015) >= 0.9
    assert errs_a.max() < 0.04


def test_no_lane_on_the_floor_beyond_the_board(cfg) -> None:
    """2026-12-20 sim: entering the first pink hairpin, the outer side line was read as
    the left side of a lane lying on the floor beyond the board's edge."""
    board = Board.load("pink_1", cfg.lane)
    r = Renderer(board, cfg.camera, (640, 360))
    for s in (0.746, 0.750, 0.752):
        pose = board.pose_at(s, -0.006, 0.087)
        track = _finder(cfg, board).find(r.render(pose, Effects.real_like(3)).image)
        if track.ok:
            assert _near_error(board, pose, track, 0.15) < 0.015


def test_live_pilot_drives_off_the_lines_on_the_white_board(cfg) -> None:
    from rc_autodrive.sim.livetest import LiveScenario, run_live
    board = Board.load("white_1", cfg.lane)
    # white_1's U-turns (10 cm middle line) are tighter than a 20 cm turning circle can
    # drive; this checks the pilot's logic with a car (and pilot) that can turn 7 cm
    from dataclasses import replace
    cfg = replace(cfg, simcar=replace(cfg.simcar, right_lock_radius_m=0.07))
    res = run_live(cfg, board, LiveScenario("start"), laps=0.25, max_s=20.0)
    assert res.off_board_at is None
    assert res.laps >= 0.25
    assert res.min_clear_m > -0.003


def test_corner_read_from_its_outer_line_alone(cfg) -> None:
    """2026-12-22 real runs: inside a 90-degree right corner only the outer side line shows,
    running across the view. Told the corner turns right, the finder puts the lane inside it."""
    img = np.full((360, 640, 3), 200, np.uint8)
    f = _finder(cfg, Board.load("board_1217", cfg.lane))
    from rc_autodrive.perception.live_lane import _model
    y = np.linspace(0.15, -0.15, 61)
    uv, _ = _model(cfg.camera, 640, 360).ground_to_pixel(np.stack([np.full(61, 0.15), y], axis=1))
    import cv2
    cv2.polylines(img, [uv.round().astype(np.int32)], False, (20, 20, 20), 2)
    assert not f.find(img).ok or f.find(img).reach_m < 0.10         # which way is not known
    track = f.find(img, turn=-1.0)
    assert track.ok and track.reach_m >= 0.10
    assert track.center[-1, 1] < track.center[0, 1]                 # goes right
    assert np.all(track.center[:, 0] < 0.15)                        # on the car's side of the line


def test_live_view_draws_driving_and_idle(cfg) -> None:
    from rc_autodrive.control.live_pilot import LivePilot
    from rc_autodrive.control.race import RaceSnapshot
    from rc_autodrive.models import Frame, Mode
    board = Board.load("board_1217", cfg.lane)
    img = Renderer(board, cfg.camera, (640, 360)).render(board.pose_at(0.2, 0.0, 0.0), Effects.real_like(3)).image
    now = [10.0]
    pilot = LivePilot(cfg, clock=lambda: now[0])
    assert pilot.draw(img).shape == (860, 1680, 3)                  # before the start
    for i in range(8):
        now[0] += 0.04
        pilot.decide(Frame(img, i, now[0]), RaceSnapshot(Mode.AUTO, 0.0, 45, 45))
    shown = pilot.draw(img)
    assert shown.shape == (860, 1680, 3)
    top = shown[:630, 1120:].astype(int)
    assert np.sum((top[..., 1] - top[..., 0] > 25) & (top[..., 1] - top[..., 2] > 25)) > 3000   # the green lane
