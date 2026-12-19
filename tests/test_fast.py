"""Milestone 13: the fast non-stop run on a board map."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from rc_autodrive.config import load_config
from rc_autodrive.control.fast import curvature, fit_to_map, racing_line
from rc_autodrive.sim.fastrun import fast_run
from rc_autodrive.world.board import Board
from rc_autodrive.world.mapping import BoardMap, apply, relative

ROOT = Path(__file__).resolve().parents[1]


def _square(side: float = 0.5, step: float = 0.005) -> np.ndarray:
    s = np.arange(0.0, side, step)
    z = np.zeros_like(s)
    return np.vstack([np.c_[s, z], np.c_[z + side, s], np.c_[side - s, z + side], np.c_[z, side - s]])


def _offsets(line: np.ndarray, middle: np.ndarray) -> np.ndarray:
    t = np.roll(middle, -2, 0) - np.roll(middle, 2, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    i = np.argmin(np.hypot(line[:, None, 0] - middle[None, :, 0], line[:, None, 1] - middle[None, :, 1]), 1)
    return ((line - middle[i]) * nrm[i]).sum(1)


def test_racing_line_stays_in_the_lane_and_widens_the_corners() -> None:
    sq = _square()
    hw = np.full(len(sq), 0.06)
    line = racing_line(sq, hw, margin=0.01)
    off = _offsets(line, sq)
    assert np.abs(off).max() <= 0.05 + 0.008
    # a sharp square corner becomes a turn the car can make (radius > 15 cm)
    assert np.abs(curvature(line, 8)).max() < 1 / 0.15


def test_room_past_the_lane_is_used_only_where_given() -> None:
    sq = _square()
    hw = np.full(len(sq), 0.06)
    room = np.stack([hw, hw], 1)
    room[:, 1] = 0.15                               # the board goes on to the right
    line = racing_line(sq, hw, margin=0.01, room=room, edge_margin=0.03)
    off = _offsets(line, sq)
    assert off.max() <= 0.05 + 0.008                # left: still the lane
    assert off.min() >= -0.12 - 0.008               # right: up to the board's edge


def test_fit_to_map_finds_a_known_offset_in_a_corner() -> None:
    a = np.linspace(0, math.pi / 2, 60)
    corner = np.vstack([np.c_[np.linspace(-0.2, 0, 40), np.zeros(40)],
                        np.c_[0.1 * np.sin(a), 0.1 - 0.1 * np.cos(a)],
                        np.c_[np.full(40, 0.1), np.linspace(0.1, 0.3, 40)]])
    off = np.array([0.01, -0.008, math.radians(3)])
    obs = apply(off, corner[30:110])
    fix, rms = fit_to_map(obs, corner, (0.05, 0.05, math.radians(15)))
    assert rms < 0.001
    assert np.abs(apply(fix, obs) - corner[30:110]).max() < 0.003


def test_fast_run_drives_the_first_corner() -> None:
    cfg = load_config(ROOT / "config.center.yaml")
    board = Board.load("board_1217", cfg.lane)
    start = board.pose_at(0.05)
    sp = np.array([start.x, start.y, start.yaw])
    # a perfect map, in the frame of the car at its start
    mid = apply(relative(sp, np.zeros(3)), board.middle)
    m = BoardMap("truth", mid, board.half_width.copy(), board.length_m, 0, 0.0)
    res, pilot = fast_run(cfg, board, m, laps=0.4, seed=0)
    assert res.off_board_at is None
    assert res.laps >= 0.39
    assert pilot.stats.fixes > 20 and not pilot.stats.fallback
