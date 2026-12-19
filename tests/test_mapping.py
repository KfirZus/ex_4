"""Milestone 12: recording the board (step matching, loop closure, the map file)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rc_autodrive.config import load_config
from rc_autodrive.control.primitives import Move
from rc_autodrive.perception.birdseye import view_for
from rc_autodrive.perception.candidates import find_candidates
from rc_autodrive.sim.render import Effects, Renderer
from rc_autodrive.world.board import Board
from rc_autodrive.world.mapping import (BoardMap, _smooth_closed, apply, arc_motion, compose,
                                        fit_curve, make_view, match, relative)

ROOT = Path(__file__).resolve().parents[1]


def test_pose_algebra_round_trips() -> None:
    a = np.array([0.3, -0.2, 0.7])
    b = np.array([0.05, 0.01, -0.2])
    assert np.allclose(relative(a, compose(a, b)), b)
    pts = np.array([[0.1, 0.0], [0.2, 0.05]])
    assert np.allclose(apply(compose(a, b), pts), apply(a, apply(b, pts)))


def test_arc_motion() -> None:
    assert np.allclose(arc_motion(Move(50, 30, 0.3, 0.10, 0.0)), [0.10, 0.0, 0.0])
    r = 0.2
    m = arc_motion(Move(50, 30, 0.3, r * math.pi / 2, 1 / r))      # a quarter circle left
    assert np.allclose(m, [r, r, math.pi / 2], atol=1e-9)


def test_fit_curve_finds_a_known_move() -> None:
    a = np.linspace(0, math.pi / 2, 40)
    corner = np.vstack([np.stack([np.linspace(0, 0.2, 40), np.zeros(40)], 1),
                        np.stack([0.2 + 0.05 * np.sin(a), 0.05 - 0.05 * np.cos(a)], 1),
                        np.stack([np.full(30, 0.25), np.linspace(0.06, 0.3, 30)], 1)])
    true = np.array([0.04, -0.03, math.radians(7)])
    late = apply(true, corner)
    fix, rms = fit_curve(late, corner)
    assert rms < 0.001
    assert np.allclose(apply(fix, late), corner, atol=0.002)


def test_matching_two_stops_reads_the_step(tmp_path) -> None:
    cfg = load_config(ROOT / "config.center.yaml")
    board = Board.load("board_1217", cfg.lane)
    r = Renderer(board, cfg.camera, (640, 360))
    p0, p1 = board.pose_at(0.30), board.pose_at(0.35, 0.003, math.radians(3))
    i0 = r.render(p0, Effects.real_like(1)).image
    i1 = r.render(p1, Effects.real_like(2)).image
    eye = view_for(cfg.camera, i0)
    v0 = make_view(eye, find_candidates(eye, i0))
    v1 = make_view(eye, find_candidates(eye, i1))
    true = relative(np.array([p0.x, p0.y, p0.yaw]), np.array([p1.x, p1.y, p1.yaw]))
    guess = true * np.array([0.85, 1.0, 0.5])
    est, rms, ov, seen_x = match(eye, v0, v1, guess)
    assert rms < 0.002 and ov > 0.5
    assert abs(est[1] - true[1]) < 0.003 and abs(est[2] - true[2]) < math.radians(1.5)
    if seen_x:
        assert abs(est[0] - true[0]) < 0.004


def test_map_file_round_trip(tmp_path) -> None:
    t = np.linspace(0, 2 * math.pi, 200, endpoint=False)
    pts = np.stack([0.3 * np.cos(t), 0.2 * np.sin(t)], 1)
    mid, hw = _smooth_closed(pts, np.full(len(pts), 0.06))
    m = BoardMap("oval", mid, hw, 1.6, 30, 0.01)
    path = m.save(tmp_path)
    back = BoardMap.load(path)
    assert back.name == "oval" and np.allclose(back.middle, mid, atol=1e-4)
    assert np.hypot(*(mid[0] - mid[-1])) < 0.01               # closed
