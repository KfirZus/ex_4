"""Milestone 5: the camera fit finds a camera from frames of a known board."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rc_autodrive.camera.fit import FitFrame, fit_camera, line_mask
from rc_autodrive.config import load_config
from rc_autodrive.sim.render import Effects, Renderer
from rc_autodrive.world.board import Board

CFG = load_config("config.center.yaml")
TRUE = replace(CFG.camera, height_m=0.034, pitch_deg=-3.0, hfov_deg=110.0)
SHOTS = [(0.03, 0.004, 2.0), (0.10, -0.006, -3.0), (1.3, 0.0, 0.0)]


@pytest.fixture(scope="module")
def fitted():
    board = Board.load("board_1217", CFG.lane)
    r = Renderer(board, TRUE, (640, 360))
    frames = [FitFrame(r.render(board.pose_at(s, l, math.radians(y)), Effects.real_like(k)).image,
                       s + 0.01) for k, (s, l, y) in enumerate(SHOTS)]
    start = replace(CFG.camera, height_m=0.042, pitch_deg=1.0, hfov_deg=96.0)
    return board, fit_camera(frames, board, start)


def test_fit_finds_height_tilt_and_field_of_view(fitted):
    _, res = fitted
    assert res.camera.height_m == pytest.approx(TRUE.height_m, abs=0.002)
    assert res.camera.pitch_deg == pytest.approx(TRUE.pitch_deg, abs=0.8)
    # the field of view is the weak one: lines ahead only fix it to about +-8 deg
    assert res.camera.hfov_deg == pytest.approx(TRUE.hfov_deg, abs=9.0)
    assert res.rms_px < 4.0 and res.inliers > 0.75


def test_fit_finds_where_the_car_stood(fitted):
    board, res = fitted
    for (s, l, y), p in zip(SHOTS, res.poses):
        true = board.pose_at(s, l, math.radians(y))
        assert math.hypot(p.x - true.x, p.y - true.y) < 0.025   # mostly along the lane
        assert abs(math.degrees(p.yaw - true.yaw)) < 1.5


def test_line_mask_finds_the_painted_lines():
    board = Board.load("board_1217", CFG.lane)
    out = Renderer(board, TRUE, (640, 360)).render(board.pose_at(0.05), Effects.real_like(3))
    from rc_autodrive.world.board import Label
    mask = line_mask(out.image) > 0
    lines = (out.labels == Label.MIDDLE) | (out.labels == Label.SIDE_LEFT) | (out.labels == Label.SIDE_RIGHT)
    near = lines.copy()
    near[:220] = False                       # the clear lower part of the picture
    assert mask[near].mean() > 0.7           # the lines are found ...
    bare = (out.labels == Label.BOARD)
    bare[:220] = False
    assert mask[bare].mean() < 0.02          # ... and bare board is not a line
