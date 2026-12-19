"""Milestone 1: the board model is exact ground truth for the three classes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rc_autodrive.camera.model import CameraModel
from rc_autodrive.config import CameraConfig, ConfigError, LaneConfig
from rc_autodrive.world.board import STEP_M, Board, Label

LANE = LaneConfig(half_width_m=0.054, line_width_m=0.004, dash_m=0.017, gap_m=0.021)


@pytest.fixture(scope="module")
def board() -> Board:
    return Board.load("center_test")


def straight_board() -> Board:
    pts = np.array([[0.1, 0.35], [0.4, 0.35], [0.7, 0.35], [0.9, 0.35]])
    return Board("straight", (1.0, 0.7), pts, LANE, closed=False)


def test_loads_with_its_own_lane(board: Board) -> None:
    assert board.lane.half_width_m == pytest.approx(0.054)
    assert board.closed and board.size_m == (1.0, 0.7)
    # rounded rectangle 0.70 x 0.40 m with r = 0.12 m corners
    expected = 2 * (0.70 + 0.40) - 8 * 0.12 + 2 * math.pi * 0.12
    assert board.length_m == pytest.approx(expected, rel=0.02)


def test_sides_parallel_at_2w(board: Board) -> None:
    gap = np.linalg.norm(board.side_left - board.side_right, axis=1)
    assert gap == pytest.approx(np.full(len(gap), 0.108), abs=1e-9)
    # every side point is w from the middle line (bends here are r 12 cm > w)
    for side in (board.side_left, board.side_right):
        _, off = board.nearest(side[::25])
        assert np.abs(np.abs(off) - 0.054).max() < 1.5e-3


def test_left_side_is_left_of_driving_direction(board: Board) -> None:
    _, off_l = board.nearest(board.side_left[::50])
    _, off_r = board.nearest(board.side_right[::50])
    assert (off_l > 0).all() and (off_r < 0).all()
    # counter-clockwise loop: the left side line is the inner one
    center = np.array([0.5, 0.35])
    assert (np.linalg.norm(board.side_left - center, axis=1).mean()
            < np.linalg.norm(board.side_right - center, axis=1).mean())


def test_dash_lengths_and_gaps(board: Board) -> None:
    dashes = board.dashes()
    lengths = np.array([len(d) * STEP_M for d in dashes])     # points x 2 mm
    assert len(dashes) == pytest.approx(board.length_m / 0.038, abs=1.5)
    assert np.median(lengths) == pytest.approx(0.017, abs=0.0025)
    starts = np.array([d[0] for d in dashes])
    pitch = np.linalg.norm(np.diff(starts, axis=0), axis=1)
    assert np.median(pitch) == pytest.approx(0.038, abs=0.0025)
    assert board.dash_mask.mean() == pytest.approx(0.017 / 0.038, abs=0.03)   # 2 mm sampling


def test_curvature_sign_and_size(board: Board) -> None:
    # counter-clockwise: turning left, at most about 1 / 0.12 m in the corners
    assert board.curvature.max() == pytest.approx(1 / 0.12, rel=0.25)
    assert np.median(board.curvature) > -0.5


def test_label_map_classes() -> None:
    b = straight_board()
    lm = b.label_map()
    dash_mid = b.dashes()[3]
    dash_mid = dash_mid[len(dash_mid) // 2]
    gap_mid = dash_mid + np.array([0.019, 0.0])       # half a period further = gap center
    pts = np.array([
        dash_mid,                                      # on a dash
        dash_mid + [0.0, 0.054],                       # left side line (driving +x)
        dash_mid + [0.0, -0.054],                      # right side line
        dash_mid + [0.0, 0.027],                       # bare board inside the lane
        dash_mid + [0.0, 0.20],                        # bare board outside the lane
        gap_mid,                                       # between two dashes
        [-0.05, 0.35],                                 # floor left of the board
        [0.5, 0.75],                                   # floor above the board
    ])
    assert list(lm.at(pts)) == [Label.MIDDLE, Label.SIDE_LEFT, Label.SIDE_RIGHT, Label.BOARD,
                                Label.BOARD, Label.BOARD, Label.OFF_BOARD, Label.OFF_BOARD]


def test_label_line_width() -> None:
    b = straight_board()
    lm = b.label_map()
    x = 0.5
    ys = np.arange(0.35 + 0.054 - 0.006, 0.35 + 0.054 + 0.006, 0.0005)
    labels = lm.at(np.stack([np.full(len(ys), x), ys], axis=1))
    width = (labels == Label.SIDE_LEFT).sum() * 0.0005
    assert width == pytest.approx(0.004, abs=0.0015)


def test_pose_and_nearest(board: Board) -> None:
    pose = board.pose_at(0.30, left_m=0.02)
    idx, off = board.nearest(np.array([[pose.x, pose.y]]))
    assert off[0] == pytest.approx(0.02, abs=1e-3)
    assert board.s[idx[0]] == pytest.approx(0.30, abs=0.005)
    assert board.pose_at(board.length_m + 0.30).x == pytest.approx(board.pose_at(0.30).x)


def test_side_line_off_the_board_is_rejected() -> None:
    pts = np.array([[0.1, 0.03], [0.5, 0.03], [0.9, 0.03]])   # right side 5.4 cm lower: off
    with pytest.raises(ConfigError):
        Board("bad", (1.0, 0.7), pts, LANE, closed=False)
    with pytest.raises(ConfigError):
        Board("few", (1.0, 0.7), np.array([[0.5, 0.35]]), LANE, closed=False)


def test_unknown_board_key_rejected(tmp_path: Path) -> None:
    path = tmp_path / "board.yaml"
    path.write_text("size_m: [1, 0.7]\nmidle_m: [[0.2, 0.3]]\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="midle_m"):
        Board.load(path)


def test_camera_sees_the_lane_where_expected(board: Board) -> None:
    """At a pose on the middle line, the middle line ahead appears at the image's center
    column, the left side line to its left and the right one to its right."""
    cam = CameraModel(CameraConfig(model="pinhole", height_m=0.03, pitch_deg=0.0, hfov_deg=100.0))
    pose = board.pose_at(0.20)                         # on the first straight
    ahead = pose.to_car(board.middle)
    on_straight = (ahead[:, 0] > 0.05) & (ahead[:, 0] < 0.20) & (np.abs(ahead[:, 1]) < 0.1)
    uv, seen = cam.ground_to_pixel(ahead[on_straight])
    assert seen.all() and np.abs(uv[:, 0] - cam.cx).max() < 1.0
    for side, sign in ((board.side_left, -1), (board.side_right, 1)):
        pts = pose.to_car(side)
        keep = (pts[:, 0] > 0.05) & (pts[:, 0] < 0.20) & (np.abs(pts[:, 1]) < 0.1)
        uv, seen = cam.ground_to_pixel(pts[keep])
        assert seen.all() and (np.sign(uv[:, 0] - cam.cx) == sign).all()


def test_side_spacing_can_vary_along_the_board() -> None:
    """The 12-17 board's side lines are 10.8-14 cm apart depending on where you are."""
    pts = np.array([[0.1, 0.35], [0.4, 0.35], [0.7, 0.35], [0.9, 0.35]])
    b = Board("wide", (1.0, 0.7), pts, LANE, closed=False,
              half_width_profile=np.array([[0.0, 0.054], [1.0, 0.07]]))
    gap = np.linalg.norm(b.side_left - b.side_right, axis=1)
    assert gap[0] == pytest.approx(0.108) and gap[-1] == pytest.approx(0.14)
    assert (np.diff(gap) >= -1e-12).all()
    lm = b.label_map()
    end = b.middle[-10]
    assert lm.at(np.array([end + [0, 0.07]]))[0] == Label.SIDE_LEFT


def test_real_board_1217_from_the_photo() -> None:
    """The 12-17 board traced from Kfir's photo: a clockwise loop starting at the bottom
    of the long left straight; 70 x 100 cm, side lines 11-14 cm apart (measured)."""
    b = Board.load("board_1217")
    assert b.closed and 2.4 < b.length_m < 2.8
    start = b.pose_at(0.0)
    assert start.x < 0.2 and start.y < 0.3                    # bottom-left
    assert abs(start.yaw - math.pi / 2) < math.radians(10)     # driving up the left straight
    total = math.degrees(float(np.sum(b.curvature * np.gradient(b.s))))
    assert total == pytest.approx(-360, abs=5)                 # one clockwise loop
    gap = 2 * b.half_width
    assert gap.min() == pytest.approx(0.11, abs=0.003) and gap.max() == pytest.approx(0.14, abs=0.003)
    assert b.size_m == pytest.approx((0.7, 1.0))
