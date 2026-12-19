"""Milestone 2: the renderer draws the camera's view with exact ground-truth labels."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from rc_autodrive.config import load_config
from rc_autodrive.sim.render import SKY, Effects, Glare, Renderer, label_preview
from rc_autodrive.world.board import Board, Label

ROOT = Path(__file__).resolve().parents[1]
LINES = (Label.MIDDLE, Label.SIDE_LEFT, Label.SIDE_RIGHT)


@pytest.fixture(scope="module")
def setup() -> tuple[Board, Renderer]:
    cfg = load_config(ROOT / "config.center.yaml")
    board = Board.load("center_test_1217", cfg.lane)
    return board, Renderer(board, cfg.camera, (640, 360))


def test_lines_are_dark_exactly_where_labeled(setup: tuple[Board, Renderer]) -> None:
    board, r = setup
    out = r.render(board.pose_at(0.30, 0.01, 0.05))
    gray = cv2.cvtColor(out.image, cv2.COLOR_BGR2GRAY)
    near = np.zeros_like(gray, bool)
    near[int(r.camera.horizon_v()) + 60:] = True              # where lines are 3+ px wide
    on_board = near & np.isin(out.labels, (Label.BOARD, *LINES))
    dark = on_board & (gray < 128)
    line = on_board & np.isin(out.labels, LINES)
    iou = (dark & line).sum() / max(1, (dark | line).sum())
    assert line.sum() > 500 and iou > 0.9


def test_all_three_classes_and_sky_present(setup: tuple[Board, Renderer]) -> None:
    board, r = setup
    out = r.render(board.pose_at(0.30))
    present = set(np.unique(out.labels))
    assert {Label.MIDDLE, Label.SIDE_LEFT, Label.SIDE_RIGHT, Label.BOARD, Label.OFF_BOARD, SKY} <= present
    horizon = int(r.camera.horizon_v())
    assert (out.labels[: horizon - 2] == SKY).all()
    assert not (out.labels[horizon + 2:] == SKY).any()


def test_left_side_left_of_middle_left_of_right(setup: tuple[Board, Renderer]) -> None:
    board, r = setup
    out = r.render(board.pose_at(0.30))
    row = out.labels[-40]
    cols = {lab: np.flatnonzero(row == lab).mean() for lab in LINES if (row == lab).any()}
    assert cols[Label.SIDE_LEFT] < cols[Label.SIDE_RIGHT]
    if Label.MIDDLE in cols:
        assert cols[Label.SIDE_LEFT] < cols[Label.MIDDLE] < cols[Label.SIDE_RIGHT]


def test_floor_grout_is_dark_but_off_board(setup: tuple[Board, Renderer]) -> None:
    """The tile grout around the board must look like lines and be labeled off-board:
    that is the trap perception has to handle."""
    board, r = setup
    pose = board.pose_at(0.30)
    looking_out = type(pose)(pose.x, pose.y, pose.yaw - np.pi / 2)   # turned toward the edge
    out = r.render(looking_out)
    gray = cv2.cvtColor(out.image, cv2.COLOR_BGR2GRAY)
    off = out.labels == Label.OFF_BOARD
    assert off.sum() > 1000
    assert (gray[off] < 130).sum() > 50                        # grout lines are there


def test_same_seed_same_image(setup: tuple[Board, Renderer]) -> None:
    board, r = setup
    pose = board.pose_at(0.5, -0.01, -0.05)
    a = r.render(pose, Effects.real_like(seed=3)).image
    b = r.render(pose, Effects.real_like(seed=3)).image
    c = r.render(pose, Effects.real_like(seed=4)).image
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_dim_room_and_glare(setup: tuple[Board, Renderer]) -> None:
    board, r = setup
    pose = board.pose_at(0.30)
    clean = r.render(pose)
    dim = r.render(pose, Effects(gain=0.45))
    board_px = clean.labels == Label.BOARD
    assert np.median(dim.image[board_px]) < 0.5 * np.median(clean.image[board_px]) + 2
    glare = r.render(pose, Effects(glare=(Glare((0.5, 0.6), (0.2, 0.1)),)))
    assert glare.glare.any()
    gray = cv2.cvtColor(glare.image, cv2.COLOR_BGR2GRAY)
    assert gray[glare.glare].min() > 200                       # washed out: no dark line left
    assert np.array_equal(glare.labels, clean.labels)          # glare never changes the truth


def test_speed(setup: tuple[Board, Renderer]) -> None:
    board, r = setup
    pose = board.pose_at(0.3)
    fx = Effects.real_like()
    r.render(pose, fx)
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        r.render(pose, fx)
        times.append(time.perf_counter() - t0)
    assert np.median(times) < 0.030


def test_label_preview_colors(setup: tuple[Board, Renderer]) -> None:
    board, r = setup
    out = r.render(board.pose_at(0.30))
    img = label_preview(out.labels)
    assert img.shape == out.image.shape
    assert tuple(img[out.labels == Label.MIDDLE][0]) == (60, 200, 60)
