"""Milestones 6-11: the middle-line pipeline, from the camera picture to a planned move.

Perception runs on simulator pictures of the real board (board_1217), where the truth is
known: the board's middle line seen from the car's exact pose.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rc_autodrive.config import load_config
from rc_autodrive.control.primitives import CarModel
from rc_autodrive.control.stepper import StopAndGoPilot, _untangle, driving_line
from rc_autodrive.perception.birdseye import view_for
from rc_autodrive.perception.candidates import find_candidates
from rc_autodrive.perception.classify import (Cls, LaneFinder, Level, _clean_extension,
                                              _dist_to_polyline, _trim_curl)
from rc_autodrive.perception.fuse import fuse
from rc_autodrive.sim.render import Effects, Renderer
from rc_autodrive.sim.scenarios import Scenario, run, stop_and_go
from rc_autodrive.ui.driver_view import render_view
from rc_autodrive.world.board import Board

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def world():
    cfg = load_config(ROOT / "config.center.yaml")
    board = Board.load("board_1217", cfg.lane)
    return cfg, board, Renderer(board, cfg.camera, (640, 360))


def _look(world, s: float, left: float = 0.0, yaw_deg: float = 0.0, seed: int = 1):
    cfg, board, r = world
    pose = board.pose_at(s, left, math.radians(yaw_deg))
    image = r.render(pose, Effects.real_like(seed)).image
    eye = view_for(cfg.camera, image)
    cand = find_candidates(eye, image)
    est = LaneFinder(eye, cfg.lane).find(cand)
    truth = pose.to_car(board.middle)
    return eye, cand, est, truth


def _path_error(est, truth, upto: float = 0.15) -> float:
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(est.middle, axis=0).T))])
    near = est.middle[s <= upto]
    ahead = truth[(truth[:, 0] > 0.0) & (np.hypot(*truth.T) < 0.5)]
    return float(np.median(_dist_to_polyline(near, ahead)))


# -- bird's-eye grid --------------------------------------------------------------------
def test_birdseye_grid_round_trip(world) -> None:
    eye, *_ = _look(world, 0.2)
    xy = np.array([[0.10, 0.0], [0.20, 0.05], [0.30, -0.08]])
    assert np.allclose(eye.to_car(eye.to_grid(xy)), xy, atol=1e-9)


# -- candidates: the board and the line pieces on it ------------------------------------
def test_board_mask_holds_the_lane_and_lines_lie_on_it(world) -> None:
    eye, cand, _, truth = _look(world, 0.25)
    near = truth[(truth[:, 0] > 0.08) & (truth[:, 0] < 0.25) & (np.abs(truth[:, 1]) < 0.1)]
    rc = np.rint(eye.to_grid(near)).astype(int)
    assert cand.board[rc[:, 0], rc[:, 1]].mean() > 0.95
    assert cand.lines.sum() > 200
    assert (cand.lines & ~cand.board).sum() == 0


# -- three-class labels and the middle line ---------------------------------------------
@pytest.mark.parametrize("s,left,yaw", [(0.25, 0.0, 0.0), (0.30, 0.02, -10.0), (0.95, -0.02, 8.0)])
def test_middle_line_found_on_straights(world, s: float, left: float, yaw: float) -> None:
    _, _, est, truth = _look(world, s, left, yaw)
    assert est is not None and est.level >= Level.MIDDLE_ONLY
    assert abs(est.offset_m - left) < 0.01
    assert abs(math.degrees(est.heading_err_rad) - yaw) < 6
    assert _path_error(est, truth) < 0.008


def test_middle_line_followed_into_a_corner(world) -> None:
    _, _, est, truth = _look(world, 0.60)
    assert est is not None
    assert _path_error(est, truth, 0.20) < 0.01


def test_side_lines_never_labeled_middle(world) -> None:
    cfg, board, r = world
    for s, left, yaw in [(0.2, 0.0, 0.0), (0.4, 0.02, 10.0), (1.0, -0.02, -8.0)]:
        pose = board.pose_at(s, left, math.radians(yaw))
        out = r.render(pose, Effects.real_like(2))
        eye = view_for(cfg.camera, out.image)
        cand = find_candidates(eye, out.image)
        est = LaneFinder(eye, cfg.lane).find(cand)
        truth_lab = eye.warp_labels(out.labels)
        from rc_autodrive.world.board import Label
        said_mid = est.labels == Cls.MIDDLE
        is_side = np.isin(truth_lab, (Label.SIDE_LEFT, Label.SIDE_RIGHT))
        assert (said_mid & is_side).sum() <= 0.005 * max(said_mid.sum(), 1)


# -- fusion of the still frames ---------------------------------------------------------
def test_fusion_outvotes_one_bad_frame(world) -> None:
    cfg = world[0]
    _, cand, good, _ = _look(world, 0.25)
    _, _, bad, _ = _look(world, 0.25, 0.04, 20.0)
    f = fuse([good, bad, good], [cand] * 3, cfg.lane, cfg.stepper)
    assert f.est is good and f.level >= Level.MIDDLE_ONLY
    f2 = fuse([good, bad], [cand] * 2, cfg.lane, cfg.stepper)
    assert f2.level <= Level.WEAK
    assert fuse([None, None], [cand] * 2, cfg.lane, cfg.stepper).level == Level.NONE


# -- moves ------------------------------------------------------------------------------
def test_car_model_round_trips_curvature(world) -> None:
    car = CarModel(world[0].simcar)
    for k in (-5.0, -2.0, 0.0, 2.0, 4.0):
        assert car.curvature_of(car.steering_for(k)) == pytest.approx(k, abs=0.05)
    assert car.hold_for(0.10, car.go_throttle) > car.hold_for(0.05, car.go_throttle)


def test_driving_line_stays_in_the_lane_and_cuts_the_corner() -> None:
    a = np.linspace(0, np.pi / 2, 30)
    mid = np.vstack([np.stack([np.arange(0.06, 0.15, 0.005), np.zeros(18)], 1),
                     np.stack([0.15 + 0.05 * np.sin(a), -0.05 + 0.05 * np.cos(a)], 1),
                     np.stack([np.full(10, 0.2), -0.05 - np.arange(1, 11) * 0.01], 1)])
    line = driving_line(mid, 0.065, 0.025)
    assert _dist_to_polyline(line, mid).max() <= 0.040 + 1e-6
    # the corner (center 0.15, -0.05, radius 5 cm) is taken on the inside
    assert np.hypot(line[:, 0] - 0.15, line[:, 1] + 0.05).min() < 0.035


def test_remembered_line_moves_with_the_car(world) -> None:
    p = StopAndGoPilot(world[0], clock=lambda: 0.0)
    x = np.arange(0.06, 0.30, 0.01)
    p._mem = np.stack([x, np.zeros_like(x)], 1)
    p._mem_move = p.car.plan(0.10, 0.0)
    p._mem_move = replace(p._mem_move, curvature=0.0)
    pred = p._predicted()
    assert np.allclose(pred[:, 0], x - 0.10) and np.allclose(pred[:, 1], 0.0)


# -- driver view and a short drive ------------------------------------------------------
def test_driver_view_has_a_fixed_size(world) -> None:
    cfg, board, r = world
    p = StopAndGoPilot(cfg, clock=lambda: 0.0)
    img = r.render(board.pose_at(0.2)).image
    a = render_view(img, p.view, cfg)
    _, cand, est, _ = _look(world, 0.2)
    p.view.cand, p.view.est = cand, est
    b = render_view(img, p.view, cfg)
    assert a.shape == b.shape and a.shape[0] > 360


def test_stop_and_go_drives_the_first_straight(world) -> None:
    cfg, board, _ = world
    res = run(cfg, board, Scenario("short", 0.05, seconds=14), stop_and_go)
    assert res.off_board_at is None
    assert res.progress_m > 0.25
    assert res.max_offset_m < 0.02


# -- real-car findings 2026-12-19 ----------------------------------------------------
def test_followed_line_never_curls_into_a_loop() -> None:
    """Real run, frame 2675: after a corner the march went round a 5 cm circle (350 deg)."""
    k = 1 / 0.05
    s = np.arange(0, 0.40, 0.01)
    th = np.where(s < 0.10, 0.0, -(s - 0.10) * k)
    x = np.cumsum(np.cos(th)) * 0.01
    y = np.cumsum(np.sin(th)) * 0.01
    pts, hd = _trim_curl(np.stack([x, y], 1), th, 0.06)
    assert math.degrees(abs(hd[-1] - hd[0])) <= 150
    assert len(pts) < len(s)
    # a normal 90 deg board corner is kept whole
    th2 = np.clip(-(s - 0.10) * k, -math.pi / 2, 0.0)
    p2 = np.stack([np.cumsum(np.cos(th2)) * 0.01, np.cumsum(np.sin(th2)) * 0.01], 1)
    assert len(_trim_curl(p2, th2, 0.06)[0]) == len(s)


def test_side_line_shifted_into_a_sharp_corner_is_cut_where_it_folds() -> None:
    """An L-shaped side line shifted 6 cm toward its inside folds back over itself."""
    a = np.stack([np.arange(0, 0.20, 0.01), np.zeros(20)], 1)          # along +x
    b = np.stack([np.full(20, 0.20), -np.arange(0, 0.20, 0.01)], 1)    # then -y (right)
    line = np.vstack([a, b])
    hd = np.concatenate([np.zeros(20), np.full(20, -math.pi / 2)])
    nrm = np.stack([-np.sin(hd), np.cos(hd)], 1)
    shifted = line - 0.06 * nrm                                          # toward the inside
    mid = shifted[:5]
    rest, _ = _clean_extension(mid, 0.0, shifted[5:], hd[5:], 0.06)
    seg = np.diff(rest, axis=0)
    along = seg[:, 0] * np.cos(hd[6:6 + len(seg)]) + seg[:, 1] * np.sin(hd[6:6 + len(seg)])
    assert np.all(along > 0)                                             # no backward piece


def _right_corner() -> np.ndarray:
    a = np.linspace(0, np.pi / 2, 30)
    return np.vstack([np.stack([np.arange(0.06, 0.15, 0.005), np.zeros(18)], 1),
                      np.stack([0.15 + 0.05 * np.sin(a), -0.05 + 0.05 * np.cos(a)], 1),
                      np.stack([np.full(10, 0.2), -0.05 - np.arange(1, 11) * 0.01], 1)])


def test_driving_line_may_stay_on_the_inside_before_a_corner() -> None:
    """Real run 2026-12-19: on the inside of the first right corner the car was steered
    back out to the middle and then could not make the turn."""
    mid = _right_corner() + np.array([0.0, 0.07])   # the car 7 cm right of the middle
    plain = driving_line(mid, 0.065, 0.025)
    wide = driving_line(mid, 0.065, 0.025, inside=0.03)
    # it keeps further to the inside (right, -y) up to the corner instead of pulling out
    assert wide[:12, 1].mean() < plain[:12, 1].mean() - 0.01
    assert _dist_to_polyline(wide, mid).max() <= 0.065 + 0.03 + 1e-6
    # on a straight nothing changes
    straight = np.stack([np.arange(0.06, 0.40, 0.01), np.zeros(34)], 1)
    assert np.allclose(driving_line(straight, 0.065, 0.025, inside=0.03),
                       driving_line(straight, 0.065, 0.025))


def test_untangle_drops_points_that_step_back() -> None:
    p = np.array([[0.10, 0.05], [0.15, 0.04], [0.20, 0.034], [0.185, 0.044], [0.189, 0.03],
                  [0.188, 0.0], [0.186, -0.04]])
    u = _untangle(p)
    seg = np.diff(u, axis=0)
    cos = (seg[1:] * seg[:-1]).sum(1) / np.hypot(*seg[1:].T) / np.hypot(*seg[:-1].T)
    assert np.all(cos > -0.5)                       # no reversals left
    assert np.allclose(u[-1], p[-1])                # the turn after the zigzag is kept
    # a sharp but real 90 deg turn is kept whole
    turn = np.array([[0.0, 0.0], [0.01, 0.0], [0.02, 0.0], [0.02, -0.01], [0.02, -0.02]])
    assert len(_untangle(turn)) == len(turn)


def test_driving_line_never_widens_on_the_outside_of_a_bend() -> None:
    """Sim 'dim light' (S-bend): the allowance once let the car hug the outside of a left
    bend and leave the board. Only a car already on the inside keeps its place."""
    mid = _right_corner() + np.array([0.0, -0.07])  # the car 7 cm LEFT of the middle (outside)
    assert np.allclose(driving_line(mid, 0.065, 0.025, inside=0.03),
                       driving_line(mid, 0.065, 0.025))
