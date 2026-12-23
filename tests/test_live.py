"""The live fast run: strict lane finding on white and pink boards, and the live pilot."""

from __future__ import annotations

import math
from dataclasses import replace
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


@pytest.mark.parametrize("ahead", [0.22, 0.18, 0.12])
def test_board_edge_ahead_at_a_right_corner(cfg, ahead: float) -> None:
    """2026-12-22 real runs: the last corner was seen too late to turn at speed. The board's
    edge ahead, and the side the board goes on to, must show well before the corner."""
    board = Board.load("board_1217", cfg.lane)
    r = Renderer(board, cfg.camera, (640, 360))
    f = _finder(cfg, board)
    dist = []
    for s in (2.48 - ahead, 2.50 - ahead):
        f.find(r.render(board.pose_at(s, 0.0, 0.0), Effects.real_like(5)).image)
        e = f.edge_ahead()
        assert e is not None and e[1] == -1.0 and e[2] >= 55.0 and e[0] < 0.45
        dist.append(e[0])
    assert 0.005 < dist[0] - dist[1] < 0.045         # 2 cm further on: about 2 cm closer


def _painted(cfg, paint) -> np.ndarray:
    """A camera picture of flat ground colored by ``paint(x ahead, y left) -> BGR``."""
    from rc_autodrive.perception.live_lane import _model
    w, h = 1280, 720
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    xy, ok = _model(cfg.camera, w, h).pixel_to_ground(np.stack([u.ravel(), v.ravel()], axis=1))
    img = np.full((w * h, 3), 70.0)
    img[ok] = paint(xy[ok, 0], xy[ok, 1])
    noise = np.random.default_rng(3).normal(0.0, 1.5, img.shape)
    return np.clip(img + noise, 0, 255).reshape(h, w, 3).astype(np.uint8)


def _edge_of(cfg, img: np.ndarray):
    f = LiveLaneFinder(cfg.camera, cfg.lane)
    f.find(img)
    return f._mask_edge(f.last_sample), f.edge_ahead()


@pytest.mark.parametrize("dist", [0.36, 0.32, 0.28])
def test_board_edge_in_dark_light(cfg, dist: float) -> None:
    """2026-12-22 23:01 run, last corner: floor on the left as bright as the paper, so the board
    mask leaks out over it and shows no edge. The front of the paper ahead must still show."""
    def paint(x, y):
        c = np.tile([124.0, 131.0, 142.0], (len(x), 1))                    # paper
        c[(y > 0.08) | (x > dist + 0.25)] = [118.0, 128.0, 140.0]          # floor, nearly the same
        ahead = np.clip((x - dist) / 0.02, 0.0, 1.0)[:, None] * np.clip((0.10 - y) / 0.04, 0.0, 1.0)[:, None]
        c += ahead * (np.array([98.0, 116.0, 133.0]) - c)                  # floor ahead: a little darker
        line = ((np.abs(y - 0.055) < 0.0015) & (x < dist - 0.05)) | (
            (np.abs(x - dist + 0.05) < 0.0015) & (y < 0.055))              # the outer line, round the corner
        c[line] = 60.0
        return c
    mask, edge = _edge_of(cfg, _painted(cfg, paint))
    assert mask is None or mask[1] == 0.0 or mask[2] < 55.0 or mask[0] > dist + 0.05    # as on the real run
    assert edge is not None and abs(edge[0] - dist) < 0.03 and edge[1] == -1.0 and edge[2] >= 55.0


@pytest.mark.parametrize("shadow", [False, True])
def test_shadow_on_the_board_is_no_edge(cfg, shadow: bool) -> None:
    """2026-12-22 22:41 run: a shadow across the board was taken for its edge, and the car
    turned. The lane's lines run on into a shadow; at the real edge they turn before it."""
    def paint(x, y):
        c = np.tile([175.0, 180.0, 182.0], (len(x), 1))
        c[x > 0.29] = [60.0, 85.0, 95.0]
        side = (np.abs(np.abs(y) - 0.055) < 0.0015) & (x < (0.29 if shadow else 0.24))
        across = (np.abs(x - 0.24) < 0.0015) & (y < 0.055)
        c[side if shadow else side | across] = 40.0
        return c
    _, edge = _edge_of(cfg, _painted(cfg, paint))
    assert (edge is None) if shadow else (edge is not None and abs(edge[0] - 0.29) < 0.03)


def test_corner_side_setting(cfg) -> None:
    """The board's corners all turn one way: the other side, misread, never starts a turn."""
    from rc_autodrive.control.live_pilot import LivePilot
    for want, seen, out in (("right", 1.0, 0.0), ("right", -1.0, -1.0), ("both", 1.0, 1.0)):
        p = LivePilot(replace(cfg, live=replace(cfg.live, corner_side=want)), clock=lambda: 0.0)
        p.finder.edge_ahead = lambda: (0.30, seen, 85.0)
        for i in range(4):
            e = p._edge_rest(i * 0.04, 0.0)
        assert e is not None and e[1] == out
    with pytest.raises(Exception, match="corner_side"):
        from rc_autodrive.config import _validate_live
        _validate_live(replace(cfg.live, corner_side="up"))


def test_last_corner_at_top_speed(cfg) -> None:
    """The last corner of the 12-17 board, driven up to at top speed: slow down, turn, stay on."""
    from rc_autodrive.control.live_pilot import Phase
    from rc_autodrive.sim.livetest import LiveScenario, run_live
    cfg = replace(cfg, live=replace(cfg.live, speed_max_mps=0.15, speed_min_mps=0.07))   # not the tuned ones
    res = run_live(cfg, Board.load("board_1217", cfg.lane),
                   LiveScenario("last corner", start_s=2.10, car={"right_lock_radius_m": 0.145}),
                   laps=0.25, max_s=20.0)
    assert res.off_board_at is None and res.laps >= 0.25
    turn = [t for t in res.trace if t[6] == Phase.CORNER]
    assert turn and max(t[4] for t in res.trace) > 0.12        # it was driving fast ...
    assert turn[-1][4] < 0.09                                  # ... and slow in the corner
