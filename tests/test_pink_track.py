"""The pink board (tracks/pink_1): long dashes, shiny silver tape, a road sign."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from rc_autodrive.config import load_config
from rc_autodrive.perception.lane import CenterLineDetector, to_ground
from rc_autodrive.sim.camera import FpvCamera
from rc_autodrive.sim.track import Track

PAPER = Path(__file__).resolve().parents[1] / "config.paper.yaml"


def _setup():
    cfg = load_config(str(PAPER))
    sim = replace(cfg.sim, track="pink_1")
    track = Track.build(sim)
    cam = FpvCamera(cfg.camera, sim, cfg.timing.processing_size)
    return cfg, track, cam


def _line_offset(cfg, track, geo, x, y, yaw) -> float:
    """Distance of the detected near point from the true center line, meters."""
    w, h = cfg.timing.processing_size
    f, left = to_ground(np.array([geo.near]), cfg.camera, w, h)[0]
    c, s = math.cos(yaw), math.sin(yaw)
    _, off = track.nearest(x + c * f - s * left, y + s * f + c * left)
    return abs(off)


def test_long_dashes_blurred_together_still_count_as_dashes() -> None:
    """Pink dashes are 3.6 cm with 1.3-2 cm gaps: 10-20 cm ahead two of them blur
    into one 'long' blob. Leaving the top-left U the car saw two dashes ahead and
    still dropped the line, as if it were a solid side line."""
    cfg, track, cam = _setup()
    x, y = track.center[304]
    yaw = float(track.heading[304])
    geo = CenterLineDetector(cfg.pilot, cfg.camera).detect(cam.render(track, x, y, yaw), 0.2)
    assert geo.found
    assert _line_offset(cfg, track, geo, x, y, yaw) < 0.015
    off = replace(cfg, pilot=replace(cfg.pilot, dash_gap_rows=0))
    assert not CenterLineDetector(off.pilot, off.camera).detect(cam.render(track, x, y, yaw), 0.2).found


def test_center_line_found_along_the_pink_lap() -> None:
    cfg, track, cam = _setup()
    det = CenterLineDetector(cfg.pilot, cfg.camera)
    found = wrong = n = 0
    for i in range(0, len(track.center), 8):
        x, y = track.center[i]
        yaw = float(track.heading[i])
        geo = det.detect(cam.render(track, x, y, yaw), 0.2)
        n += 1
        if geo.found:
            found += 1
            wrong += _line_offset(cfg, track, geo, x, y, yaw) > 0.02
    assert found >= 0.85 * n          # 92 %; 77 % without the dash split (dash_gap_rows: 0)
    assert wrong == 0


def test_road_sign_is_never_the_center_line_or_a_side_line() -> None:
    """The camel sign (a red triangle, black outline and post) beside the top-left U."""
    cfg, track, cam = _setup()
    sign = np.array([0.09, 0.60])
    w, h = cfg.timing.processing_size
    near_sign = 0
    for i in range(0, len(track.center), 4):
        x, y = track.center[i]
        if np.hypot(x - sign[0], y - sign[1]) > 0.35:
            continue
        for turn in (-0.6, 0.0, 0.6):
            yaw = float(track.heading[i]) + turn
            det = CenterLineDetector(cfg.pilot, cfg.camera)
            geo = det.detect(cam.render(track, x, y, yaw), 0.2)
            c, s = math.cos(yaw), math.sin(yaw)
            lines = det.edge_lines(cfg.pilot.pursuit_max_fit_m)
            if geo.found:
                lines.append(to_ground(geo.points, cfg.camera, w, h))
            for g in lines:
                wx = x + c * g[:, 0] - s * g[:, 1]
                wy = y + s * g[:, 0] + c * g[:, 1]
                on = (wx < 0.17) & (wy > 0.535) & (wy < 0.65)   # the sign, short of the outer line
                assert on.mean() < 0.3, (i, turn)
            near_sign += 1
    assert near_sign > 20
