"""Sliders, light reading and the turn measured from the video (live window, 2026-12-25)."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from rc_autodrive.camera.model import CameraModel
from rc_autodrive.config import _validate_live, load_config
from rc_autodrive.control.live_pilot import LivePilot, Phase
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.models import Frame, Mode
from rc_autodrive.perception.live_lane import LaneTrack
from rc_autodrive.perception.yaw_meter import YawMeter
from rc_autodrive.telemetry.light import LightMeter
from rc_autodrive.telemetry.tuning import SLIDERS, TuningPanel
from rc_autodrive.world.pose import Pose

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    return load_config(ROOT / "config.live.yaml")


def _drag(p: TuningPanel, key: str, share: float) -> None:
    x, y, w = p.bars[key]
    p.on_mouse(cv2.EVENT_LBUTTONDOWN, x + w // 2, y, cv2.EVENT_FLAG_LBUTTON)
    p.on_mouse(cv2.EVENT_MOUSEMOVE, int(x + share * w), y + 60, cv2.EVENT_FLAG_LBUTTON)
    p.on_mouse(cv2.EVENT_LBUTTONUP, int(x + share * w), y + 60, 0)


def test_every_slider_position_is_a_valid_setting(cfg) -> None:
    for s in SLIDERS:
        for share in (-0.5, 0.0, 0.3, 0.7, 1.0, 1.5):
            p = TuningPanel(cfg, (760, 740, 904))
            _drag(p, s.key, share)
            new = p.take()
            if new is not None:
                c = TuningPanel.apply(cfg, new)
                _validate_live(c.live)
                assert c.lane.half_width_min_m <= c.lane.half_width_max_m
            assert p.take() is None                  # each change is handed over once


def test_lowest_speed_never_above_top_speed(cfg) -> None:
    p = TuningPanel(cfg, (760, 740, 904))
    _drag(p, "speed_max_mps", 0.0)
    assert p.values["speed_max_mps"] == p.values["speed_min_mps"] == 0.08
    _drag(p, "speed_min_mps", 1.0)
    assert p.values["speed_max_mps"] == p.values["speed_min_mps"] == 0.20


def test_mouse_elsewhere_or_without_button_changes_nothing(cfg) -> None:
    p = TuningPanel(cfg, (760, 740, 904))
    p.on_mouse(cv2.EVENT_LBUTTONDOWN, 300, 300, cv2.EVENT_FLAG_LBUTTON)
    p.on_mouse(cv2.EVENT_MOUSEMOVE, 900, 758, cv2.EVENT_FLAG_LBUTTON)
    x, y, _ = p.bars["speed_max_mps"]
    p.on_mouse(cv2.EVENT_MOUSEMOVE, x, y, 0)
    assert p.take() is None and p.summary() == ""


def test_pilot_uses_the_sliders_from_the_next_frame(cfg) -> None:
    p = LivePilot(cfg, clock=lambda: 0.0)
    img = np.full((360, 640, 3), 180, np.uint8)
    for key, share in (("speed_max_mps", 1.0), ("line_contrast", 0.0), ("corner_side", 0.0), ("half_width_min_m", 0.0)):
        _drag(p.tuning, key, share)
    assert p.lc.speed_max_mps == cfg.live.speed_max_mps
    p.decide(Frame(img, 7, 0.0), RaceSnapshot(Mode.WAITING, 0.0, 45, 45))
    assert (p.lc.speed_max_mps, p.lc.line_contrast, p.lc.corner_side) == (0.25, 0.06, "left")
    assert p.finder.contrast == 0.06 and p.finder.w_min == 0.035 and p.finder._start_widths.min() <= 0.0351
    assert "speed_max_mps: 0.25" in p.settings_report() and "7 corner_side left" in p.settings_report()
    assert p.draw(img).shape == (860, 1680, 3)


def _board(paper: float, line: float) -> np.ndarray:
    img = np.full((720, 1280, 3), paper, np.float32)
    img[:, 400:412] = img[:, 800:812] = line
    return img.astype(np.uint8)


@pytest.mark.parametrize("paper, line, well", [(170, 30, True), (170, 120, False), (70, 10, False), (253, 40, False)])
def test_light_reading(paper: float, line: float, well: bool) -> None:
    m = LightMeter()
    m.update(_board(paper, line))
    assert abs(m.paper - paper) < 3 and m.verdict[1] is well


def _room(cfg, yaw: float) -> np.ndarray:
    """A far room seen by the camera when it is turned by ``yaw`` (rad, + = left)."""
    m = CameraModel(replace(cfg.camera, width_px=1280, height_px=720))
    wall = cv2.GaussianBlur(np.random.default_rng(1).integers(0, 255, (400, 2400), np.uint8), (0, 0), 6)
    wall = cv2.normalize(wall, None, 0, 255, cv2.NORM_MINMAX)
    u, v = np.meshgrid(np.arange(1280) + 0.5, np.arange(720) + 0.5)
    r = m.camera_to_car_dir(m.pixel_rays(np.stack([u.ravel(), v.ravel()], axis=1)))
    az = np.arctan2(r[:, 1], r[:, 0]) + yaw
    el = np.arctan2(r[:, 2], np.hypot(r[:, 0], r[:, 1]))
    x = (1200 - np.degrees(az) * 8).reshape(720, 1280).astype(np.float32)
    y = (200 - np.degrees(el) * 8).reshape(720, 1280).astype(np.float32)
    return cv2.cvtColor(cv2.remap(wall, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), cv2.COLOR_GRAY2BGR)


def test_turn_measured_from_the_video(cfg) -> None:
    y = YawMeter(cfg.camera)
    y.start()
    for i in range(16):                                       # 50 deg/s to the right
        y.update(_room(cfg, -math.radians(2.0 * i)), i * 0.04)
    assert y.ok and math.degrees(y.turned) == pytest.approx(-30.0, abs=1.5)
    assert math.degrees(y.rate) == pytest.approx(-50.0, abs=4.0)
    y.start()
    for i in range(6):                                        # a room with nothing to follow
        y.update(np.full((720, 1280, 3), 120, np.uint8), i * 0.04)
    assert not y.ok


@pytest.mark.parametrize("turned, seen, phase", [(40.0, False, Phase.CORNER), (100.0, False, Phase.BLIND),
                                                 (30.0, True, Phase.DRIVE)])
def test_corner_goes_by_the_measured_turn(cfg, turned: float, seen: bool, phase: int) -> None:
    """2026-12-25: the car turned 180-220 degrees at a 90-degree corner. With the turn seen in
    the video it stops at the latest when far too much is on its way."""
    p = LivePilot(cfg, clock=lambda: 0.0)
    p.phase, p._corner_sign, p._good_run = Phase.CORNER, -1.0, 5
    p.yaw_meter.turned = -math.radians(turned)
    p.yaw_meter._steps.extend((i * 0.04, -math.radians(2.0)) for i in range(20))
    c = np.stack([np.arange(6) * 0.01, np.zeros(6)], axis=1)
    track = LaneTrack(c, np.tile([0.0, 1.0], (6, 1)), np.full(6, 0.055), np.ones((6, 3), np.int8), 0.0, 0.0)
    p._corner_turn(1.0, seen, track, Pose(0, 0, 0), Pose(0, 0, 0))
    assert p.phase == phase
    if phase == Phase.BLIND:
        assert 1.0 - p._blind_since > 6.0 and p._blind_sign == 1.0       # decide() stops at once
