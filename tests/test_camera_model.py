"""Milestone 1: the camera model maps the board to pixels and back exactly."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rc_autodrive.camera.model import CameraModel
from rc_autodrive.config import CameraConfig, load_config
from rc_autodrive.world.pose import Pose

ROOT = Path(__file__).resolve().parents[1]

REAL_PINHOLE = CameraConfig(model="pinhole", height_m=0.03, pitch_deg=0.0, hfov_deg=100.0)
REAL_FISHEYE = CameraConfig(model="fisheye", height_m=0.03, pitch_deg=0.0, hfov_deg=120.0,
                            distortion=(0.05, -0.01, 0.002, 0.0))
TILTED = CameraConfig(model="pinhole", height_m=0.09, pitch_deg=18.0, hfov_deg=90.0,
                      forward_m=0.02, width_px=640, height_px=480)
ALL = [REAL_PINHOLE, REAL_FISHEYE, TILTED]


def ground_grid() -> np.ndarray:
    """The floor the pilot reads: 5-40 cm ahead, 15 cm to each side."""
    xs, ys = np.meshgrid(np.linspace(0.05, 0.40, 15), np.linspace(-0.15, 0.15, 13))
    return np.stack([xs.ravel(), ys.ravel()], axis=1)


@pytest.mark.parametrize("cfg", ALL, ids=["pinhole", "fisheye", "tilted"])
def test_round_trip_under_1_mm(cfg: CameraConfig) -> None:
    cam = CameraModel(cfg)
    pts = ground_grid()
    uv, seen = cam.ground_to_pixel(pts)
    assert seen.sum() > 0.5 * len(pts)
    back, hit = cam.pixel_to_ground(uv[seen])
    assert hit.all()
    err = np.linalg.norm(back - pts[seen], axis=1)
    assert err.max() < 1e-3


@pytest.mark.parametrize("cfg", ALL, ids=["pinhole", "fisheye", "tilted"])
def test_pixel_round_trip(cfg: CameraConfig) -> None:
    cam = CameraModel(cfg)
    us, vs = np.meshgrid(np.linspace(0, cam.width - 1, 9), np.linspace(cam.horizon_v() + 20, cam.height - 1, 7))
    uv = np.stack([us.ravel(), vs.ravel()], axis=1)
    pts, hit = cam.pixel_to_ground(uv)
    uv2, seen = cam.ground_to_pixel(pts[hit])
    assert seen.all()
    assert np.abs(uv2 - uv[hit]).max() < 0.01


def test_known_point_pinhole_level() -> None:
    """Level pinhole: a floor point d ahead lands at v = cy + f * h / d, on the center column."""
    cam = CameraModel(REAL_PINHOLE)
    f = (1280 / 2) / math.tan(math.radians(50))
    for d in (0.05, 0.10, 0.20, 0.37):
        (u, v), = cam.ground_to_pixel(np.array([[d, 0.0]]))[0]
        assert u == pytest.approx(cam.cx)
        assert v == pytest.approx(cam.cy + f * 0.03 / d, abs=1e-6)


def test_known_point_fisheye_without_distortion() -> None:
    cfg = CameraConfig(model="fisheye", height_m=0.03, pitch_deg=0.0, hfov_deg=120.0)
    cam = CameraModel(cfg)
    f = (1280 / 2) / math.radians(60)
    (u, v), = cam.ground_to_pixel(np.array([[0.10, 0.0]]))[0]
    assert v == pytest.approx(cam.cy + f * math.atan(0.03 / 0.10), abs=1e-6)
    assert u == pytest.approx(cam.cx)


def test_left_is_left_and_far_is_up() -> None:
    cam = CameraModel(REAL_FISHEYE)
    uv, _ = cam.ground_to_pixel(np.array([[0.2, 0.05], [0.2, -0.05], [0.1, 0.0], [0.3, 0.0]]))
    assert uv[0, 0] < cam.cx < uv[1, 0]      # a point to the car's left is left in the image
    assert uv[2, 1] > uv[3, 1] > cam.horizon_v()


def test_horizon_and_hidden_points() -> None:
    cam = CameraModel(REAL_PINHOLE)
    assert cam.horizon_v() == pytest.approx(cam.cy)          # pitch 0: horizon at mid-frame
    _, hit = cam.pixel_to_ground(np.array([[cam.cx, cam.cy - 50], [cam.cx, cam.cy + 50]]))
    assert list(hit) == [False, True]                          # sky never hits the board
    _, seen = cam.ground_to_pixel(np.array([[-0.1, 0.0], [0.2, 0.0], [0.05, 1.0]]))
    assert list(seen) == [False, True, False]                  # behind, ahead, far out to the side


def test_tilted_camera_center_ray() -> None:
    """A camera tilted down p sees the floor point on its axis at the image center."""
    cam = CameraModel(TILTED)
    d = 0.09 / math.tan(math.radians(18.0)) + 0.02
    (u, v), = cam.ground_to_pixel(np.array([[d, 0.0]]))[0]
    assert (u, v) == pytest.approx((cam.cx, cam.cy), abs=1e-6)


def test_real_profile_builds() -> None:
    cfg = load_config(ROOT / "config.center.yaml")
    cam = CameraModel(cfg.camera)
    (u, v), = cam.ground_to_pixel(np.array([[0.15, 0.0]]))[0]
    assert cam.cy < v < cam.height and u == pytest.approx(cam.cx)


def test_pose_round_trip() -> None:
    pose = Pose(0.4, 0.2, math.radians(130))
    pts = np.array([[0.1, 0.3], [0.5, 0.5], [0.4, 0.2]])
    assert np.allclose(pose.to_board(pose.to_car(pts)), pts)
    ahead = pose.to_car(pose.to_board(np.array([[0.1, 0.0]])))
    assert ahead == pytest.approx(np.array([[0.1, 0.0]]))
    moved = pose.moved(0.1, 0.0, math.radians(10))
    assert math.hypot(moved.x - 0.4, moved.y - 0.2) == pytest.approx(0.1)
