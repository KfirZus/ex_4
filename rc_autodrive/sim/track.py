"""Track geometry and its top-down floor texture (SRS SIM-2, SIM-3).

A track is a closed centerline through control points (meters). It is
smoothed with a Catmull-Rom spline and resampled every few millimeters. The
floor texture is painted from it: two solid outer boundaries and the dashed
center line, with the dash and gap lengths from the config.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import yaml

from rc_autodrive.config import SimConfig

FloatArray = npt.NDArray[np.float64]
TRACKS_DIR = Path(__file__).resolve().parents[2] / "tracks"


def load_points(name: str) -> FloatArray:
    path = Path(name)
    if not path.suffix:
        path = TRACKS_DIR / f"{name}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    pts = np.asarray(data["points"], dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 4:
        raise ValueError(f"{path}: need at least 4 [x, y] points")
    return pts


def catmull_rom_closed(points: FloatArray, step_m: float) -> FloatArray:
    """Smooth closed curve through the points, resampled every ``step_m``."""
    n = len(points)
    dense: list[FloatArray] = []
    for i in range(n):
        p0, p1, p2, p3 = (points[(i + k - 1) % n] for k in range(4))
        t = np.linspace(0.0, 1.0, 60, endpoint=False)[:, None]
        dense.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                            + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3))
    curve = np.vstack(dense)
    seg = np.linalg.norm(np.diff(np.vstack([curve, curve[:1]]), axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    s_new = np.arange(0.0, total, step_m)
    closed = np.vstack([curve, curve[:1]])
    x = np.interp(s_new, s, closed[:, 0])
    y = np.interp(s_new, s, closed[:, 1])
    return np.stack([x, y], axis=1)


@dataclass
class Track:
    center: FloatArray        # (N, 2) centerline points, meters
    heading: FloatArray       # (N,) direction of travel, radians
    s: FloatArray             # (N,) distance along the centerline, meters
    length_m: float
    half_width_m: float
    texture: npt.NDArray[np.uint8]  # BGR top-down floor
    origin: tuple[float, float]     # world (x, y) of texture pixel (0, 0) top-left corner
    m_per_px: float = 0.004         # texture resolution, meters per texture pixel

    @classmethod
    def build(cls, cfg: SimConfig, step_m: float = 0.005, seed: int = 1) -> "Track":
        center = catmull_rom_closed(load_points(cfg.track), step_m)
        d = np.diff(np.vstack([center, center[:1]]), axis=0)
        heading = np.arctan2(d[:, 1], d[:, 0])
        seg = np.linalg.norm(d, axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        length = float(seg.sum())

        mpp = cfg.texture_m_per_px
        margin = cfg.lane_half_width_m + 0.8
        x0, y0 = center.min(axis=0) - margin
        x1, y1 = center.max(axis=0) + margin
        w = int(np.ceil((x1 - x0) / mpp))
        h = int(np.ceil((y1 - y0) / mpp))
        rng = np.random.default_rng(seed)
        tex = np.empty((h, w, 3), np.float32)
        tex[:] = cfg.floor_bgr
        if cfg.floor_texture_noise > 0:  # mottled floor, so it isn't a perfect flat color
            noise = rng.normal(0, cfg.floor_texture_noise, (h // 8 + 1, w // 8 + 1)).astype(np.float32)
            big = np.asarray(cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC), np.float32)
            tex += big[:, :, None]
        tex8 = np.clip(tex, 0, 255).astype(np.uint8)

        def to_px(p: FloatArray) -> npt.NDArray[np.int32]:
            px = np.empty_like(p)
            px[:, 0] = (p[:, 0] - x0) / mpp
            px[:, 1] = (y1 - p[:, 1]) / mpp
            return np.round(px * 16).astype(np.int32)  # 4 fractional bits for cv2 shift

        normal = np.stack([-np.sin(heading), np.cos(heading)], axis=1)
        if cfg.mat_bgr is not None:  # the paper sheet the track is printed on: a rectangle
            pad = cfg.lane_half_width_m + cfg.mat_margin_m
            (mx0, my0), (mx1, my1) = center.min(axis=0) - pad, center.max(axis=0) + pad
            c0 = to_px(np.array([[mx0, my1]])) // 16
            c1 = to_px(np.array([[mx1, my0]])) // 16
            a = np.zeros((h, w, 1), np.float32)
            a[int(c0[0, 1]):int(c1[0, 1]), int(c0[0, 0]):int(c1[0, 0])] = 1.0
            paper = np.array(cfg.mat_bgr, np.float32)
            if cfg.floor_texture_noise > 0:
                paper = paper + rng.normal(0, cfg.floor_texture_noise / 3, (h, w, 1)).astype(np.float32)
            tex8 = np.clip(tex8 * (1 - a) + paper * a, 0, 255).astype(np.uint8)
        bw = max(1, round(cfg.boundary_width_m / mpp))
        for side in (1.0, -1.0):
            edge = center + side * cfg.lane_half_width_m * normal
            cv2.polylines(tex8, [to_px(edge)], True, cfg.boundary_bgr, bw, cv2.LINE_AA, 4)
        lw = max(1, round(cfg.line_width_m / mpp))
        period = cfg.dash_m + cfg.gap_m
        on = (s % period) < cfg.dash_m
        pts = to_px(center)
        start = None
        for i in range(len(center) + 1):
            idx = i % len(center)
            if i < len(center) and on[idx]:
                if start is None:
                    start = i
            elif start is not None:
                cv2.polylines(tex8, [pts[start:i]], False, cfg.line_bgr, lw, cv2.LINE_AA, 4)
                start = None
        return cls(center, heading, s, length, cfg.lane_half_width_m, tex8, (float(x0), float(y1)), mpp)

    def nearest(self, x: float, y: float) -> tuple[int, float]:
        """Index of the nearest centerline point and the signed offset (left +), meters."""
        d = self.center - np.array([x, y])
        i = int(np.argmin(np.einsum("ij,ij->i", d, d)))
        h = self.heading[i]
        offset = -d[i, 0] * -np.sin(h) - d[i, 1] * np.cos(h)
        return i, float(offset)

    def start_pose(self) -> tuple[float, float, float]:
        return float(self.center[0, 0]), float(self.center[0, 1]), float(self.heading[0])
