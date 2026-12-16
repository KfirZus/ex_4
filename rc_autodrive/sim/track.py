"""Track geometry and its top-down floor texture (SRS SIM-2, SIM-3).

A track is a closed centerline through control points (meters). It is
smoothed with a Catmull-Rom spline and resampled every few millimeters. The
floor texture is painted from it: two solid outer boundaries and the dashed
center line, with the dash and gap lengths from the config.

A track can instead be a folder ``tracks/<name>/track.yaml`` with a ``mat``
image: the real board photographed from above and rectified, so its lines are
drawn exactly as they are on the real board (no synthetic dashes). The lane
edges are then the board's own solid lines, measured left and right of every
centerline point. Such a track can name a ``vehicle`` file with the real car's
specs (see ``rc_autodrive.sim.vehicle``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import yaml

from rc_autodrive.config import SimConfig

FloatArray = npt.NDArray[np.float64]
TRACKS_DIR = Path(__file__).resolve().parents[2] / "tracks"


PROJECT_DIR = TRACKS_DIR.parent


def track_path(name: str) -> Path:
    """tracks/<name>.yaml, tracks/<name>/track.yaml, or a path to a .yaml."""
    path = Path(name)
    if path.suffix:
        return path
    folder = TRACKS_DIR / name / "track.yaml"
    return folder if folder.exists() else TRACKS_DIR / f"{name}.yaml"


def load_track_data(name: str) -> tuple[Path, dict[str, Any]]:
    path = track_path(name)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return path, data


def load_points(name: str) -> FloatArray:
    path, data = load_track_data(name)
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
    half_widths: FloatArray | None = None  # (N, 2) lane edge left / right of each point (mat tracks)
    vehicle: Path | None = None     # the real car's spec file the track names
    mat_rect: tuple[float, float, float, float] | None = None  # board x0, y0, x1, y1 (mat tracks)

    @classmethod
    def build(cls, cfg: SimConfig, step_m: float = 0.005, seed: int = 1) -> "Track":
        path, data = load_track_data(cfg.track)
        center = catmull_rom_closed(load_points(cfg.track), step_m)
        d = np.diff(np.vstack([center, center[:1]]), axis=0)
        heading = np.arctan2(d[:, 1], d[:, 0])
        seg = np.linalg.norm(d, axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        length = float(seg.sum())
        vehicle = PROJECT_DIR / data["vehicle"] if data.get("vehicle") else None
        if data.get("mat"):
            return cls._build_mat(cfg, path.parent, data["mat"], center, heading, s, length, vehicle, seed)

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
        return cls(center, heading, s, length, cfg.lane_half_width_m, tex8, (float(x0), float(y1)), mpp,
                   vehicle=vehicle)

    @classmethod
    def _build_mat(cls, cfg: SimConfig, folder: Path, mat: dict[str, Any], center: FloatArray,
                   heading: FloatArray, s: FloatArray, length: float, vehicle: Path | None,
                   seed: int) -> "Track":
        """Floor texture from the real board: its own lines, at the photo's resolution."""
        img = cv2.imread(str(folder / mat["image"]), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"{folder / mat['image']}: cannot read the mat image")
        mpp = float(mat["m_per_px"])
        bx0, by1 = (float(v) for v in mat["origin"])          # world of the image's top-left
        bw, bh = img.shape[1] * mpp, img.shape[0] * mpp
        margin = 0.8                                           # floor around the board
        x0, y1 = bx0 - margin, by1 + margin
        w = int(round((bw + 2 * margin) / mpp))
        h = int(round((bh + 2 * margin) / mpp))
        floor_bgr = tuple(mat.get("floor_bgr", cfg.floor_bgr))
        rng = np.random.default_rng(seed)
        tex = np.empty((h, w, 3), np.float32)
        tex[:] = floor_bgr
        if cfg.floor_texture_noise > 0:
            noise = rng.normal(0, cfg.floor_texture_noise, (h // 8 + 1, w // 8 + 1)).astype(np.float32)
            tex += np.asarray(cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC), np.float32)[:, :, None]
        layers = img.astype(np.float32) / 255.0                # B solid, G dashes / marks, R start line
        line_a = np.maximum(layers[:, :, 0], layers[:, :, 1])[:, :, None]
        start_a = layers[:, :, 2][:, :, None]
        paper = np.empty(img.shape, np.float32)
        paper[:] = mat.get("paper_bgr", cfg.mat_bgr or (215, 205, 195))
        if cfg.floor_texture_noise > 0:
            paper += rng.normal(0, cfg.floor_texture_noise / 3, img.shape[:2] + (1,)).astype(np.float32)
        board = paper * (1 - line_a) + np.array(mat.get("line_bgr", cfg.line_bgr), np.float32) * line_a
        board = board * (1 - start_a) + np.array(mat.get("start_bgr", (170, 60, 40)), np.float32) * start_a
        if mat.get("decor"):  # BGRA: things drawn in their own colors (a road sign, shiny tape)
            dec = cv2.imread(str(folder / mat["decor"]), cv2.IMREAD_UNCHANGED)
            if dec is None or dec.shape[:2] != img.shape[:2] or dec.shape[2] != 4:
                raise ValueError(f"{folder / mat['decor']}: needs a BGRA image the size of the mat")
            dec_a = dec[:, :, 3:].astype(np.float32) / 255.0
            board = board * (1 - dec_a) + dec[:, :, :3].astype(np.float32) * dec_a
        r0, c0 = int(round(margin / mpp)), int(round(margin / mpp))
        tex[r0:r0 + img.shape[0], c0:c0 + img.shape[1]] = board
        tex8 = np.clip(tex, 0, 255).astype(np.uint8)
        widths = _edge_distances(layers[:, :, 0] > 0.5, center, heading, (bx0, by1), mpp)
        rect = (bx0, by1 - bh, bx0 + bw, by1)
        return cls(center, heading, s, length, float(widths.min()), tex8, (float(x0), float(y1)), mpp,
                   half_widths=widths, vehicle=vehicle, mat_rect=rect)

    def lane_limit(self, idx: int, offset: float) -> float:
        """How far from the centerline the lane edge is, on the side of ``offset`` (left +)."""
        if self.half_widths is None:
            return self.half_width_m
        return float(self.half_widths[idx, 0 if offset >= 0 else 1])

    def nearest(self, x: float, y: float) -> tuple[int, float]:
        """Index of the nearest centerline point and the signed offset (left +), meters."""
        d = self.center - np.array([x, y])
        i = int(np.argmin(np.einsum("ij,ij->i", d, d)))
        h = self.heading[i]
        offset = -d[i, 0] * -np.sin(h) - d[i, 1] * np.cos(h)
        return i, float(offset)

    def start_pose(self) -> tuple[float, float, float]:
        return float(self.center[0, 0]), float(self.center[0, 1]), float(self.heading[0])


def _edge_distances(solid: npt.NDArray[np.bool_], center: FloatArray, heading: FloatArray,
                    origin: tuple[float, float], mpp: float, max_m: float = 0.15) -> FloatArray:
    """Distance from each centerline point to the first solid line left and right of it."""
    steps = np.arange(1, int(max_m / mpp) + 1) * mpp
    normal = np.stack([-np.sin(heading), np.cos(heading)], axis=1)
    out = np.full((len(center), 2), max_m)
    for k, side in enumerate((1.0, -1.0)):
        p = center[:, None, :] + side * steps[None, :, None] * normal[:, None, :]
        col = np.round((p[..., 0] - origin[0]) / mpp - 0.5).astype(int)
        row = np.round((origin[1] - p[..., 1]) / mpp - 0.5).astype(int)
        inside = (row >= 0) & (row < solid.shape[0]) & (col >= 0) & (col < solid.shape[1])
        hit = np.zeros(p.shape[:2], bool)
        hit[inside] = solid[row[inside], col[inside]]
        first = np.argmax(hit, axis=1)
        found = hit[np.arange(len(center)), first]
        out[found, k] = steps[first[found]]
    return out
