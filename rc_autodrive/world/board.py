"""A real board: a rectangle with a dashed middle line and two solid side lines.

Milestone 1 of the center-line redesign. This is the ground truth the new
simulator draws from and that perception is scored against, so it holds the
three classes the pilot must tell apart:

* ``MIDDLE``: the dashed middle line (only where a dash is painted),
* ``SIDE_LEFT`` / ``SIDE_RIGHT``: the solid side lines, ``w`` (``lane.half_width_m``)
  to the left and right of the middle line, left/right in the driving direction,
* ``OFF_BOARD``: everything outside the board rectangle (floor, grout, walls),

plus ``BOARD`` for bare board. The middle line is given as points in a
``board.yaml``; it is smoothed (closed tracks) and resampled every 2 mm.

``board.yaml``::

    name: center_test
    size_m: [1.0, 0.7]          # board rectangle, origin at its bottom-left corner
    closed: true                # a loop; false = an open path
    middle_m: [[x, y], ...]     # the middle line in the driving direction, meters
    lane:                       # optional: overrides config lane values for this board
      half_width_m: 0.054
    dash_phase_m: 0.0           # where along the line the first dash starts
    half_width_profile: [[0.0, 0.054], [0.5, 0.07]]   # optional: w along the line,
                                # [fraction of the length, w in m], linear in between
    look:                       # optional: colors for the simulator (sim/render.py Look)
      board_bgr: [150, 95, 165] # e.g. the pink board
    marks:                      # optional: other things painted on the board (sim only)
      - {disk: [0.30, 0.50], radius_m: 0.03, bgr: [40, 40, 200], ring_bgr: [20, 20, 20]}
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from enum import IntEnum
from functools import cached_property
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import yaml

from rc_autodrive.config import ConfigError, LaneConfig
from rc_autodrive.world.pose import Pose

FloatArray = npt.NDArray[np.float64]
TRACKS_DIR = Path(__file__).resolve().parents[2] / "tracks"
STEP_M = 0.002


class Label(IntEnum):
    """Ground-truth class of a point on the floor (also the label image values)."""

    OFF_BOARD = 0
    BOARD = 1
    MIDDLE = 2
    SIDE_LEFT = 3
    SIDE_RIGHT = 4
    OBSTACLE = 5      # a thing lying on the board (the tray in the 2026-12-16 runs)


def _resample(points: FloatArray, closed: bool, step: float) -> FloatArray:
    """A smooth line through the points (Catmull-Rom), one point every ``step`` meters."""
    n = len(points)
    t = np.linspace(0.0, 1.0, 40, endpoint=False)[:, None]
    parts: list[FloatArray] = []
    last = n if closed else n - 1
    for i in range(last):
        if closed:
            p0, p1, p2, p3 = (points[(i + k - 1) % n] for k in range(4))
        else:
            p0 = points[max(i - 1, 0)]
            p1, p2 = points[i], points[i + 1]
            p3 = points[min(i + 2, n - 1)]
        parts.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                            + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3))
    curve = np.vstack(parts + ([points[:1]] if closed else [points[-1:]]))
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    s_new = np.arange(0.0, s[-1] - (step / 2 if closed else -1e-9), step)
    return np.stack([np.interp(s_new, s, curve[:, 0]), np.interp(s_new, s, curve[:, 1])], axis=1)


@dataclass(frozen=True)
class LabelMap:
    """Top-down label image of the floor around the board."""

    labels: npt.NDArray[np.uint8]   # rows = y from the top of the canvas, cols = x
    m_per_px: float
    origin: tuple[float, float]     # board point (x, y) of the canvas' bottom-left pixel corner

    def to_px(self, pts: FloatArray) -> FloatArray:
        """(N, 2) board points -> (N, 2) float pixel coordinates (col, row)."""
        h = self.labels.shape[0]
        col = (pts[:, 0] - self.origin[0]) / self.m_per_px - 0.5
        row = h - (pts[:, 1] - self.origin[1]) / self.m_per_px - 0.5
        return np.stack([col, row], axis=1)

    def at(self, pts: FloatArray) -> npt.NDArray[np.uint8]:
        """Label under each board point; points off the canvas are OFF_BOARD."""
        px = np.rint(self.to_px(np.asarray(pts, dtype=np.float64).reshape(-1, 2))).astype(np.int64)
        h, w = self.labels.shape
        inside = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        out = np.full(len(px), Label.OFF_BOARD, dtype=np.uint8)
        out[inside] = self.labels[px[inside, 1], px[inside, 0]]
        return out


class Board:
    """The board rectangle and its painted lane, all in board meters."""

    def __init__(self, name: str, size_m: tuple[float, float], middle_pts: FloatArray,
                 lane: LaneConfig, closed: bool = True, dash_phase_m: float = 0.0,
                 half_width_profile: FloatArray | None = None,
                 look: dict[str, Any] | None = None,
                 marks: list[dict[str, Any]] | None = None) -> None:
        pts = np.asarray(middle_pts, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < (4 if closed else 2):
            raise ConfigError(f"board {name}: middle_m needs at least {4 if closed else 2} [x, y] points")
        self.name = name
        self.size_m = (float(size_m[0]), float(size_m[1]))
        self.lane = lane
        self.closed = closed
        self.dash_phase_m = dash_phase_m
        self.look = dict(look or {})
        self.marks = list(marks or [])
        self.middle = _resample(pts, closed, STEP_M)
        nxt = np.roll(self.middle, -1, axis=0) if closed else np.vstack([self.middle[1:], self.middle[-1:]])
        prv = np.roll(self.middle, 1, axis=0) if closed else np.vstack([self.middle[:1], self.middle[:-1]])
        tan = nxt - prv
        self.tangent = tan / np.linalg.norm(tan, axis=1, keepdims=True)
        self.normal_left = np.stack([-self.tangent[:, 1], self.tangent[:, 0]], axis=1)
        seg = np.linalg.norm(np.diff(self.middle, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.length_m = float(self.s[-1] + (np.linalg.norm(self.middle[0] - self.middle[-1]) if closed else 0.0))
        heading = np.unwrap(np.arctan2(self.tangent[:, 1], self.tangent[:, 0]))
        ds = np.gradient(self.s) if len(self.s) > 1 else np.ones(1)
        self.curvature = np.gradient(heading) / np.maximum(ds, 1e-9)   # 1/m, + = turning left
        self.half_width = self._width_along(half_width_profile)        # w per middle point
        w = self.half_width[:, None]
        self.side_left = self.middle + w * self.normal_left
        self.side_right = self.middle - w * self.normal_left
        self._check_fits()

    # -- loading -------------------------------------------------------------------
    @classmethod
    def load(cls, name_or_path: str | Path, lane: LaneConfig | None = None) -> "Board":
        """Read ``tracks/<name>/board.yaml`` (or a path to one). The file's own ``lane``
        values win over ``lane`` (the config's), since they describe that board."""
        path = Path(name_or_path)
        if path.suffix not in (".yaml", ".yml"):
            path = TRACKS_DIR / str(name_or_path) / "board.yaml"
        raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        known = {"name", "size_m", "closed", "middle_m", "lane", "dash_phase_m", "notes",
                 "half_width_profile", "look", "marks"}
        unknown = set(raw) - known
        if unknown:
            raise ConfigError(f"{path}: unknown key(s) {sorted(unknown)}")
        lane = lane or LaneConfig()
        overrides = raw.get("lane") or {}
        bad = set(overrides) - {f.name for f in fields(LaneConfig)}
        if bad:
            raise ConfigError(f"{path}: unknown lane key(s) {sorted(bad)}")
        lane = replace(lane, **overrides)
        return cls(str(raw.get("name", path.parent.name)), tuple(raw["size_m"]),
                   np.asarray(raw["middle_m"], dtype=np.float64), lane,
                   bool(raw.get("closed", True)), float(raw.get("dash_phase_m", 0.0)),
                   raw.get("half_width_profile"), raw.get("look"), raw.get("marks"))

    def _width_along(self, profile: FloatArray | None) -> FloatArray:
        if profile is None or len(profile) == 0:
            return np.full(len(self.middle), self.lane.half_width_m)
        prof = np.asarray(profile, dtype=np.float64).reshape(-1, 2)
        order = np.argsort(prof[:, 0])
        frac, w = prof[order, 0], prof[order, 1]
        if (w <= 0).any() or (frac < 0).any() or (frac > 1).any():
            raise ConfigError(f"board {self.name}: half_width_profile needs fractions 0..1 and w > 0")
        x = self.s / max(self.length_m, 1e-9)
        if self.closed:          # wrap around so the end blends into the start
            frac, w = np.concatenate([frac - 1, frac, frac + 1]), np.tile(w, 3)
        return np.interp(x, frac, w)

    def _check_fits(self) -> None:
        bw, bh = self.size_m
        for pts in (self.side_left, self.side_right):
            if pts[:, 0].min() < 0 or pts[:, 1].min() < 0 or pts[:, 0].max() > bw or pts[:, 1].max() > bh:
                raise ConfigError(f"board {self.name}: a side line runs off the {bw} x {bh} m board")

    # -- the lane ------------------------------------------------------------------------
    @cached_property
    def dash_mask(self) -> npt.NDArray[np.bool_]:
        """True where a middle-line dash is painted, per resampled middle point."""
        period = self.lane.dash_m + self.lane.gap_m
        return ((self.s - self.dash_phase_m) % period) < self.lane.dash_m

    def dashes(self) -> list[FloatArray]:
        """Each painted dash as its run of middle points (in driving order)."""
        mask = self.dash_mask
        runs: list[FloatArray] = []
        start = None
        for i, on in enumerate(np.append(mask, False)):
            if on and start is None:
                start = i
            elif not on and start is not None:
                runs.append(self.middle[start:i])
                start = None
        if self.closed and len(runs) > 1 and mask[0] and mask[-1]:
            runs[0] = np.vstack([runs.pop(), runs[0]])    # a dash across the start point
        return runs

    def nearest(self, pts: FloatArray) -> tuple[npt.NDArray[np.int64], FloatArray]:
        """For each board point: index of the nearest middle point and the signed offset
        from the middle line (meters, + = left of the driving direction)."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        idx = np.empty(len(pts), dtype=np.int64)
        for a in range(0, len(pts), 256):
            chunk = pts[a:a + 256]
            d2 = ((chunk[:, None, :] - self.middle[None, :, :]) ** 2).sum(axis=2)
            idx[a:a + 256] = d2.argmin(axis=1)
        offset = ((pts - self.middle[idx]) * self.normal_left[idx]).sum(axis=1)
        return idx, offset

    def side_runs(self, side: FloatArray) -> list[FloatArray]:
        """A side line as drawable runs. Where a bend is tighter than w, the offset curve
        folds over itself (a cusp) on the bend's inside; the real painted line has a sharp
        corner there instead, so the folded points (closer than w to the middle) are dropped."""
        idx, _ = self.nearest(side)
        dist = np.linalg.norm(side - self.middle[idx], axis=1)
        keep = dist >= 0.92 * self.half_width
        runs: list[FloatArray] = []
        start = None
        for i, k in enumerate(np.append(keep, False)):
            if k and start is None:
                start = i
            elif not k and start is not None:
                runs.append(side[start:i])
                start = None
        if self.closed and len(runs) > 1 and keep[0] and keep[-1]:
            runs[0] = np.vstack([runs.pop(), runs[0]])
        return runs

    def pose_at(self, s_m: float, left_m: float = 0.0, yaw_off_rad: float = 0.0) -> Pose:
        """A car pose on the middle line ``s_m`` along it, shifted left and turned."""
        s_m = s_m % self.length_m if self.closed else min(max(s_m, 0.0), float(self.s[-1]))
        i = int(np.searchsorted(self.s, s_m, side="right") - 1)
        i = min(max(i, 0), len(self.middle) - 1)
        p = self.middle[i] + left_m * self.normal_left[i]
        yaw = math.atan2(self.tangent[i, 1], self.tangent[i, 0]) + yaw_off_rad
        return Pose(float(p[0]), float(p[1]), yaw)

    # -- ground truth image ------------------------------------------------------
    def label_map(self, m_per_px: float = 0.001, floor_margin_m: float = 0.3) -> LabelMap:
        """Rasterized labels of the board and ``floor_margin_m`` of floor around it."""
        key = (m_per_px, floor_margin_m)
        cache: dict[tuple[float, float], LabelMap] = self.__dict__.setdefault("_label_maps", {})
        if key in cache:
            return cache[key]
        bw, bh = self.size_m
        w = int(math.ceil((bw + 2 * floor_margin_m) / m_per_px))
        h = int(math.ceil((bh + 2 * floor_margin_m) / m_per_px))
        lm = LabelMap(np.full((h, w), Label.OFF_BOARD, dtype=np.uint8), m_per_px,
                      (-floor_margin_m, -floor_margin_m))
        shift = 4                                    # sub-pixel drawing (1/16 px)

        def poly(pts: FloatArray) -> npt.NDArray[np.int32]:
            return np.rint(lm.to_px(pts) * (1 << shift)).astype(np.int32).reshape(-1, 1, 2)

        corners = np.array([[0, 0], [bw, 0], [bw, bh], [0, bh]], dtype=np.float64)
        cv2.fillPoly(lm.labels, [poly(corners)], int(Label.BOARD), cv2.LINE_8, shift)
        thick = max(1, int(round(self.lane.line_width_m / m_per_px)))
        for pts, label in ((self.side_left, Label.SIDE_LEFT), (self.side_right, Label.SIDE_RIGHT)):
            runs = self.side_runs(pts)
            whole = len(runs) == 1 and len(runs[0]) == len(pts)
            for run in runs:
                cv2.polylines(lm.labels, [poly(run)], self.closed and whole, int(label), thick,
                              cv2.LINE_8, shift)
        trim = int(round(self.lane.line_width_m / 2 / STEP_M))   # thick lines get round caps
        for dash in self.dashes():
            if len(dash) > 2 * trim + 1:
                dash = dash[trim:len(dash) - trim]
            cv2.polylines(lm.labels, [poly(dash)], False, int(Label.MIDDLE), thick, cv2.LINE_8, shift)
        cache[key] = lm
        return lm
