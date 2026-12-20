"""Dashed center-line detection (SRS 4.2).

Classic image processing only (SRS 2.5): a brightness threshold, then the
line is followed row by row from the bottom of the frame upward, starting
where it was in the last frame. Following it, instead of taking every bright
pixel, keeps the outer boundary lines from being mistaken for the center line.
Gaps between dashes are bridged because the search keeps going upward with a
slightly wider window. A low-order polynomial through the found points gives
the near point, the far point and the turn slope.

The two solid edge lines of the lane are tracked too (``left_edge``,
``right_edge``): when the dashed line is lost, mid-turn for example, the
pilot can still steer by an edge, a known half lane width inside it.
``line_polarity`` says whether the lines are brighter than the floor (white
paint on a dark road) or darker (black marker on white paper).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.config import CameraConfig, PilotConfig


@dataclass(frozen=True)
class LaneGeometry:
    """Everything the pilot and the overlay need from one frame."""

    width: int
    height: int
    points: npt.NDArray[np.float64]          # (N, 2) tracked line points (x, y)
    coeffs: npt.NDArray[np.float64] | None   # x = poly(y), None if not found
    near: tuple[float, float] | None
    far: tuple[float, float] | None
    slope: float                             # (x_far - x_near) / (y_near - y_far)
    near_roi: tuple[int, int]                # rows (top, bottom)
    far_row: int
    left_edge: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros((0, 2)))
    right_edge: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros((0, 2)))

    @property
    def found(self) -> bool:
        return self.near is not None


def ground_row(distance_m: float, cam: CameraConfig, width: int, height: int) -> float:
    """Frame row where the floor at ``distance_m`` ahead appears (SRS FR-48).

    Straight-line pinhole formula from the camera height, tilt and field of
    view, so no lookup table has to be measured by hand.
    """
    f = (width / 2) / math.tan(math.radians(cam.hfov_deg) / 2)
    below = math.atan2(cam.height_m, max(distance_m, 1e-3))
    return height / 2 + f * math.tan(below - math.radians(cam.pitch_deg))


def to_ground(points: npt.NDArray[np.float64], cam: CameraConfig, width: int,
              height: int) -> npt.NDArray[np.float64]:
    """Image points (x, y) -> floor points (forward, left) in meters, camera at the origin.

    The inverse of ``ground_row`` (same pinhole model). Points at or above the
    horizon never reach the floor and are dropped.
    """
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    if not len(pts):
        return np.zeros((0, 2))
    f = (width / 2) / math.tan(math.radians(cam.hfov_deg) / 2)
    xc = (pts[:, 0] - width / 2) / f
    yc = (pts[:, 1] - height / 2) / f
    pitch = math.radians(cam.pitch_deg)
    cp, sp = math.cos(pitch), math.sin(pitch)
    r_fwd, r_left, r_up = cp - sp * yc, -xc, -sp - cp * yc
    ok = r_up < -1e-6
    t = cam.height_m / -r_up[ok]
    return np.stack([r_fwd[ok] * t, r_left[ok] * t], axis=1)


class CenterLineDetector:
    def __init__(self, cfg: PilotConfig, cam: CameraConfig) -> None:
        self._cfg = cfg
        self._cam = cam
        self._last_x: float | None = None
        self._last_edge: dict[int, tuple[float, float] | None] = {-1: None, 1: None}  # lowest (x, y)

    def reset(self) -> None:
        self._last_x = None
        self._last_edge = {-1: None, 1: None}

    def line_mask(self, gray: npt.NDArray[np.uint8]) -> npt.NDArray[np.bool_]:
        """Line pixels: brighter than the threshold, or darker for ``line_polarity: dark``."""
        if self._cfg.line_polarity == "dark":
            return gray < self._cfg.line_threshold
        return gray > self._cfg.line_threshold

    def _follow(self, mask: npt.NDArray[np.bool_], start_x: float, h: int, w: int,
                top_limit: int, max_missed: int, skip: npt.NDArray[np.float64] | None = None,
                start_row: int | None = None) -> list[tuple[float, float]]:
        """Follow one line from the bottom row up, always taking the run nearest the last one.

        ``skip``: per row (index y), an x to stay away from (the center line), NaN = none.
        """
        cfg = self._cfg
        expected = start_x
        points: list[tuple[float, float]] = []
        missed = 0
        max_run = w // 4
        for y in range(h - 1 if start_row is None else start_row, top_limit - 1, -2):
            xs = np.flatnonzero(mask[y])
            best: float | None = None
            if xs.size:
                limit = cfg.max_jump_px + 2.0 * missed
                for run in np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1):
                    if run.size > max_run:
                        continue
                    cx = float(run.mean())
                    if skip is not None and not np.isnan(skip[y]) and abs(cx - skip[y]) < cfg.edge_min_sep_px:
                        continue
                    if abs(cx - expected) <= limit and (best is None or abs(cx - expected) < abs(best - expected)):
                        best = cx
            if best is None:
                missed += 1
                if missed > max_missed:
                    break
                continue
            points.append((best, float(y)))
            expected = best
            missed = 0
        return points

    def _on_edge(self, points: list[tuple[float, float]]) -> bool:
        """The "center line" found lies where an edge line was tracked last frame."""
        for edge in self._last_edge.values():
            if edge is None:
                continue
            near = [x for x, y in points if abs(y - edge[1]) <= 8]
            if near and abs(near[0] - edge[0]) < self._cfg.edge_min_sep_px:
                return True
        return False

    @staticmethod
    def _is_solid(points: list[tuple[float, float]], h: int) -> bool:
        """A long line with no gap at all is a solid edge line, not the dashed center line."""
        ys = np.asarray([p[1] for p in points])
        if ys.max() - ys.min() < 0.3 * h:
            return False                        # too short to tell: a dash or two
        return bool(np.max(np.abs(np.diff(ys))) <= 4)

    def _edges(self, mask: npt.NDArray[np.bool_], center: npt.NDArray[np.float64] | None,
               h: int, w: int, roi_top: int, top_limit: int,
               ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """The solid edge lines left and right of the center line (pixel points, may be empty).

        Each edge starts where it was last frame, or else at the lowest line
        pixels beside the center line (a low camera sees the edges only some
        way ahead, above the near rows). An edge is solid: it is followed only
        across short gaps, and must span ``edge_min_span`` of the frame height,
        which a single dash does not.
        """
        cfg = self._cfg
        skip = np.full(h, np.nan)
        if center is not None and len(center) >= 2:
            ys = np.arange(h, dtype=np.float64)
            order = 2 if len(center) >= 3 * cfg.min_points else 1
            skip = np.polyval(np.polyfit(center[:, 1], center[:, 0], order), ys)
            skip[ys < center[:, 1].min() - 4] = np.nan
        out: dict[int, npt.NDArray[np.float64]] = {}
        for side in (-1, 1):
            start = self._last_edge[side]
            if start is None:
                ref = skip[h - 1] if not np.isnan(skip[h - 1]) else w / 2
                for y in range(h - 1, top_limit - 1, -2):
                    xs = np.flatnonzero(mask[y])
                    if not xs.size:
                        continue
                    r = skip[y] if not np.isnan(skip[y]) else ref
                    # whole runs beside the center line (a run touching it is the center line)
                    runs = [run for run in np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)
                            if (run[0] - r if side > 0 else r - run[-1]) > cfg.edge_min_sep_px]
                    if runs:
                        run = runs[0] if side > 0 else runs[-1]
                        start = (float(run.mean()), float(y))
                        break
            pts = np.zeros((0, 2))
            if start is not None:
                row = min(h - 1, int(start[1]) + 6)          # a little below: the car moved on
                pts = np.asarray(self._follow(mask, start[0], h, w, top_limit, cfg.edge_max_gap_rows + 3,
                                              skip, start_row=row), np.float64).reshape(-1, 2)
                if len(pts) and pts[:, 1].max() - pts[:, 1].min() < cfg.edge_min_span * h:
                    pts = np.zeros((0, 2))
            self._last_edge[side] = (float(pts[0, 0]), float(pts[0, 1])) if len(pts) else None
            out[side] = pts
        return out[-1], out[1]

    def detect(self, image: npt.NDArray[np.uint8], lookahead_m: float) -> LaneGeometry:
        cfg = self._cfg
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        mask = self.line_mask(gray)                          # FR-6
        roi_top, roi_bottom = int(cfg.near_roi[0] * h), int(cfg.near_roi[1] * h) - 1
        top_limit = int(cfg.lookahead_min_row * h)
        far_row = int(np.clip(ground_row(lookahead_m, self._cam, w, h), top_limit, roi_top))

        expected = self._last_x if self._last_x is not None else w / 2
        points = self._follow(mask, expected, h, w, top_limit, 40)
        if points and points[0][1] < roi_top:   # nothing at all in the near ROI
            points = []
        if points and cfg.center_needs_gaps and self._is_solid(points, h):
            points = []                         # a solid line is an edge, not the dashed center
        if points and self._on_edge(points):
            points = []                         # this is where an edge line was last frame
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        in_near = pts[(pts[:, 1] >= roi_top) & (pts[:, 1] <= roi_bottom)] if len(pts) else pts
        if len(in_near) < cfg.min_points:
            left, right = self._edges(mask, None, h, w, roi_top, top_limit) if cfg.track_edges else (
                np.zeros((0, 2)), np.zeros((0, 2)))
            return LaneGeometry(w, h, pts, None, None, None, 0.0, (roi_top, roi_bottom), far_row,
                                left, right)

        near_fit = np.polyfit(in_near[:, 1], in_near[:, 0], 1)  # FR-7
        y_near = (roi_top + roi_bottom) / 2
        x_near = float(np.polyval(near_fit, y_near))
        self._last_x = float(np.polyval(near_fit, roi_bottom))

        span = pts[:, 1].max() - pts[:, 1].min()
        order = 2 if span > h * 0.25 and len(pts) >= 3 * cfg.min_points else 1
        coeffs = np.polyfit(pts[:, 1], pts[:, 0], order)
        far: tuple[float, float] | None = None
        if pts[:, 1].min() <= far_row + 6:                      # line seen up to far row
            far = (float(np.polyval(coeffs, far_row)), float(far_row))
            slope = (far[0] - x_near) / max(1.0, y_near - far_row)   # FR-38
        else:
            slope = -float(near_fit[0])                           # FR-40: near-line angle
        left, right = self._edges(mask, pts, h, w, roi_top, top_limit) if cfg.track_edges else (
            np.zeros((0, 2)), np.zeros((0, 2)))
        return LaneGeometry(w, h, pts, coeffs, (x_near, y_near), far, slope,
                            (roi_top, roi_bottom), far_row, left, right)
