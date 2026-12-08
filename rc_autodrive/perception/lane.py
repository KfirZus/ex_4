"""Dashed center-line detection (SRS 4.2).

Classic image processing only (SRS 2.5): a brightness threshold (lines
brighter or darker than the floor, ``pilot.line_color``), then the
line is followed row by row from the bottom of the frame upward, starting
where it was in the last frame. Following it, instead of taking every bright
pixel, keeps the outer boundary lines from being mistaken for the center line.
Gaps between dashes are bridged because the search keeps going upward with a
slightly wider window. A low-order polynomial through the found points gives
the near point, the far point and the turn slope.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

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
    """Image points (x, y) -> floor points (forward_m, left_m) in the car frame.

    Inverse of the pinhole model in ``ground_row`` (and of the simulator's
    camera). Points at or above the horizon have no floor position and are
    dropped.
    """
    if len(points) == 0:
        return np.empty((0, 2))
    f = (width / 2) / math.tan(math.radians(cam.hfov_deg) / 2)
    xc = (points[:, 0] - width / 2) / f
    yc = (points[:, 1] - height / 2) / f
    p = math.radians(cam.pitch_deg)
    up = -math.sin(p) - math.cos(p) * yc
    ok = up < -1e-3
    t = cam.height_m / -up[ok]
    fwd = (math.cos(p) - math.sin(p) * yc[ok]) * t
    left = -xc[ok] * t
    return np.stack([fwd, left], axis=1)


class CenterLineDetector:
    def __init__(self, cfg: PilotConfig, cam: CameraConfig) -> None:
        self._cfg = cfg
        self._cam = cam
        self._gray: npt.NDArray[np.uint8] | None = None
        self._sat: npt.NDArray[np.uint8] | None = None
        self.bright_lines = cfg.line_color == "bright"   # set per frame when line_color is "auto"
        self._labels: npt.NDArray[np.int32] | None = None
        self._long: npt.NDArray[np.bool_] = np.zeros(1, bool)
        self._size: npt.NDArray[np.intp] = np.zeros(1, np.intp)
        self._last_x: float | None = None

    def reset(self) -> None:
        self._last_x = None

    def _track(self, mask: npt.NDArray[np.bool_], start_x: float, h: int, w: int,
               roi_top: int, top_limit: int) -> tuple[list[tuple[float, float]], int]:
        """Follow one line upward from ``start_x``.

        Returns its points and how many dash gaps it has near the car. With
        ``require_dashes`` the gap count is the number of separate dashes
        (blobs of at least ``min_dash_px``) near the car minus one, and the
        path ends where it reaches a long blob (a solid edge line), so an edge
        line is never followed, near or far.
        """
        cfg = self._cfg
        max_run = cfg.max_line_px if cfg.max_line_px > 0 else w // 4
        expected = start_x
        points: list[tuple[float, float]] = []
        missed = 0
        gaps = 0
        pieces: list[list[tuple[float, float]]] = []
        for y in range(h - 1, top_limit - 1, -2):
            xs = np.flatnonzero(mask[y])
            best: float | None = None
            if xs.size:
                splits = np.flatnonzero(np.diff(xs) > 1) + 1
                limit = cfg.max_jump_px + 2.0 * missed
                for run in np.split(xs, splits):
                    if run.size > max_run or not self._on_paper(y, run, w):
                        continue  # too wide, or not a line on the paper (frame edge, floor)
                    cx = float(run.mean())
                    if abs(cx - expected) <= limit and (best is None or abs(cx - expected) < abs(best - expected)):
                        best = cx
            if best is not None and cfg.require_dashes and self._on_long_blob(best, y):
                break                    # reached a solid line: the dashed line does not go there
            if best is None:
                missed += 1
                if not points and y < roi_top:  # nothing at all in the near ROI
                    break
                if missed > 40:
                    break
                continue
            if points and missed >= 2 and y >= roi_top:  # a break in the near zone: a dash gap.
                gaps += 1                                  # (far away a thin solid line breaks up too)
            if not pieces or missed >= 2:
                pieces.append([])
            pieces[-1].append((best, float(y)))
            points.append((best, float(y)))
            expected = best
            missed = 0
        if cfg.require_dashes and self._labels is not None:
            # A dashed line passes through several separate dashes near the car.
            # Count real blobs, not specks: an edge-line piece or a checkered
            # start line is one blob, however many row gaps the tracking saw.
            blobs = set()
            for x, y in points:
                if y >= roi_top:
                    k = int(self._labels[int(y), min(max(int(round(x)), 0), w - 1)])
                    if k and self._size[k] >= cfg.min_dash_px:
                        blobs.add(k)
            gaps = len(blobs) - 1
        return points, gaps

    def _on_paper(self, y: int, run: npt.NDArray[np.intp], w: int) -> bool:
        """A line has its track surface on both sides: rejects floor, frame edges and paint.

        Paper track: bright paper both sides. Asphalt track (seen inverted):
        dark road both sides, and not colored, so a white curb block between
        red ones, or white next to grass, is not taken for a dash.
        """
        if not self._cfg.require_dashes or self._gray is None:
            return True
        left, right = int(run[0]) - 3, int(run[-1]) + 3
        if left < 0 or right >= w:
            return False
        g, lim = self._gray[y], self._cfg.paper_min_gray
        if not (g[left] >= lim and g[right] >= lim):
            return False
        if self._sat is not None:
            smax = self._cfg.road_max_saturation
            return bool(self._sat[y, left] <= smax and self._sat[y, right] <= smax)
        return True

    def _find_blobs(self, mask: npt.NDArray[np.bool_], h: int, w: int, roi_top: int,
                    top_limit: int) -> None:
        """Label the dark blobs in the search area and mark the long ones (solid lines).

        A dash is a short blob (about 2 cm on the floor); a solid edge line is
        one long blob, whatever its angle in the image. Near the car the
        length is measured on the floor (``max_dash_m``); farther up one pixel
        row spans several cm of floor, so there a blob counts as long when it
        spans more than ``max_dash_px`` pixels.
        """
        area = np.zeros((h, w), np.uint8)
        area[top_limit:] = mask[top_limit:]
        count, labels = cv2.connectedComponents(area, connectivity=8)
        self._labels = labels
        self._long = np.zeros(count, bool)
        self._size = np.bincount(labels.ravel(), minlength=count)
        for k in range(1, count):
            ys, xs = np.nonzero(labels == k)
            if len(xs) < 3:
                continue
            pts = np.stack([xs, ys], axis=1).astype(np.float64)
            near = pts[pts[:, 1] >= roi_top]
            if len(near) < 3:            # entirely far away: judge by size in the image
                self._long[k] = float(np.hypot(np.ptp(xs), np.ptp(ys))) > self._cfg.max_dash_px
                continue
            g = to_ground(near, self._cam, w, h)
            if len(g) >= 3:
                c = g - g.mean(axis=0)
                proj = c @ np.linalg.svd(c, full_matrices=False)[2][0]   # along the blob
                self._long[k] = float(proj.max() - proj.min()) > self._cfg.max_dash_m

    def _on_long_blob(self, x: float, y: int) -> bool:
        if self._labels is None:
            return False
        k = self._labels[y, min(max(int(round(x)), 0), self._labels.shape[1] - 1)]
        return bool(k and self._long[k])

    def _acquire(self, mask: npt.NDArray[np.bool_], h: int, w: int, roi_top: int,
                 top_limit: int) -> list[tuple[float, float]]:
        """No lock: try the line candidates nearest the middle first.

        With ``require_dashes`` only a broken (dashed) line is accepted, so a
        solid outer boundary is never taken for the center line.
        """
        cfg = self._cfg
        max_run = cfg.max_line_px if cfg.max_line_px > 0 else w // 4
        starts: list[float] = []
        for y in range(h - 1, roi_top - 1, -4):
            xs = np.flatnonzero(mask[y])
            if not xs.size:
                continue
            for run in np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1):
                if run.size <= max_run and self._on_paper(y, run, w):
                    cx = float(run.mean())
                    if all(abs(cx - x) > cfg.max_jump_px for x in starts):
                        starts.append(cx)
        starts.sort(key=lambda x: abs(x - w / 2))
        for x0 in starts[:6]:
            points, gaps = self._track(mask, x0, h, w, roi_top, top_limit)
            if len(points) >= cfg.min_points and (gaps > 0 or not cfg.require_dashes):
                return points
        return []

    def detect(self, image: npt.NDArray[np.uint8], lookahead_m: float) -> LaneGeometry:
        cfg = self._cfg
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        roi_top, roi_bottom = int(cfg.near_roi[0] * h), int(cfg.near_roi[1] * h) - 1
        if cfg.line_color == "auto":
            # Which track is this? The floor right in front of the car decides:
            # white paper -> dark lines; dark asphalt -> white lines.
            self.bright_lines = float(np.median(gray[roi_top:])) < 128
        else:
            self.bright_lines = cfg.line_color == "bright"
        self._sat = None
        if not self.bright_lines:                            # black tape on white paper
            mask = gray < cfg.line_threshold
            blob_mask = mask
            self._gray = gray
        else:                                                # white lines on a dark floor
            thr = cfg.bright_line_threshold if cfg.line_color == "auto" else cfg.line_threshold
            mask = gray > thr                                # FR-6
            blob_mask = mask.copy()   # lengths are measured before the color filter: where a
                                      # white edge line touches yellow paint, the filter would
                                      # cut it into dash-sized pieces
            if image.ndim == 3 and (cfg.max_line_saturation < 255 or cfg.road_max_saturation < 255):
                self._sat = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
                mask &= self._sat <= cfg.max_line_saturation  # white, not yellow / green / red paint
            # Seen inverted, the asphalt is the "paper" and the lines are dark,
            # so the paper checks below work unchanged for both kinds of track.
            self._gray = 255 - gray
        top_limit = int(cfg.lookahead_min_row * h)
        if cfg.require_dashes:
            self._find_blobs(blob_mask, h, w, roi_top, top_limit)
        far_row = int(np.clip(ground_row(lookahead_m, self._cam, w, h), top_limit, roi_top))

        if self._last_x is not None:
            points, gaps = self._track(mask, self._last_x, h, w, roi_top, top_limit)
            if cfg.require_dashes and len(points) >= cfg.min_points and gaps <= 0:
                points = []          # locked onto a solid edge line: drop it and search again
        else:
            points = []
        if len(points) < cfg.min_points:
            points = self._acquire(mask, h, w, roi_top, top_limit)
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        in_near = pts[(pts[:, 1] >= roi_top) & (pts[:, 1] <= roi_bottom)] if len(pts) else pts
        if len(in_near) < cfg.min_points:
            self._last_x = None  # lost: search again from the middle next frame, not the old spot
            return LaneGeometry(w, h, pts, None, None, None, 0.0, (roi_top, roi_bottom), far_row)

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
        return LaneGeometry(w, h, pts, coeffs, (x_near, y_near), far, slope,
                            (roi_top, roi_bottom), far_row)
