"""Dashed center-line detection (SRS 4.2).

Classic image processing only (SRS 2.5): a brightness threshold, then the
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


class CenterLineDetector:
    def __init__(self, cfg: PilotConfig, cam: CameraConfig) -> None:
        self._cfg = cfg
        self._cam = cam
        self._last_x: float | None = None

    def reset(self) -> None:
        self._last_x = None

    def detect(self, image: npt.NDArray[np.uint8], lookahead_m: float) -> LaneGeometry:
        cfg = self._cfg
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        mask = gray > cfg.line_threshold                     # FR-6
        roi_top, roi_bottom = int(cfg.near_roi[0] * h), int(cfg.near_roi[1] * h) - 1
        top_limit = int(cfg.lookahead_min_row * h)
        far_row = int(np.clip(ground_row(lookahead_m, self._cam, w, h), top_limit, roi_top))

        expected = self._last_x if self._last_x is not None else w / 2
        points: list[tuple[float, float]] = []
        missed = 0
        max_run = w // 4
        for y in range(h - 1, top_limit - 1, -2):
            xs = np.flatnonzero(mask[y])
            best: float | None = None
            if xs.size:
                splits = np.flatnonzero(np.diff(xs) > 1) + 1
                limit = cfg.max_jump_px + 2.0 * missed
                for run in np.split(xs, splits):
                    if run.size > max_run:
                        continue
                    cx = float(run.mean())
                    if abs(cx - expected) <= limit and (best is None or abs(cx - expected) < abs(best - expected)):
                        best = cx
            if best is None:
                missed += 1
                if not points and y < roi_top:  # nothing at all in the near ROI
                    break
                if missed > 40:
                    break
                continue
            points.append((best, float(y)))
            expected = best
            missed = 0

        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        in_near = pts[(pts[:, 1] >= roi_top) & (pts[:, 1] <= roi_bottom)] if len(pts) else pts
        if len(in_near) < cfg.min_points:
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
