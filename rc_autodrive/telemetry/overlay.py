"""Overlay: the lane center in yellow plus wheel % and speed (SRS REC-1).

Also draws both ROIs, the near and far points, the solid edge lines
(magenta) and the frame center, so a
student can see what the car "sees" (NFR-9). Works on any frame: simulator,
recorded FPV video or the live car.
"""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.models import DriveCommand
from rc_autodrive.perception.lane import LaneGeometry

YELLOW = (0, 255, 255)
GREEN = (0, 220, 0)
RED = (0, 0, 255)
CYAN = (255, 200, 0)
GRAY = (160, 160, 160)
MAGENTA = (255, 0, 255)


def draw_overlay(image: npt.NDArray[np.uint8], geo: LaneGeometry | None,
                 command: DriveCommand, extra: list[str] | None = None,
                 scale: int = 2) -> npt.NDArray[np.uint8]:
    """Return an enlarged copy of ``image`` with the overlay drawn on it."""
    h, w = image.shape[:2]
    out = cv2.resize(image, (w * scale, h * scale), interpolation=cv2.INTER_LINEAR)

    def p(x: float, y: float) -> tuple[int, int]:
        return int(round(x * scale)), int(round(y * scale))

    cv2.line(out, p(w / 2, h * 0.3), p(w / 2, h), GRAY, 1, cv2.LINE_AA)
    if geo is not None:
        top, bottom = geo.near_roi
        cv2.rectangle(out, p(1, top), p(w - 2, bottom), CYAN, 1)
        cv2.line(out, p(0, geo.far_row), p(w, geo.far_row), CYAN, 1, cv2.LINE_AA)
        if geo.coeffs is not None and len(geo.points):
            ys = np.linspace(geo.points[:, 1].min(), h - 1, 40)
            xs = np.polyval(geo.coeffs, ys)
            pts = np.stack([xs * scale, ys * scale], axis=1).round().astype(np.int32)
            cv2.polylines(out, [pts], False, YELLOW, 3, cv2.LINE_AA)
        for edge in (geo.left_edge, geo.right_edge):      # the solid edge lines, in magenta
            if len(edge) >= 2:
                pts = (edge * scale).round().astype(np.int32)
                cv2.polylines(out, [pts], False, MAGENTA, 2, cv2.LINE_AA)
        if geo.near is not None:
            cv2.circle(out, p(*geo.near), 6, GREEN, -1, cv2.LINE_AA)
        if geo.far is not None:
            cv2.circle(out, p(*geo.far), 6, RED, -1, cv2.LINE_AA)
            if geo.near is not None:
                cv2.line(out, p(*geo.near), p(*geo.far), RED, 1, cv2.LINE_AA)

    lines = [f"wheel {command.steering:.0f}%   speed {command.speed:.0f}%"] + (extra or [])
    for i, text in enumerate(lines):
        org = (10, 28 + 26 * i)
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 2, cv2.LINE_AA)
    return np.asarray(out, np.uint8)
