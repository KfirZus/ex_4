"""Overlay: the lane center in yellow plus wheel % and speed (SRS REC-1).

Also draws both ROIs, the near and far points and the frame center, so a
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
MAGENTA = (255, 0, 255)      # guardrail: the side line being followed, and the label
ORANGE = (0, 140, 255)       # guardrail: the path it steers along (the lane middle beside that line)


def draw_overlay(image: npt.NDArray[np.uint8], geo: LaneGeometry | None,
                 command: DriveCommand, extra: list[str] | None = None,
                 scale: int = 2, debug: dict | None = None) -> npt.NDArray[np.uint8]:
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
        if geo.near is not None:
            cv2.circle(out, p(*geo.near), 6, GREEN, -1, cv2.LINE_AA)
        if geo.far is not None:
            cv2.circle(out, p(*geo.far), 6, RED, -1, cv2.LINE_AA)
            if geo.near is not None:
                cv2.line(out, p(*geo.near), p(*geo.far), RED, 1, cv2.LINE_AA)

    if debug and debug.get("edge"):
        # Guardrail (pilot.edge_fallback): no center line; steering by a solid side line.
        for key, color, width in (("guard_edge_px", MAGENTA, 4), ("guard_path_px", ORANGE, 2)):
            pts = np.asarray(debug.get(key, ()), np.float64).reshape(-1, 2)
            if len(pts) >= 2:
                poly = (pts * scale).round().astype(np.int32)
                cv2.polylines(out, [poly], False, color, width, cv2.LINE_AA)
        label = "GUARDRAIL: steering by the side line"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        x0 = out.shape[1] - tw - 16
        cv2.rectangle(out, (x0 - 6, 8), (x0 + tw + 6, 16 + th + 6), MAGENTA, -1)
        cv2.putText(out, label, (x0, 14 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.rectangle(out, (2, 2), (out.shape[1] - 3, out.shape[0] - 3), MAGENTA, 4)   # frame border

    lines = [f"wheel {command.steering:.0f}%   speed {command.speed:.0f}%"] + (extra or [])
    for i, text in enumerate(lines):
        org = (10, 28 + 26 * i)
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 2, cv2.LINE_AA)
    return np.asarray(out, np.uint8)
