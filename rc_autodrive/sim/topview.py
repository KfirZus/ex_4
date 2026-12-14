"""Overhead (bird's-eye) video of a simulator run: the board from above, the car
as a rectangle of the real car's size, and the path it drove.

Simulator only; the real car has no overhead camera. ``benchmark --video``
writes it as top.mp4 beside the car's own camera video.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.sim.track import Track

CAR_LENGTH_M = 0.068   # used when the track names no vehicle file (WLtoys 6401-C spec)
CAR_WIDTH_M = 0.032


class TopView:
    def __init__(self, track: Track, m_per_px: float = 0.002, margin_m: float = 0.05,
                 car_length_m: float | None = None, car_width_m: float | None = None) -> None:
        self.track = track
        self.mpp = m_per_px
        if track.mat_rect is not None:
            x0, y0, x1, y1 = track.mat_rect
        else:
            x0, y0 = track.center.min(axis=0) - track.half_width_m
            x1, y1 = track.center.max(axis=0) + track.half_width_m
        self.x0, self.y1 = float(x0) - margin_m, float(y1) + margin_m
        w = int(math.ceil((x1 - x0 + 2 * margin_m) / m_per_px)) // 2 * 2   # even sizes for the video codec
        h = int(math.ceil((y1 - y0 + 2 * margin_m) / m_per_px)) // 2 * 2
        self.size = (w, h)
        # the track texture, resampled to this view once
        ox, oy = track.origin
        u, v = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)
        wx = self.x0 + u * m_per_px
        wy = self.y1 - v * m_per_px
        mx = ((wx - ox) / track.m_per_px).astype(np.float32)
        my = ((oy - wy) / track.m_per_px).astype(np.float32)
        tex = track.texture
        if m_per_px > 1.5 * track.m_per_px:   # shrink first so thin lines do not alias away
            f = track.m_per_px / m_per_px
            tex = cv2.resize(tex, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            mx, my = mx * f, my * f
        self.background = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        self.car_len = car_length_m or CAR_LENGTH_M
        self.car_wid = car_width_m or CAR_WIDTH_M
        self.trail: list[tuple[int, int]] = []

    def px(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.x0) / self.mpp, (self.y1 - y) / self.mpp

    def render(self, x: float, y: float, yaw: float, off_track: bool = False,
               text: str | None = None) -> npt.NDArray[np.uint8]:
        img = self.background.copy()
        p = self.px(x, y)
        self.trail.append((int(round(p[0] * 4)), int(round(p[1] * 4))))
        if len(self.trail) > 1:
            cv2.polylines(img, [np.array(self.trail, np.int32)], False, (0, 160, 0), 1, cv2.LINE_AA, 2)
        c, s = math.cos(yaw), math.sin(yaw)
        hl, hw = self.car_len / 2, self.car_wid / 2
        corners = [(hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)]
        poly = [self.px(x + c * f - s * l, y + s * f + c * l) for f, l in corners]
        pts = np.round(np.array(poly) * 4).astype(np.int32)
        cv2.fillPoly(img, [pts], (0, 0, 255) if off_track else (0, 200, 255), cv2.LINE_AA, 2)
        nose = self.px(x + c * hl, y + s * hl)
        cv2.circle(img, (int(nose[0]), int(nose[1])), 2, (0, 0, 0), -1, cv2.LINE_AA)
        if text:
            cv2.putText(img, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        return img
