"""Driver view (milestone 9): one picture that shows what the pilot sees and why it moves.

Drawn the same way live, in the sim and into every scenario video:

* camera frame: the lane the pilot found drawn on the picture (middle green, left
  side blue, right side orange), the steering target as a red dot;
* bird's-eye panel: every line pixel colored by its class (middle green, left blue,
  right orange, off-board magenta, other stretches gray), the board edge shaded,
  the car, the target and the planned arc;
* banner: confidence in large letters (FULL green, MIDDLE ONLY / SIDES ONLY yellow,
  WEAK orange, SAFE STOP red) with the reasons;
* cycle bar: settle, capture, plan, steer, go, with the current one lit;
* numbers: offset, heading, lane width, wheel and throttle, stops, seconds per stop;
* stop strip: the last 30 stops as ticks colored by confidence.
"""

from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.camera.model import CameraModel
from rc_autodrive.config import AppConfig
from rc_autodrive.perception.classify import Cls, Level

Image = npt.NDArray[np.uint8]

GREEN, BLUE, ORANGE = (60, 200, 60), (230, 130, 40), (30, 140, 250)
MAGENTA, GRAY, RED, YELLOW = (220, 60, 220), (150, 150, 150), (40, 40, 230), (40, 220, 240)
LEVEL_COLOR = {Level.FULL: GREEN, Level.MIDDLE_ONLY: YELLOW, Level.SIDES_ONLY: YELLOW,
               Level.WEAK: (30, 150, 255), Level.NONE: RED}
CLS_COLOR = {Cls.MIDDLE: GREEN, Cls.SIDE_LEFT: BLUE, Cls.SIDE_RIGHT: ORANGE,
             Cls.OFF_BOARD: MAGENTA, Cls.OTHER: GRAY}
PANEL_H = 360
PANEL_W = 473          # the 50 x 38 cm top view at this height
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(img: Image, s: str, org: tuple[int, int], scale: float = 0.5,
          color: tuple[int, int, int] = (255, 255, 255), thick: int = 1) -> None:
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def render_view(image: Image, view, cfg: AppConfig) -> Image:
    """``view``: the pilot's ViewState. Returns a new BGR picture."""
    cam = cv2.resize(image, (640, PANEL_H))
    est = view.est
    fused = view.fused
    model = CameraModel(replace(cfg.camera, width_px=cam.shape[1], height_px=cam.shape[0]))
    if est is not None:
        for curve, col in ((est.left, BLUE), (est.right, ORANGE), (est.middle, GREEN)):
            uv, ok = model.ground_to_pixel(curve)
            ok &= model.in_image(uv)
            pts = np.rint(uv[ok]).astype(np.int32)
            if len(pts) > 1:
                cv2.polylines(cam, [pts], False, col, 2, cv2.LINE_AA)
    if view.target is not None:
        uv, ok = model.ground_to_pixel(np.array([view.target]))
        if ok[0]:
            cv2.circle(cam, tuple(int(v) for v in uv[0]), 7, RED, -1, cv2.LINE_AA)
    bev = _bev_panel(view, cfg)
    top = np.hstack([cam, bev])
    w = top.shape[1]
    # banner
    level = fused.level if fused is not None else None
    stopped = view.phase.value == "safe stop"
    banner = np.zeros((44, w, 3), np.uint8)
    name = "SAFE STOP" if stopped else (level.name.replace("_", " ") if level is not None else "STARTING")
    col = RED if stopped else (LEVEL_COLOR.get(level, GRAY) if level is not None else GRAY)
    banner[:] = (30, 30, 30)
    cv2.rectangle(banner, (0, 0), (210, 43), col, -1)
    _text(banner, name, (8, 31), 0.85, (255, 255, 255), 2)
    reasons = "; ".join(fused.reasons) if fused is not None and fused.reasons else ""
    if fused is not None and fused.est is not None and not reasons:
        reasons = "middle and side lines agree"
    _text(banner, reasons[:110], (222, 28), 0.55)
    # cycle bar + numbers + stop strip
    bar = np.full((64, w, 3), 30, np.uint8)
    phases = ("settle", "capture", "plan", "steer", "go")
    for i, p in enumerate(phases):
        x0 = 8 + i * 92
        on = view.phase.value == p
        cv2.rectangle(bar, (x0, 6), (x0 + 86, 28), YELLOW if on else (70, 70, 70), -1)
        _text(bar, p + (f" {view.phase_t:.1f}" if on else ""), (x0 + 6, 23), 0.45,
              (0, 0, 0) if on else (200, 200, 200))
    nums = []
    if fused is not None and fused.est is not None:
        e = fused.est
        nums += [f"offset {e.offset_m * 100:+.1f} cm", f"heading {math.degrees(e.heading_err_rad):+.0f} deg",
                 f"lane {2 * e.w * 100:.1f} cm"]
    c = view.command
    nums += [f"wheel {c.steering:.0f}", f"throttle {c.speed:.0f}%", f"stops {len(view.stops)}"]
    if len(view.stops) > 1:
        nums.append(f"{np.mean([s.cycle_s for s in view.stops[-10:]]):.1f} s/stop")
    _text(bar, "   ".join(nums), (8, 52), 0.5)
    x = w - 8 - 30 * 9
    for s in view.stops[-30:]:
        cv2.rectangle(bar, (x, 8), (x + 6, 26), LEVEL_COLOR.get(s.level, GRAY), -1)
        x += 9
    return np.vstack([banner, top, bar])


def _bev_panel(view, cfg: AppConfig) -> Image:
    cand, est = view.cand, view.est
    if cand is None:
        return np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
    g = np.clip(cand.gray, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    off = ~cand.board
    img[off] = (img[off] * 0.35).astype(np.uint8)
    if est is not None and est.labels is not None:
        for k, col in CLS_COLOR.items():
            img[est.labels == k] = col
    else:
        img[cand.lines] = GRAY
    img[cand.off_lines] = MAGENTA
    scale = PANEL_H / img.shape[0]
    img = cv2.resize(img, (PANEL_W, PANEL_H), interpolation=cv2.INTER_NEAREST)
    res = 0.002 / scale
    x_far = 0.42
    y_half = img.shape[1] * res / 2

    def px(p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float64).reshape(-1, 2)
        return np.stack([(y_half - p[:, 1]) / res, (x_far - p[:, 0]) / res], 1)

    if est is not None:
        for curve, col in ((est.left, BLUE), (est.right, ORANGE), (est.middle, GREEN)):
            cv2.polylines(img, [np.rint(px(curve)).astype(np.int32)], False, col, 1, cv2.LINE_AA)
    # car (outline reaching up to the view's near edge) and the planned arc
    car = np.array([[0.04, 0.045], [0.04, -0.045], [-0.12, -0.045], [-0.12, 0.045]])
    cv2.polylines(img, [np.rint(px(car)).astype(np.int32)], True, (255, 255, 255), 1)
    if view.move is not None:
        k = view.move.curvature
        s = np.linspace(0, view.move.distance_m, 30)
        if abs(k) < 1e-6:
            arc = np.stack([s, 0 * s], 1)
        else:
            arc = np.stack([np.sin(k * s) / k, (1 - np.cos(k * s)) / k], 1)
        cv2.polylines(img, [np.rint(px(arc)).astype(np.int32)], False, YELLOW, 2, cv2.LINE_AA)
    if view.target is not None:
        cv2.circle(img, tuple(int(v) for v in np.rint(px(view.target))[0]), 6, RED, -1)
    _text(img, "top view", (6, 18), 0.45)
    return img
