"""Sliders in the live window: change the settings that differ between boards while driving.

They are drawn in the picture itself, not made with OpenCV's own trackbars: those take the
keyboard when clicked, and X (stop) must always work. The window's thread moves them; the
pilot takes the new values at the start of its next frame, so one frame never sees half a
change. Nothing is written to the config file: ``summary`` says what to put there.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.config import AppConfig

SIDES = ("left", "both", "right")
Value = float | str


@dataclass(frozen=True)
class Slider:
    key: str                 # the setting's name in the config file
    label: str
    lo: float
    hi: float
    step: float
    section: str = "live"
    scale: float = 1.0       # shown value = setting x scale
    fmt: str = "{:.2f}"
    zero: str = ""           # shown instead of 0


SLIDERS = (
    Slider("speed_max_mps", "TOP SPEED (m/s)", 0.08, 0.25, 0.01),
    Slider("speed_min_mps", "LOWEST SPEED (m/s)", 0.07, 0.20, 0.01),
    Slider("line_contrast", "LINE DARKNESS NEEDED (low = faint lines)", 0.06, 0.30, 0.01),
    Slider("lookahead_m", "AIM AHEAD (high = smoother)", 0.04, 0.14, 0.01, scale=100, fmt="{:.0f} cm"),
    Slider("corner_turn_m", "EDGE CORNER: TURN AT", 0.0, 0.30, 0.005, scale=100, fmt="{:.1f} cm", zero="off"),
    Slider("corner_side", "EDGE CORNERS GO", 0.0, 2.0, 1.0),
    Slider("middle_gap_max_m", "LONGEST GAP IN MIDDLE LINE", 0.020, 0.100, 0.005, scale=100, fmt="{:.1f} cm"),
    Slider("half_width_min_m", "NARROWEST LANE", 0.035, 0.060, 0.0025, "lane", scale=200, fmt="{:.1f} cm"),
)
ROW_H, BAR_DY = 30, 17       # one slider: label above, bar below
KNOB, EDGE = (0, 200, 255), (110, 110, 110)


class TuningPanel:
    """``rect``: x, y, width in the window's picture; two columns of four sliders."""

    def __init__(self, cfg: AppConfig, rect: tuple[int, int, int]) -> None:
        self._lock = threading.Lock()
        self.start: dict[str, Value] = {s.key: getattr(getattr(cfg, s.section), s.key) for s in SLIDERS}
        self.values = dict(self.start)
        self._changed = False
        self._drag: Slider | None = None
        x, y, w = rect
        cw = (w - 30) // 2
        self.bars = {s.key: (x + (k // 4) * (cw + 30), y + (k % 4) * ROW_H + BAR_DY, cw)
                     for k, s in enumerate(SLIDERS)}

    # -- the mouse (window's thread) ------------------------------------------------
    def on_mouse(self, event: int, x: int, y: int, flags: int) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            for s in SLIDERS:
                bx, by, bw = self.bars[s.key]
                if bx - 8 <= x <= bx + bw + 8 and by - 9 <= y <= by + 11:
                    self._drag = s
                    self._move(s, x)
        elif event == cv2.EVENT_MOUSEMOVE and self._drag is not None:
            if flags & cv2.EVENT_FLAG_LBUTTON:
                self._move(self._drag, x)
            else:                                   # let go outside the window
                self._drag = None
        elif event == cv2.EVENT_LBUTTONUP:
            self._drag = None

    def _move(self, s: Slider, x: int) -> None:
        bx, _, bw = self.bars[s.key]
        v = s.lo + (s.hi - s.lo) * min(max((x - bx) / bw, 0.0), 1.0)
        v = min(max(round(round(v / s.step) * s.step, 4), s.lo), s.hi)
        self.set(s.key, SIDES[int(v)] if s.key == "corner_side" else v)

    def set(self, key: str, value: Value) -> None:
        with self._lock:
            if self.values[key] == value:
                return
            self.values[key] = value
            top, low = float(self.values["speed_max_mps"]), float(self.values["speed_min_mps"])
            if low > top:                           # the one being moved takes the other along
                self.values["speed_min_mps" if key == "speed_max_mps" else "speed_max_mps"] = value
            self._changed = True

    # -- the pilot (drive thread) -----------------------------------------------------
    def take(self) -> dict[str, Value] | None:
        """The new values, once after every change."""
        if not self._changed:
            return None
        with self._lock:
            self._changed = False
            return dict(self.values)

    @staticmethod
    def apply(cfg: AppConfig, values: dict[str, Value]) -> AppConfig:
        def part(name: str) -> dict[str, Value]:
            return {s.key: values[s.key] for s in SLIDERS if s.section == name}
        return replace(cfg, live=replace(cfg.live, **part("live")), lane=replace(cfg.lane, **part("lane")))  # type: ignore[arg-type]

    def summary(self) -> str:
        """The settings moved away from the config file, as lines to put there."""
        return "\n".join(f"{s.section}: {s.key}: {self.values[s.key]}" for s in SLIDERS
                         if self.values[s.key] != self.start[s.key])

    # -- drawing ------------------------------------------------------------------------
    def draw(self, canvas: npt.NDArray[np.uint8]) -> None:
        for s in SLIDERS:
            bx, by, bw = self.bars[s.key]
            v, v0 = self.values[s.key], self.start[s.key]

            def at(q: Value) -> int:
                f = float(SIDES.index(q)) if isinstance(q, str) else q
                return int(round(bx + bw * min(max((f - s.lo) / (s.hi - s.lo), 0.0), 1.0)))
            text = v.upper() if isinstance(v, str) else (
                s.zero if s.zero and v == 0 else s.fmt.format(v * s.scale))
            moved = v != v0
            cv2.putText(canvas, s.label, (bx, by - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            cv2.putText(canvas, text, (bx + bw - tw, by - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        KNOB if moved else (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(canvas, (bx, by + 1), (bx + bw, by + 1), EDGE, 3, cv2.LINE_AA)
            cv2.line(canvas, (at(v0), by - 4), (at(v0), by + 6), (160, 160, 160), 1)   # the config file's value
            cv2.circle(canvas, (at(v), by + 1), 6, KNOB, -1, cv2.LINE_AA)
