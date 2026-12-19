"""Fusion of the still frames of one stop, plus the sanity checks (milestone 8).

A decision needs agreement: the frames of a stop must give the same lane, otherwise
the pilot takes no step (lesson: single-frame flips to full lock inside a bend).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.config import LaneConfig, StepperConfig
from rc_autodrive.perception.candidates import Candidates
from rc_autodrive.perception.classify import LaneEstimate, Level


def stillness(a: npt.NDArray[np.uint8], b: npt.NDArray[np.uint8]) -> float:
    """Mean gray change between two frames (floor half only, small copies)."""
    def small(img: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
        g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g = g[g.shape[0] // 2:]
        return cv2.resize(g, (80, 22), interpolation=cv2.INTER_AREA).astype(np.float32)
    return float(np.mean(np.abs(small(a) - small(b))))


@dataclass
class Fused:
    est: LaneEstimate | None
    level: Level
    reasons: list[str] = field(default_factory=list)
    spread_m: float = 0.0
    edge_ahead_m: float | None = None


def fuse(ests: list[LaneEstimate | None], cands: list[Candidates], lane: LaneConfig,
         st: StepperConfig) -> Fused:
    good = [e for e in ests if e is not None and e.level > Level.NONE]
    if not good:
        return Fused(None, Level.NONE, ["no lane in any frame"])
    # agreement: the frames' middle lines (their near 15 cm), not the extrapolated offset,
    # which is unstable when the line starts sideways in a corner
    from rc_autodrive.perception.classify import _dist_to_polyline
    def near(e: LaneEstimate) -> np.ndarray:
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(e.middle, axis=0).T))])
        return e.middle[s <= 0.15]
    n = len(good)
    gaps = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j and len(good[j].middle) > 1:
                gaps[i, j] = float(np.median(_dist_to_polyline(near(good[i]), good[j].middle)))
    sym = np.maximum(gaps, gaps.T)
    # the frame most others agree with; the frames that do not are outvoted
    agree = (sym <= st.frames_agree_m).sum(1)
    best = int(np.lexsort((gaps.sum(1), -agree))[0])
    pick = good[best]
    ok = sym[best] <= st.frames_agree_m
    spread = float(sym[np.ix_(ok, ok)].max()) if ok.sum() > 1 else 0.0
    outvoted = int(n - ok.sum())
    level = min(e.level for e in good) if len(good) == len(ests) else min(
        Level.WEAK, min(e.level for e in good))
    reasons = list(pick.reasons)
    if len(good) < len(ests):
        reasons.append(f"lane seen in {len(good)} of {len(ests)} frames")
    if n > 1 and ok.sum() * 2 <= n:
        reasons.append(f"frames disagree by {float(sym.max()) * 100:.1f} cm")
        level = min(level, Level.WEAK)
    elif outvoted:
        reasons.append(f"{outvoted} of {n} frames outvoted")
    if not lane.half_width_min_m - 1e-6 <= pick.w <= lane.half_width_max_m + 1e-6:
        reasons.append(f"lane width {2 * pick.w * 100:.1f} cm out of range")
        level = min(level, Level.WEAK)
    if abs(pick.offset_m) > st.offset_max_m:
        reasons.append(f"{pick.offset_m * 100:+.1f} cm from the middle")
    if abs(math.degrees(pick.heading_err_rad)) > st.heading_max_deg:
        reasons.append(f"turned {math.degrees(pick.heading_err_rad):+.0f} deg to the middle")
    return Fused(pick, level, reasons, spread)
