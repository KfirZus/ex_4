"""Far bend preview: hop along the dashed center line into the far floor, at full resolution.

Real runs 2026-12-16 12:31/12:34: the detector, on the 320x180 frame, tracks
the line only 4.5-12 cm ahead, while the car moves 7-14 cm during the 0.7 s
delay. A bend showed up ~0.2 s before the car was on it, and the turn landed
after it had left the board. On the 1280x720 frame the dashes of the bend
are still clear 13-20 cm ahead, where the small frame has a few rows.

Starting from the tracked near line (so it is the center line, not a side
line), this hops from dash to dash: the next dash is the nearest dash-sized
blob ahead, no more than a bend's worth to the side of the line's direction.
Long dark shapes (the solid side lines, the board's far edge and its shadow,
furniture) are not dash-sized and are never hopped onto.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.config import CameraConfig, PilotConfig
from rc_autodrive.models import FarStrip
from rc_autodrive.perception.lane import to_ground

DARK_RATIO = 0.72      # a line pixel is darker than this x the floor around it
BG_KERNEL = 61         # px (full resolution): the floor-around-it window, wider than a line
DASH_MIN_M = 0.006     # a dash is at least this long on the floor...
DASH_MAX_M = 0.05      # ...and no longer (white board: ~2-3 cm dashes)
HOP_MIN_M = 0.012      # the next dash's center is this far ahead...
HOP_MAX_M = 0.07       # ...to this far (one gap, or one dash missed)
HOP_SIDE = 1.7         # sideways at most this x the hop ahead, plus HOP_SIDE_M: up to ~60 deg a hop
HOP_SIDE_M = 0.008
PAPER_RATIO = 0.7      # the board: brighter than this x the board just ahead of the car
PAPER_AB = 12.0        # Lab color distance (a, b) to the board's color that still counts as board
PAPER_PAD = 4          # px: a dash has board this far above and below it
FAR_SX = 1.0           # read the band at full width (2.0 = half: ~5 ms instead of ~10, but it lost
                       # the small far dashes of the 12:31 bend)
NEAR_DIR_M = 0.05      # the line's direction at the far end of the tracked part, over its last 5 cm


def far_dashes(strip: FarStrip, cfg: PilotConfig, cam: CameraConfig) -> npt.NDArray[np.float64]:
    """Floor centers (forward, left) of the dash-sized dark blobs in the far band."""
    fw, fh = strip.full_size
    top = max(int(cfg.far_band[0] * fh), strip.row0)
    bottom = min(int(cfg.far_band[1] * fh), strip.row0 + strip.image.shape[0])
    if bottom - top < 3:
        return np.empty((0, 2))
    band = strip.image[top - strip.row0:bottom - strip.row0]
    # Half the width: the rows (distance) are what the small frame lacks; this halves the time
    sx = FAR_SX if band.shape[1] >= 960 else 1.0
    if sx != 1.0:
        band = cv2.resize(band, (int(band.shape[1] / sx), band.shape[0]), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY) if band.ndim == 3 else band
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    bg = cv2.dilate(gray, cv2.getStructuringElement(cv2.MORPH_RECT, (int(BG_KERNEL / sx) | 1, 3)))
    mask = (gray.astype(np.float32) < DARK_RATIO * bg.astype(np.float32)).astype(np.uint8)
    # The board: bright like the board just ahead of the car, gaps of a dash closed.
    # Beyond the board's far edge the floor is darker (real board 2026-12-16:
    # 80 against 115-150), and the edge with its shadow breaks into dash-sized
    # specks that the line must not be followed onto.
    near_rows = max(3, mask.shape[0] // 5)
    ref = float(np.median(gray[-near_rows:]))
    paper = gray > PAPER_RATIO * ref
    if band.ndim == 3:
        # ...and of the board's color: the floor tiles beyond it are as bright
        # in places, but brown (Lab a/b 10-25 away from the white board's)
        lab = cv2.cvtColor(band, cv2.COLOR_BGR2LAB)
        ab = lab[:, :, 1:].astype(np.float32)
        ref_ab = np.median(ab[-near_rows:].reshape(-1, 2), axis=0)
        paper &= np.hypot(ab[:, :, 0] - ref_ab[0], ab[:, :, 1] - ref_ab[1]) < PAPER_AB
    paper = cv2.morphologyEx(paper.astype(np.uint8), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (int(25 / sx) | 1, 31)))
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.empty((0, 2))
    x, y, w, h, area = (stats[1:, i] for i in range(5))
    cents = cents[1:]
    hb = mask.shape[0]
    keep = (area >= 6) & (y > 0) & (y + h < hb)                 # cut by the band: not whole
    cx = np.clip(cents[:, 0].astype(int), 0, mask.shape[1] - 1)
    keep &= paper[np.maximum(0, y - PAPER_PAD), cx] > 0          # board above and below it
    keep &= paper[np.minimum(hb - 1, y + h + PAPER_PAD), cx] > 0
    if not keep.any():
        return np.empty((0, 2))
    x, y, w, h, cents = x[keep], y[keep], w[keep], h[keep], cents[keep]
    x0, x1 = x * sx, (x + w) * sx
    y0, y1 = y + top, y + h + top
    corners = np.concatenate([np.stack([x0, y1], 1), np.stack([x1, y1], 1),
                              np.stack([x0, y0], 1), np.stack([x1, y0], 1)]).astype(np.float64)
    g = to_ground(corners, cam, fw, fh)
    if len(g) != len(corners):                                   # a row at the horizon: not floor
        return np.empty((0, 2))
    g = g.reshape(4, -1, 2)
    size = np.hypot(*(g.max(axis=0) - g.min(axis=0)).T)
    ok = (size >= DASH_MIN_M) & (size <= DASH_MAX_M)
    if not ok.any():
        return np.empty((0, 2))
    c = np.stack([cents[ok, 0] * sx, cents[ok, 1] + top], 1).astype(np.float64)
    return to_ground(c, cam, fw, fh)


def extend_far(near: npt.NDArray[np.float64], strip: FarStrip, cfg: PilotConfig,
               cam: CameraConfig) -> npt.NDArray[np.float64]:
    """Floor points (forward, left) of the dashes beyond ``near``, the tracked line's floor points."""
    if len(near) < 4:
        return np.empty((0, 2))
    near = near[np.argsort(near[:, 0])]
    end = near[-1]
    tail = near[near[:, 0] >= end[0] - NEAR_DIR_M]
    if len(tail) < 3 or np.ptp(tail[:, 0]) < 0.01:
        return np.empty((0, 2))
    slope = float(np.polyfit(tail[:, 0], tail[:, 1], 1)[0])
    d = np.array([1.0, slope]) / math.hypot(1.0, slope)
    dashes = far_dashes(strip, cfg, cam)
    if not len(dashes):
        return np.empty((0, 2))
    out: list[npt.NDArray[np.float64]] = []
    used = np.zeros(len(dashes), bool)
    p, k = end.astype(float), -1
    while True:
        k, d = _best_hop(dashes, used, p, d, cfg.far_max_m)
        if k < 0:
            break
        used[k] = True
        p = dashes[k].astype(float)
        out.append(p)
    return np.array(out) if out else np.empty((0, 2))


def _hops(dashes: npt.NDArray[np.float64], used: npt.NDArray[np.bool_], p: npt.NDArray[np.float64],
          d: npt.NDArray[np.float64], far_max_m: float) -> npt.NDArray[np.intp]:
    """Dashes the line can go on to from ``p`` heading ``d``: ahead, within HOP_MAX_M, turning <= ~60 deg."""
    rel = dashes - p
    dist = np.hypot(rel[:, 0], rel[:, 1])
    ahead = rel @ d
    side = np.abs(rel @ np.array([-d[1], d[0]]))
    ok = (~used & (dist >= HOP_MIN_M) & (dist <= HOP_MAX_M) & (ahead > 0)
          & (side <= HOP_SIDE * ahead + HOP_SIDE_M) & (dashes[:, 0] <= far_max_m))
    return np.flatnonzero(ok)


def _turn(d: npt.NDArray[np.float64], p: npt.NDArray[np.float64],
          q: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    step = (q - p) / max(float(np.hypot(*(q - p))), 1e-6)
    n = 0.4 * d + 0.6 * step                                    # turn with the line, smoothly
    return n / float(np.hypot(*n))


def _best_hop(dashes: npt.NDArray[np.float64], used: npt.NDArray[np.bool_], p: npt.NDArray[np.float64],
              d: npt.NDArray[np.float64], far_max_m: float) -> tuple[int, npt.NDArray[np.float64]]:
    """The next dash: of those in reach, the one that starts the longest run of dashes
    (a lone dark speck beside the line starts none), nearest first on a tie.

    In the sharp right bend of 2026-12-16 12:31 the bend's dashes ran almost
    sideways, and a speck on the left was as near as the first of them."""
    best, best_key, best_d = -1, (-1, 0.0), d
    for k in _hops(dashes, used, p, d, far_max_m):
        u = used.copy()
        u[k] = True
        q, dd, n = dashes[k], _turn(d, p, dashes[k]), 0
        while n < 4:                                            # greedy look-ahead
            nxt = _hops(dashes, u, q, dd, far_max_m)
            if not len(nxt):
                break
            j = int(nxt[np.argmin(np.hypot(*(dashes[nxt] - q).T))])
            u[j] = True
            dd, q, n = _turn(dd, q, dashes[j]), dashes[j], n + 1
        key = (n, -float(np.hypot(*(dashes[k] - p))))
        if key > best_key:
            best, best_key, best_d = int(k), key, _turn(d, p, dashes[k])
    return best, best_d
