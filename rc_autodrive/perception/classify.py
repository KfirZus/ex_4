"""Three-class labels: which line is the middle, which a side, what is off the board
(milestone 7).

A line never gets its class from one feature, and never from "closest to the image
center" (lesson: in bends the middle dashes ran onto a side line). The lane is found
as a whole: a template of three parallel curves, the middle at 0 and the sides at
+-w, is laid on the line picture where it explains the most line pixels at once.

1. Start: near the car (6-18 cm ahead) every lateral offset, heading, bend and width
   is tried; the best template wins. A side line can only be explained as a side when
   the middle dashes (or the other side) sit at the right distance from it.
2. March: from there the template walks forward 1 cm at a time, each time choosing
   the bend (any radius down to 3.3 cm) that keeps all three curves on lines. This
   follows a 90-degree corner of the middle line, and other parts of the track seen
   further away do not pull it off, because it only ever extends what it already has.
3. Labels: line pixels on the middle curve are MIDDLE, on the left/right curves SIDE,
   off the board OFF_BOARD, the rest OTHER (another stretch of the track, or noise).

Car frame: x forward, y left. Offsets: + = left.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.config import LaneConfig
from rc_autodrive.perception.birdseye import BirdsEyeView
from rc_autodrive.perception.candidates import Candidates

FloatArray = npt.NDArray[np.float64]
SIGMA_M = 0.004            # how close a template point must be to a line to count
X_START = 0.06             # the sides come into view about 6 cm ahead
INIT_LEN = 0.06
SIDE_BIAS = 3.0        # a lane read off one side line only must win clearly
K_PENALTY = 0.15          # init score points per 1/m of bend: straight wins a tie
STEP_M = 0.01
WINDOW_M = 0.05
MAX_LEN = 0.36


class Cls(IntEnum):
    NONE = 0
    MIDDLE = 1
    SIDE_LEFT = 2
    SIDE_RIGHT = 3
    OFF_BOARD = 4
    OTHER = 5


class Level(IntEnum):
    """How much evidence the stop has (plan, section 3)."""
    NONE = 0
    WEAK = 1
    MEMORY = 2          # lane out of sight (deep in a corner): the line seen at the last stop
    SIDES_ONLY = 3
    MIDDLE_ONLY = 4
    FULL = 5


@dataclass
class LaneEstimate:
    middle: FloatArray                 # (N, 2) car frame, from about 6 cm ahead outward
    left: FloatArray
    right: FloatArray
    heading: FloatArray                # middle-line heading per point (rad, car frame)
    w: float                           # half the road width
    offset_m: float                    # car from the middle line, + = car left of it
    heading_err_rad: float             # car heading minus the middle line's, + = turned left
    mid_ev: float                      # share of the near middle with a dash on it (dashed: ~0.4)
    left_ev: float                     # share of the near left side seen as a line
    right_ev: float
    score: float
    level: Level
    reasons: list[str] = field(default_factory=list)
    labels: npt.NDArray[np.uint8] | None = None    # per grid cell Cls (line pixels only)
    end_in_view: bool = False   # the middle line stops where the board is still in view:
                                # a dash gap, or a corner the line turns away in

    def point_at(self, s_m: float) -> FloatArray:
        """The middle line point ``s_m`` along it from its first point."""
        seg = np.linalg.norm(np.diff(self.middle, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        s_m = min(max(s_m, 0.0), float(s[-1]))
        return np.array([np.interp(s_m, s, self.middle[:, 0]), np.interp(s_m, s, self.middle[:, 1])])

    @property
    def length_m(self) -> float:
        return float(np.linalg.norm(np.diff(self.middle, axis=0), axis=1).sum())


def _arc(y0: FloatArray, th0: FloatArray, k: FloatArray, s: FloatArray, x0: float
         ) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Points of arcs starting at (x0, y0) with heading th0 and curvature k, at lengths s.
    Arrays broadcast: hypotheses on the leading axes, s on the last."""
    th = th0[..., None] + k[..., None] * s
    small = np.abs(k[..., None]) < 1e-6
    ks = np.where(small, 1.0, k[..., None])
    x = np.where(small, x0 + s * np.cos(th0[..., None]),
                 x0 + (np.sin(th) - np.sin(th0[..., None])) / ks)
    y = np.where(small, y0[..., None] + s * np.sin(th0[..., None]),
                 y0[..., None] - (np.cos(th) - np.cos(th0[..., None])) / ks)
    return x, y, th


class LaneFinder:
    def __init__(self, eye: BirdsEyeView, lane: LaneConfig) -> None:
        self.eye = eye
        self.lane = lane
        self.ws = np.arange(lane.half_width_min_m, lane.half_width_max_m + 1e-9, 0.005)
        self._flat: dict[tuple[int, int], tuple] = {}

    # -- evidence ------------------------------------------------------------------------
    def _evidence(self, cand: Candidates) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
        free = (~cand.lines).astype(np.uint8)
        dist = cv2.distanceTransform(free, cv2.DIST_L2, 3) * self.eye.res
        ev = np.exp(-0.5 * np.minimum(dist / SIGMA_M, 10.0) ** 2).astype(np.float32)
        seen = self.eye.valid & cand.board & ~cand.glare
        self._offb = (self.eye.valid & ~cand.board).astype(np.float32)
        return ev, seen

    def _sample(self, ev: npt.NDArray[np.float32], seen: npt.NDArray[np.bool_],
                x: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Evidence and visibility at points (x, y): 0 outside the grid or where unseen.
        (Flat lookups into cached copies with a zero cell for 'outside': this runs some
        thousand times per frame.)"""
        rows, cols = ev.shape
        key = (id(ev), id(seen))
        hit = self._flat.get(key)
        if hit is None or hit[0] is not ev or hit[1] is not seen:
            vis = seen.ravel()
            hit = (ev, seen, np.append(np.where(vis, ev.ravel(), 0.0), 0.0),
                   np.append(vis.astype(np.float64), 0.0))
            self._flat[key] = hit          # keeps ev / seen alive, so ids are not reused
        flat = hit[2:]
        r = np.rint((self.eye.x_far - x) * (1.0 / self.eye.res)).astype(np.int64)
        c = np.rint((self.eye.y_half - y) * (1.0 / self.eye.res)).astype(np.int64)
        idx = r * cols + c
        out = (r < 0) | (r >= rows) | (c < 0) | (c >= cols)
        idx[out] = rows * cols
        return flat[0][idx], flat[1][idx]

    def _score(self, ev, seen, y0, th0, k, w, s, x0, mid_weight=1.0, dashed=False):
        x, y, th = _arc(y0, th0, k, s, x0)
        nx, ny = -np.sin(th), np.cos(th)
        wl = w[..., None]
        em, vm = self._sample(ev, seen, x, y)
        el, vl = self._sample(ev, seen, x + wl * nx, y + wl * ny)
        er, vr = self._sample(ev, seen, x - wl * nx, y - wl * ny)
        sc = el.sum(-1) + er.sum(-1) + mid_weight * em.sum(-1)
        # the whole lane lies on the board: floor just outside a side line means the
        # template is shifted (a side line is at most ~5 cm from the board edge, but the
        # middle never is)
        wi = wl - 0.012
        ol, _ = self._sample(self._offb, self.eye.valid, x + wi * nx, y + wi * ny)
        orr, _ = self._sample(self._offb, self.eye.valid, x - wi * nx, y - wi * ny)
        om, _ = self._sample(self._offb, self.eye.valid, x, y)
        sc = sc - 2.0 * (ol.sum(-1) + orr.sum(-1) + om.sum(-1))
        if dashed:
            # the middle line is dashed (about 40 % painted): a solid line under the middle
            # template means the template sits on a side line
            frac = em.sum(-1) / np.maximum(vm.sum(-1), 1.0)
            sc = sc - 3.0 * np.maximum(frac - 0.7, 0.0) * vm.sum(-1)
        return sc, (em, vm, el, vl, er, vr), (x, y, th)

    # -- the whole fit -------------------------------------------------------------------
    def find(self, cand: Candidates, prior: FloatArray | None = None) -> LaneEstimate | None:
        """``prior``: where the middle line should be (car frame points), from the last
        stop moved by the planned move. It only breaks near-ties."""
        ev, seen = self._evidence(cand)
        s = np.arange(0.0, INIT_LEN + 1e-9, 0.005)
        w_coarse = np.unique(np.clip(np.array([self.ws[0], self.ws.mean(), self.ws[-1]]),
                                     self.ws[0], self.ws[-1]))
        y_p = th_p = None
        if prior is not None and len(prior) > 2:
            y_p, th_p = _at_x(prior, X_START)
        th_grid = np.arange(-75, 76, 5)
        Y, T, K, W = np.meshgrid(np.arange(-0.07, 0.0701, 0.005), np.radians(th_grid),
                                 np.array([-20.0, -10.0, 0.0, 10.0, 20.0]), w_coarse,
                                 indexing="ij")
        sc, _, _ = self._score(ev, seen, Y.ravel(), T.ravel(), K.ravel(), W.ravel(), s, X_START, dashed=True)
        sc = sc - K_PENALTY * np.abs(K.ravel()) - 3.0 * np.abs(T.ravel())
        if y_p is not None:
            sc = sc - 1.0 * np.abs(Y.ravel() - y_p) / 0.01 - 1.0 * np.abs(T.ravel() - th_p) / math.radians(10)
        i = int(np.argmax(sc))
        best = (Y.ravel()[i], T.ravel()[i], K.ravel()[i], W.ravel()[i])
        Y2, T2, K2, W2 = np.meshgrid(best[0] + np.arange(-0.004, 0.00401, 0.001),
                                     best[1] + np.radians(np.arange(-4, 4.1, 1)),
                                     best[2] + np.array([-5.0, -2.5, 0.0, 2.5, 5.0]),
                                     np.clip(best[3] + np.arange(-0.01, 0.01001, 0.0025),
                                             self.lane.half_width_min_m, self.lane.half_width_max_m),
                                     indexing="ij")
        sc2, _, _ = self._score(ev, seen, Y2.ravel(), T2.ravel(), K2.ravel(), W2.ravel(), s, X_START, dashed=True)
        sc2 = sc2 - K_PENALTY * np.abs(K2.ravel()) - 3.0 * np.abs(T2.ravel())
        if y_p is not None:
            sc2 = sc2 - 1.0 * np.abs(Y2.ravel() - y_p) / 0.01 - 1.0 * np.abs(T2.ravel() - th_p) / math.radians(10)
        j = int(np.argmax(sc2))
        y0, th0, k0, w = (float(Y2.ravel()[j]), float(T2.ravel()[j]), float(K2.ravel()[j]),
                          float(W2.ravel()[j]))
        _, parts, (x, y, th) = self._score(ev, seen, np.array([y0]), np.array([th0]), np.array([k0]),
                                           np.array([w]), s, X_START)
        if parts[1][0].sum() + parts[3][0].sum() + parts[5][0].sum() < 6:
            tmpl = None
        else:
            mid, hd = self._march(ev, seen, np.stack([x[0], y[0]], 1), th[0], k0, w)
            tmpl = (mid, hd, w, "template")
        hyps = [h for h in [tmpl] + self._side_hypotheses(cand, ev, seen) if h is not None]
        if not hyps:
            return None
        best_sc, best = -np.inf, None
        for mid, hd, ww, kind in hyps:
            sc_h = self._path_score(ev, seen, mid, hd, ww) - (0.0 if kind == "template" else SIDE_BIAS)
            if prior is not None and len(prior) > 2:
                near = mid[: max(2, int(0.10 / 0.005))]
                sc_h -= 1.0 * float(np.median(_dist_to_polyline(near, prior))) / 0.01
            if sc_h > best_sc:
                best_sc, best = sc_h, (mid, hd, ww, kind)
        mid, heading, w, kind = best
        mid, heading, ext = self._extend_by_sides(mid, heading, w)
        nrm = np.stack([-np.sin(heading), np.cos(heading)], 1)
        left, right = mid + w * nrm, mid - w * nrm
        ev_m, ev_l, ev_r = self._near_evidence(ev, seen, mid, nrm, w)
        # the car's place against the middle line: the line's first stretch, extended
        p0, h0 = mid[0], float(heading[0])
        offset = math.sin(h0) * p0[0] - math.cos(h0) * p0[1]
        est = LaneEstimate(mid, left, right, heading, w, offset, -h0,
                           ev_m, ev_l, ev_r, float(best_sc), Level.NONE)
        est.labels = self._labels(cand, est)
        est.level, est.reasons = _level(est)
        est.end_in_view = self._end_in_view(cand, mid, heading)
        if kind != "template":
            est.reasons.append(f"lane from the {kind}")
        if ext:
            est.reasons.append(f"middle continued {ext * 100:.0f} cm along a side line")
        return est

    def _end_in_view(self, cand: Candidates, mid: FloatArray, hd: FloatArray) -> bool:
        p = mid[-1] + 0.03 * np.array([math.cos(hd[-1]), math.sin(hd[-1])])
        r, c = np.rint(self.eye.to_grid(p[None])[0]).astype(int)
        h, w = cand.board.shape
        return bool(0 <= r < h and 0 <= c < w and cand.board[r, c] and self.eye.valid[r, c])

    def _extend_by_sides(self, mid: FloatArray, hd: FloatArray, w: float
                         ) -> tuple[FloatArray, FloatArray, float]:
        """Continue the middle line where it leaves the picture (or a dash gap hides a
        corner) along a side line that runs beside it and goes on further: in a tight
        corner the outer side line stays in view after the middle line has left it."""
        best = None
        for line, lhd in self._side_lines:
            nrm = np.stack([-np.sin(lhd), np.cos(lhd)], 1)
            for sign in (-1.0, 1.0):
                cand = line + sign * w * nrm
                d_end = np.hypot(*(cand - mid[-1]).T)
                j = int(np.argmin(d_end))
                if d_end[j] > 0.012 or j < 2 or j >= len(cand) - 3:
                    continue
                overlap = _dist_to_polyline(cand[: j + 1], mid)
                if float(np.median(overlap)) > 0.008:
                    continue
                rest, rhd = _clean_extension(mid, hd[-1], cand[j + 1:], lhd[j + 1:], w)
                if len(rest) == 0:
                    continue
                gain = _plen(np.vstack([mid[-1:], rest]))
                if gain > 0.02 and (best is None or gain > best[2]):
                    best = (rest, rhd, gain)
        if best is None:
            return mid, hd, 0.0
        return np.vstack([mid, best[0]]), np.concatenate([hd, best[1]]), best[2]

    # -- pieces of the fit -----------------------------------------------------------
    def _march(self, ev, seen, start: FloatArray, start_th: FloatArray, k0: float, w: float
               ) -> tuple[FloatArray, FloatArray]:
        pts, hd = [start], [start_th]
        px, py, ph, kk = float(start[-1, 0]), float(start[-1, 1]), float(start_th[-1]), k0
        ks = np.arange(-30.0, 30.01, 2.5)
        sw = np.arange(0.0, WINDOW_M + 1e-9, 0.005)
        total = _plen(start)
        misses = 0
        while total < MAX_LEN:
            sc, parts, (ax, ay, ath) = self._score(ev, seen, np.full(len(ks), py, dtype=np.float64),
                                                   np.full(len(ks), ph), ks, np.full(len(ks), w),
                                                   sw, px)
            vis = parts[1].sum(-1) + parts[3].sum(-1) + parts[5].sum(-1)
            hit = sc.copy()
            sc = sc - 0.05 * np.abs(ks - kk)               # bends change smoothly
            b = int(np.argmax(sc))
            if vis[b] < 3:
                break                                      # out of the picture
            if hit[b] < 1.5:                               # nothing to follow: go on as before
                b = int(np.argmin(np.abs(ks - kk)))
                misses += 1
                if misses >= 3:
                    break
            else:
                misses = 0
            kk = float(ks[b])
            n = int(round(STEP_M / 0.005))
            px, py, ph = float(ax[b, n]), float(ay[b, n]), float(ath[b, n])
            pts.append(np.array([[px, py]]))
            hd.append(np.array([ph]))
            total += STEP_M
        if misses:
            keep = max(1, len(pts) - misses)
            pts, hd = pts[:keep], hd[:keep]
        return _trim_curl(np.vstack(pts), np.concatenate(hd), w)

    def _path_score(self, ev, seen, mid: FloatArray, hd: FloatArray, w: float) -> float:
        """Evidence for a whole middle line: the line itself (dashed), both sides at +-w,
        no floor inside the lane."""
        nrm = np.stack([-np.sin(hd), np.cos(hd)], 1)
        em, vm = self._sample(ev, seen, mid[:, 0], mid[:, 1])
        el, _ = self._sample(ev, seen, *(mid + w * nrm).T)
        er, _ = self._sample(ev, seen, *(mid - w * nrm).T)
        wi = w - 0.012
        ol, _ = self._sample(self._offb, self.eye.valid, *(mid + wi * nrm).T)
        orr, _ = self._sample(self._offb, self.eye.valid, *(mid - wi * nrm).T)
        om, _ = self._sample(self._offb, self.eye.valid, mid[:, 0], mid[:, 1])
        sc = el.sum() + er.sum() + em.sum() - 2.0 * (ol.sum() + orr.sum() + om.sum())
        frac = em.sum() / max(vm.sum(), 1.0)
        sc -= 3.0 * max(frac - 0.7, 0.0) * vm.sum()
        return float(sc)

    def _near_evidence(self, ev, seen, mid, nrm, w) -> tuple[float, float, float]:
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(mid, axis=0).T))])
        near = s <= INIT_LEN + 0.04
        m = mid[near]
        n = nrm[near]
        out = []
        for pts in (m, m + w * n, m - w * n):
            e, v = self._sample(ev, seen, pts[:, 0], pts[:, 1])
            out.append(float(e.sum() / max(v.sum(), 1.0)))
        return out[0], out[1], out[2]

    def _side_hypotheses(self, cand: Candidates, ev, seen) -> list:
        """Each long solid line as the left or the right side: the middle is then the
        same line moved by w toward the lane. In a tight corner this is the reliable
        reading: the outer side line stays in view as a smooth arc while the middle
        line runs out of the picture."""
        out = []
        self._side_lines = []
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cand.lines.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 12:
                continue
            rr, cc = np.nonzero(lab == i)
            line = _chain(rr, cc, self.eye)
            if line is None or _plen(line) < 0.06:
                continue
            seg = np.gradient(line, axis=0)
            hd = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
            self._side_lines.append((line, hd))
            nrm = np.stack([-np.sin(hd), np.cos(hd)], 1)
            for w in (self.ws[0], float(self.ws.mean()), self.ws[-1]):
                for sign, name in ((-1.0, "left side line"), (1.0, "right side line")):
                    mid = line + sign * w * nrm
                    out.append((mid, hd, float(w), name))
        return out
    def _labels(self, cand: Candidates, est: LaneEstimate) -> npt.NDArray[np.uint8]:
        eye = self.eye
        lab = np.zeros(cand.lines.shape, np.uint8)
        lab[cand.off_lines] = Cls.OFF_BOARD
        rr, cc = np.nonzero(cand.lines)
        if rr.size == 0:
            return lab
        xy = eye.to_car(np.stack([rr, cc], 1))
        best = np.full(len(xy), np.inf)
        cls = np.full(len(xy), int(Cls.OTHER), np.uint8)
        for curve, c in ((est.middle, Cls.MIDDLE), (est.left, Cls.SIDE_LEFT), (est.right, Cls.SIDE_RIGHT)):
            if len(curve) < 2:
                continue
            d = _dist_to_polyline(xy, curve)
            tol = 0.008 + 0.03 * np.clip(xy[:, 0] - 0.15, 0, None)   # far rows are blurred
            take = (d < tol) & (d < best)
            cls[take] = c
            best = np.where(take, d, best)
        # past the end of the curves nothing is known: leave those as OTHER
        lab[rr, cc] = cls
        return lab


def _plen(p: FloatArray) -> float:
    return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def _chain(rr: npt.NDArray[np.int64], cc: npt.NDArray[np.int64], eye: BirdsEyeView,
           bin_m: float = 0.005) -> FloatArray | None:
    """A line's pixels as an ordered centerline, from the end nearest the car outward:
    walk the pixels from that end (8-connected), and average them per distance walked."""
    from collections import deque
    idx = {(int(r), int(c)): k for k, (r, c) in enumerate(zip(rr, cc))}
    xy = eye.to_car(np.stack([rr, cc], 1))
    start = int(np.argmin(np.hypot(xy[:, 0], xy[:, 1])))
    dist = np.full(len(rr), -1.0)
    dist[start] = 0.0
    q = deque([start])
    steps = [(dr, dc, math.hypot(dr, dc)) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
    while q:
        k = q.popleft()
        r, c = int(rr[k]), int(cc[k])
        for dr, dc, ln in steps:
            j = idx.get((r + dr, c + dc))
            if j is not None and dist[j] < 0:
                dist[j] = dist[k] + ln
                q.append(j)
    ok = dist >= 0
    if ok.sum() < 3:
        return None
    b = np.floor(dist[ok] * eye.res / bin_m).astype(np.int64)
    n = int(b.max()) + 1
    cnt = np.bincount(b, minlength=n)
    sx = np.bincount(b, weights=xy[ok, 0], minlength=n)
    sy = np.bincount(b, weights=xy[ok, 1], minlength=n)
    has = cnt > 0
    pts = np.stack([sx[has] / cnt[has], sy[has] / cnt[has]], 1)
    # the end bins hold only part of the line's width (the walk starts at a corner
    # pixel): drop them, then smooth along the line
    pts = pts[2:-2]
    if len(pts) < 3:
        return None
    if len(pts) >= 5:
        k = np.ones(5) / 5.0
        pad = np.vstack([pts[:1].repeat(2, 0), pts, pts[-1:].repeat(2, 0)])
        pts = np.stack([np.convolve(pad[:, 0], k, "valid"), np.convolve(pad[:, 1], k, "valid")], 1)
    return pts


def _at_x(path: FloatArray, x: float) -> tuple[float | None, float | None]:
    """Lateral position and heading where a path first reaches ``x`` ahead."""
    i = int(np.argmax(path[:, 0] >= x)) if (path[:, 0] >= x).any() else -1
    if i < 0:
        return None, None
    j = max(i, 1)
    d = path[j] - path[j - 1]
    return float(path[i, 1]), float(math.atan2(d[1], d[0]))


def _trim_curl(pts: FloatArray, hd: FloatArray, w: float, max_turn_deg: float = 150.0
               ) -> tuple[FloatArray, FloatArray]:
    """Cut a followed line where it curls: once it has turned more than ``max_turn_deg``
    in all, or comes back near its own earlier part. A board corner turns ~90 deg in view;
    on the real car (2026-12-19, frame 2675) the march went round a 5 cm circle for 350
    deg after a corner, which planned a loop."""
    n = len(pts)
    if n < 3:
        return pts, hd
    keep = n
    turn = np.abs(np.unwrap(hd) - hd[0])
    over = np.nonzero(turn > math.radians(max_turn_deg))[0]
    if len(over):
        keep = int(over[0])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    for i in range(2, keep):
        early = pts[s < s[i] - 2.5 * w]
        if len(early) > 1 and float(_dist_to_polyline(pts[i:i + 1], early)[0]) < 0.8 * w:
            keep = i
            break
    keep = max(keep, 2)
    return pts[:keep], hd[:keep]


def _clean_extension(mid: FloatArray, start_hd: float, rest: FloatArray, rhd: FloatArray,
                     w: float, max_turn_deg: float = 100.0) -> tuple[FloatArray, FloatArray]:
    """The part of a side line, shifted by the half width, that can carry the middle on.

    A side line shifted toward the inside of a corner sharper than the half width folds
    back over itself (real run 2026-12-19, frame 2675: the middle curled into a loop).
    Cut it where it folds (it runs against the side line's own direction), where it has
    turned more than ``max_turn_deg`` from where the middle ended, or where it comes back
    near the middle it continues."""
    if len(rest) == 0:
        return rest, rhd
    n = len(rest)
    keep = n
    seg = np.diff(np.vstack([rest[:1], rest]), axis=0)[1:]           # n-1 segments
    if len(seg):
        along = seg[:, 0] * np.cos(rhd[1:]) + seg[:, 1] * np.sin(rhd[1:])
        back = np.nonzero(along <= 0.0)[0]
        if len(back):
            keep = min(keep, int(back[0]) + 1)
    turn = np.abs(np.unwrap(np.concatenate([[start_hd], rhd]))[1:] - start_hd)
    over = np.nonzero(turn > math.radians(max_turn_deg))[0]
    if len(over):
        keep = min(keep, int(over[0]))
    s_mid = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(mid, axis=0).T))])
    early = mid[s_mid < s_mid[-1] - 2.0 * w]                         # not the end it joins
    if len(early) > 1:
        near = _dist_to_polyline(rest[:keep], early) < 0.8 * w
        hits = np.nonzero(near)[0]
        if len(hits):
            keep = min(keep, int(hits[0]))
    return rest[:keep], rhd[:keep]


def _dist_to_polyline(p: FloatArray, line: FloatArray) -> FloatArray:
    a, b = line[:-1], line[1:]
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(1), 1e-12)
    best = np.full(len(p), np.inf)
    for i in range(0, len(a), 64):
        aa, bb, LL = a[i:i + 64], ab[i:i + 64], L2[i:i + 64]
        t = np.clip(((p[:, None, :] - aa[None]) * bb[None]).sum(2) / LL[None], 0, 1)
        q = aa[None] + t[..., None] * bb[None]
        best = np.minimum(best, np.sqrt(((p[:, None, :] - q) ** 2).sum(2)).min(1))
    return best


def _level(e: LaneEstimate) -> tuple[Level, list[str]]:
    reasons = []
    mid = e.mid_ev >= 0.15                      # dashed: about 40 % painted
    sides = [e.left_ev >= 0.35, e.right_ev >= 0.35]
    if e.length_m < 0.04:
        lvl = Level.WEAK
        reasons.append("lane seen over less than 4 cm")
    elif mid and any(sides):
        lvl = Level.FULL
    elif mid:
        lvl = Level.MIDDLE_ONLY
        reasons.append("no side line")
    elif any(sides):
        lvl = Level.SIDES_ONLY
        reasons.append("middle out of sight, following " + ("both sides" if all(sides) else
                       "the left side" if sides[0] else "the right side"))
    else:
        lvl = Level.NONE
        reasons.append("no lane")
    return lvl, reasons
