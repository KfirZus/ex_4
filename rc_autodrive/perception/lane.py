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

NEXT_DASH_DEG = 35.0   # across a gap the next dash lies within this angle of the line's floor direction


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


def to_image(ground: npt.NDArray[np.float64], cam: CameraConfig, width: int,
             height: int) -> npt.NDArray[np.float64]:
    """Floor points (forward_m, left_m) -> image points (x, y): the inverse of ``to_ground``."""
    if len(ground) == 0:
        return np.empty((0, 2))
    f = (width / 2) / math.tan(math.radians(cam.hfov_deg) / 2)
    p = math.radians(cam.pitch_deg)
    fwd, left = ground[:, 0], ground[:, 1]
    a = cam.height_m * math.sin(p) + fwd * math.cos(p)
    b = cam.height_m * math.cos(p) - fwd * math.sin(p)
    ok = a > 1e-6
    return np.stack([width / 2 - f * left[ok] / a[ok], height / 2 + f * b[ok] / a[ok]], axis=1)


class CenterLineDetector:
    def __init__(self, cfg: PilotConfig, cam: CameraConfig) -> None:
        self._cfg = cfg
        self._cam = cam
        self._gray: npt.NDArray[np.uint8] | None = None
        self._sat: npt.NDArray[np.uint8] | None = None
        self._paper_lim = float(cfg.paper_min_gray)
        self.bright_lines = cfg.line_color == "bright"   # set per frame when line_color is "auto"
        self._labels: npt.NDArray[np.int32] | None = None
        self._long: npt.NDArray[np.bool_] = np.zeros(1, bool)
        self._size: npt.NDArray[np.intp] = np.zeros(1, np.intp)
        self._last_x: float | None = None
        self._hint_x: float | None = None      # where the center line was last seen (kept through a short loss)
        self._hint_age = 0                     # frames since then
        self._floor_sat: npt.NDArray[np.uint8] | None = None
        self._sign_px: npt.NDArray[np.bool_] | None = None
        self._sign: npt.NDArray[np.bool_] = np.zeros(1, bool)   # per blob: part of a road sign
        self._mat_sat_lim = 0.0
        self._bg_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))  # "the floor around"
        self._kind_vote: float | None = None   # auto mode: > 0 white lines, < 0 black lines

    def reset(self) -> None:
        self._last_x = None
        self._hint_x = None

    def _track_kind(self, floor: npt.NDArray[np.uint8], median: float) -> bool:
        """Auto mode: True = white lines on a dark mat, False = black lines on paper.

        Clearly bright or clearly dark floor decides alone (paper measured at
        gray 95-175 on the 6401, the asphalt mat 26-66). In between, contrast:
        on paper the lines are far darker than the floor, on asphalt far
        brighter. The answer is voted over frames, since the track does not
        change in a race: on 2026-12-13 a lamp's reflection on the paper plus
        the gray floor beside it passed the contrast test for 100 frames, the
        detector looked for white lines, and the car, put back on the track,
        never started again.
        """
        cfg = self._cfg
        if median >= cfg.auto_paper_gray:
            bright = False
        elif median <= cfg.auto_dark_mat_gray:
            bright = True
        else:
            p2, p98 = np.percentile(floor, (2, 98))
            bright = bool(p98 - median > median - p2)
        vote = 1.0 if bright else -1.0
        if self._kind_vote is None:
            self._kind_vote = vote
            return bright
        self._kind_vote = 0.9 * self._kind_vote + 0.1 * vote
        if self._kind_vote > 0.4:
            return True
        if self._kind_vote < -0.4:
            return False
        return self.bright_lines        # undecided: keep the last answer

    def _next_dash(self, points: list[tuple[float, float]], xs: list[float], y: float,
                   w: int, h: int) -> float | None:
        """The next dash across a gap, when it is too far sideways in the image.

        A line seen nearly across the image (the car came into a bend at a
        steep angle) jumps far sideways between dashes, more than the row
        tracker allows. On the floor the next dash is still close
        (``max_gap_m``) and straight ahead along the line, while the edge line
        runs beside it, so a candidate is accepted only within the gap
        distance and within ``NEXT_DASH_DEG`` of the line's floor direction.
        """
        last = points[-1]
        g = to_ground(np.array([last] + [[x, y] for x in xs], dtype=float), self._cam, w, h)
        if len(g) != len(xs) + 1:
            return None                   # a point above the horizon: no floor position
        along = np.zeros(2)
        if self._labels is not None:      # the dash's own long axis: a dash seen nearly
            k = int(self._labels[int(last[1]), min(max(int(round(last[0])), 0), w - 1)])
            along = self._axis[k]          # across the image covers too few rows to fit
        if not along.any():
            tail = to_ground(np.array([points[-6:][0], last], dtype=float), self._cam, w, h)
            if len(tail) == 2 and float(np.hypot(*(tail[1] - tail[0]))) >= 0.01:
                along = (tail[1] - tail[0]) / float(np.hypot(*(tail[1] - tail[0])))
        if not along.any():
            return None                   # direction unknown: do not guess
        g = np.vstack([g[:1], g])         # keep indexing below: g[1] = last, g[2:] = candidates
        best, best_cost = None, math.inf
        for x, p in zip(xs, g[2:]):
            step = p - g[1]
            dist = float(np.hypot(*step))
            if dist > self._cfg.max_gap_m or dist < 1e-6 or self._on_long_blob(x, int(y)):
                continue                  # too far, or a solid (edge) line
            ang = math.degrees(math.acos(min(1.0, abs(float(step @ along)) / dist)))  # either way along the axis
            if ang <= NEXT_DASH_DEG and ang + 1000 * dist < best_cost:
                best, best_cost = x, ang + 1000 * dist
        return best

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
        dxdy = 0.0          # sideways drift per row upward: a line seen at an angle (the car
                            # turned against it, as in every curve) jumps far between dashes
        gaps = 0
        pieces: list[list[tuple[float, float]]] = []
        for y in range(h - 1, top_limit - 1, -2):
            xs = np.flatnonzero(mask[y])
            best: float | None = None
            if xs.size:
                splits = np.flatnonzero(np.diff(xs) > 1) + 1
                limit = cfg.max_jump_px + 2.0 * missed
                if points:
                    expected = points[-1][0] + dxdy * (points[-1][1] - y)
                far: list[float] = []
                for run in np.split(xs, splits):
                    if run.size > max_run or not self._on_paper(y, run, w) or self._on_sign(run, y):
                        continue  # too wide, or not a line on the paper (frame edge, floor)
                    cx = float(run.mean())
                    if abs(cx - expected) <= limit and (best is None or abs(cx - expected) < abs(best - expected)):
                        best = cx
                    elif abs(cx - expected) > limit:
                        far.append(cx)
                if best is None and far and missed >= 2 and len(points) >= 2 and cfg.max_gap_m > 0:
                    best = self._next_dash(points, far, float(y), w, h)
            if best is not None and cfg.require_dashes and self._on_long_blob(best, y):
                break                    # reached a solid line: the dashed line does not go there
            if best is not None and points and missed >= 2 and cfg.max_gap_m > 0:
                # Across a gap the next dash is a dash-gap away on the floor, not
                # across the lane: no jumping to another line seen at an angle.
                g = to_ground(np.array([points[-1], (best, float(y))]), self._cam, w, h)
                if len(g) < 2 or float(np.hypot(*(g[0] - g[1]))) > cfg.max_gap_m:
                    best = None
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
            if points:
                rows = points[-1][1] - y
                step = (best - points[-1][0]) / rows
                dxdy = step if len(points) == 1 else 0.6 * dxdy + 0.4 * step
                dxdy = max(-3.0, min(3.0, dxdy))
            points.append((best, float(y)))
            expected = best
            missed = 0
        if cfg.require_dashes and self._labels is not None:
            # A dashed line passes through several separate dashes near the car.
            # Count real blobs, not specks: an edge-line piece or a checkered
            # start line is one blob, however many row gaps the tracking saw.
            blobs = set()
            seq: list[tuple[int, tuple[float, float], tuple[float, float]]] = []  # blob, first, last point
            for x, y in points:
                if y >= roi_top:
                    k = int(self._labels[int(y), min(max(int(round(x)), 0), w - 1)])
                    if k and self._size[k] >= cfg.min_dash_px:
                        blobs.add(k)
                        if seq and seq[-1][0] == k:
                            seq[-1] = (k, seq[-1][1], (x, y))
                        else:
                            seq.append((k, (x, y), (x, y)))
            gaps = len(blobs) - 1
            if self._floor_sat is not None and gaps > 0:
                # Colored mat: between two dashes lies the mat itself. Between two
                # pieces of a shiny (silver) solid line, whose dark rim breaks up,
                # lies gray tape, not the mat: no gap there.
                gaps = sum(1 for a, b in zip(seq, seq[1:]) if a[0] != b[0] and self._mat_between(a[2], b[1]))
        return points, gaps

    def _mat_between(self, p: tuple[float, float], q: tuple[float, float]) -> bool:
        """The middle of the segment p-q shows the colored mat (saturated, not dark)."""
        assert self._floor_sat is not None and self._gray is not None
        sat = self._floor_sat
        t = np.linspace(0.3, 0.7, 5)
        xs = np.clip(np.round(p[0] + (q[0] - p[0]) * t).astype(int), 0, sat.shape[1] - 1)
        ys = np.clip(np.round(p[1] + (q[1] - p[1]) * t).astype(int), 0, sat.shape[0] - 1)
        mat = (sat[ys, xs] >= self._mat_sat_lim) & (self._gray[ys, xs] >= self._paper_lim)
        return bool(mat.any())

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
        g, lim = self._gray[y], self._paper_lim
        # The paper may start farther out than 3 px: a blurred dash (motion, dim
        # light) has a wide gray rim, and a dash seen nearly along the row is
        # long in it. Accept when the whole stretch darker than paper is no
        # wider than a line; the floor beyond the paper is far wider.
        if not (g[left] >= lim and g[right] >= lim):
            dark_l = np.flatnonzero(g[:left + 1] >= lim)
            dark_r = np.flatnonzero(g[right:] >= lim)
            if not dark_l.size or not dark_r.size:
                return False
            max_run = self._cfg.max_line_px if self._cfg.max_line_px > 0 else w // 4
            if (right + int(dark_r[0])) - int(dark_l[-1]) - 1 > max_run:
                return False
        if self._sat is not None:
            smax = self._cfg.road_max_saturation
            return bool(self._sat[y, left] <= smax and self._sat[y, right] <= smax)
        return True

    def _find_blobs(self, mask: npt.NDArray[np.bool_], h: int, w: int, roi_top: int,
                    top_limit: int, core: npt.NDArray[np.bool_] | None = None) -> None:
        """Label the dark blobs in the search area and mark the long ones (solid lines).

        A dash is a short blob (about 2 cm on the floor); a solid edge line is
        one long blob, whatever its angle in the image. Near the car the
        length is measured on the floor (``max_dash_m``); farther up one pixel
        row spans several cm of floor, so there a blob counts as long when it
        spans more than ``max_dash_px`` pixels.

        Long dashes with short gaps (the pink board: 3.6 cm dashes, 1.3-2 cm
        gaps) blur into one long blob 10-20 cm ahead in the looser blob mask;
        ``core`` (the line mask) still shows the gaps, so such a blob is split
        back into its dashes (``_split_chain``).
        """
        area = np.zeros((h, w), np.uint8)
        area[top_limit:] = mask[top_limit:]
        count, labels = cv2.connectedComponents(area, connectivity=8)
        self._labels = labels
        self._long = np.zeros(count, bool)
        self._size = np.bincount(labels.ravel(), minlength=count)
        self._axis = np.zeros((count, 2))   # a dash's direction on the floor (0 = unknown)
        self._sign = np.zeros(count, bool)
        if self._sign_px is not None:
            # A drawn road sign (pink board: a red triangle with a black outline, a
            # black camel and a black post): every dark blob touching its red is part
            # of it, never a dash or a side line.
            self._sign[np.unique(labels[self._sign_px & (labels > 0)])] = True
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
                _, sv, vt = np.linalg.svd(c, full_matrices=False)
                proj = c @ vt[0]                                           # along the blob
                self._long[k] = float(proj.max() - proj.min()) > self._cfg.max_dash_m
                if sv[0] > 2.0 * sv[1]:    # clearly elongated: its long axis is the line's direction
                    self._axis[k] = vt[0]
                    if self._long[k] and core is not None and self._cfg.dash_gap_rows > 0:
                        self._split_chain(k, ys, xs, g.mean(axis=0), vt[0], core, w, h, roi_top)

    def _split_chain(self, k: int, ys: npt.NDArray[np.intp], xs: npt.NDArray[np.intp],
                     mean: npt.NDArray[np.float64], axis: npt.NDArray[np.float64],
                     core: npt.NDArray[np.bool_], w: int, h: int, roi_top: int) -> None:
        """Split a long blob into dashes where ``core`` shows gaps along it.

        The blob is scanned along its main direction in the image (rows, or
        columns for a blob lying across the image). ``dash_gap_rows`` or more
        lines in a row of the blob with no core pixel is a gap between dashes;
        measured in image lines, not on the floor, since far away one row
        spans several mm of floor and a solid line's rows then look far apart.
        Only when every core piece between gaps is dash-like on the floor
        (``min_dash_m`` to ``max_dash_m``; a piece cut off by the frame edge or
        the near-zone limit only at most ``max_dash_m``), and at least one
        piece is whole, is the blob relabelled as separate dashes; a solid
        line, whose dark core breaks into odd specks (the shiny tape), stays
        one long blob.
        """
        cfg = self._cfg
        near = ys >= roi_top
        if (core[ys, xs] & near).sum() < 6:
            return
        across = np.ptp(xs[near]) > np.ptp(ys[near])        # lies across the image: scan columns
        pos = xs if across else ys
        lo = int(pos[near].min())
        n = int(pos[near].max()) - lo + 1
        has = np.zeros(n, bool)
        sel = near & core[ys, xs]
        has[pos[sel] - lo] = True
        on = np.flatnonzero(has)
        cuts: list[float] = []                              # image line of each gap's middle
        pieces: list[tuple[int, int]] = []
        start = int(on[0])
        for a_, c_ in zip(on[:-1], on[1:]):
            if c_ - a_ - 1 >= cfg.dash_gap_rows:
                pieces.append((start, int(a_)))
                cuts.append(lo + (a_ + c_) / 2)
                start = int(c_)
        pieces.append((start, int(on[-1])))
        if len(pieces) < 2:
            return
        whole = 0
        for p0, p1 in pieces:
            m = sel & (pos >= lo + p0) & (pos <= lo + p1)
            g = to_ground(np.stack([xs[m], ys[m]], axis=1).astype(np.float64), self._cam, w, h)
            proj = g @ axis
            length = float(proj.max() - proj.min()) if len(g) else 0.0
            # cut off by the near-zone limit or the frame edge: it may be longer than seen
            cut = bool(m.any() and (ys[m].min() <= roi_top or ys[m].max() >= h - 1
                                    or xs[m].min() <= 0 or xs[m].max() >= w - 1))
            if length > cfg.max_dash_m or (not cut and length < cfg.min_dash_m):
                return                  # too long for a dash, or a short speck of a broken solid line
            whole += not cut
        if whole == 0:
            return
        piece = np.searchsorted(np.asarray(cuts), pos)       # 0 .. len(cuts), far pixels included
        base = len(self._long)
        assert self._labels is not None
        self._labels[ys, xs] = np.where(piece == 0, k, base + piece - 1)
        extra = len(cuts)
        self._long = np.concatenate([self._long, np.zeros(extra, bool)])
        self._long[k] = False
        self._size = np.bincount(self._labels.ravel(), minlength=base + extra)
        self._axis = np.vstack([self._axis, np.tile(axis, (extra, 1))])
        self._sign = np.concatenate([self._sign, np.full(extra, self._sign[k])])

    def edge_lines(self, max_fwd_m: float, min_len_m: float = 0.04,
                   max_width_m: float = 0.012) -> list[npt.NDArray[np.float64]]:
        """The solid side lines of the last ``detect`` call, as floor points (forward_m, left_m).

        These are the long blobs that ``require_dashes`` refuses as the center
        line. Kept only when thin (a marker line, not the dark floor beside the
        board, which also passes the threshold) and long enough on the floor.
        Each array is ordered along the line, nearest end first.
        """
        if self._labels is None:
            return []
        h, w = self._labels.shape
        out: list[npt.NDArray[np.float64]] = []
        for k in np.flatnonzero(self._long & ~self._sign):
            ys, xs = np.nonzero(self._labels == k)
            if len(xs) < 6:
                continue
            step = max(1, len(xs) // 400)
            g = to_ground(np.stack([xs[::step], ys[::step]], axis=1).astype(np.float64), self._cam, w, h)
            g = g[g[:, 0] <= max_fwd_m] if len(g) else g
            if len(g) < 6:
                continue
            c = g - g.mean(axis=0)
            _, sv, vt = np.linalg.svd(c, full_matrices=False)
            along = c @ vt[0]
            across = c @ vt[1]
            if float(np.ptp(along)) < min_len_m:
                continue
            # A curved line spreads across its chord too: measure the width around a
            # parabola along the line, not around the straight chord.
            fit = np.polyval(np.polyfit(along, across, 2), along)
            if float(np.std(across - fit)) > max_width_m / 2:
                continue
            g = g[np.argsort(along)]
            if np.hypot(*g[-1]) < np.hypot(*g[0]):
                g = g[::-1]
            out.append(g)
        return out

    def _on_sign(self, run: npt.NDArray[np.intp], y: int) -> bool:
        if self._labels is None or len(self._sign) < 2:
            return False
        k = self._labels[y, int(run[len(run) // 2])]
        return bool(k and k < len(self._sign) and self._sign[k])

    def _on_long_blob(self, x: float, y: int) -> bool:
        if self._labels is None:
            return False
        k = self._labels[y, min(max(int(round(x)), 0), self._labels.shape[1] - 1)]
        return bool(k and self._long[k])

    def _need(self, gaps: int) -> int:
        """Line samples needed. Two or more real dashes prove the line with fewer:
        seen at an angle (in curves) each dash covers only a few rows."""
        n = self._cfg.min_points
        return max(4, n // 2) if self._cfg.require_dashes and gaps > 0 else n

    def _acquire(self, mask: npt.NDArray[np.bool_], h: int, w: int, roi_top: int,
                 top_limit: int) -> tuple[list[tuple[float, float]], int]:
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
        # The closest center line: right after a loss, first the candidates nearest
        # where the line was last seen, not nearest the middle of the image (sim,
        # pink board 2026-12-15: in a hairpin the faint dashes left the view and the
        # middle of the image held the outer side line, the car followed it off).
        hint = self._hint_x if (self._hint_x is not None and cfg.acquire_near_last_frames > 0
                                and self._hint_age <= cfg.acquire_near_last_frames) else w / 2
        starts.sort(key=lambda x: abs(x - hint))
        for x0 in starts[:6]:
            points, gaps = self._track(mask, x0, h, w, roi_top, top_limit)
            if len(points) >= self._need(gaps) and (gaps > 0 or not cfg.require_dashes):
                return points, gaps
        return [], 0

    def detect(self, image: npt.NDArray[np.uint8], lookahead_m: float) -> LaneGeometry:
        cfg = self._cfg
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        roi_top, roi_bottom = int(cfg.near_roi[0] * h), int(cfg.near_roi[1] * h) - 1
        floor = gray[roi_top:]
        median = float(np.median(floor))
        if cfg.line_color == "auto":
            self.bright_lines = self._track_kind(floor, median)
        else:
            self.bright_lines = cfg.line_color == "bright"
        self._sat = None
        self._floor_sat = None            # saturation image, on a colored mat only
        self._sign_px = None              # around road-sign red, on a colored mat only
        self._paper_lim = float(cfg.paper_min_gray)
        if not self.bright_lines:                            # black tape on white paper
            thr = cfg.line_threshold
            if cfg.dark_line_ratio > 0:                      # darker exposure: threshold follows the paper
                thr = min(thr, cfg.dark_line_ratio * median)
                self._paper_lim = min(self._paper_lim, cfg.paper_ratio * median)
            mask = gray < thr
            core = mask.copy()                # dark enough by itself: shows the gaps between dashes
            extra = np.zeros_like(mask)
            if cfg.colored_floor_sat > 0 and image.ndim == 3:
                # On a colored mat black tape is first of all gray: on the pink mat
                # (2026-12-13) a shiny dash had saturation 17-35 against 80-90 around
                # it while its brightness almost matched the mat. Only on a clearly
                # colored floor (median S ~100 on the mat; white paper under warm
                # light ~50-60, and there the test fired on paper noise).
                hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
                sat = hsv[:, :, 1]
                floor_sat = float(np.median(sat[roi_top:]))
                if floor_sat >= cfg.colored_floor_sat:
                    self._floor_sat = sat
                    self._mat_sat_lim = cfg.mat_gap_sat_ratio * floor_sat
                    if cfg.sign_sat_ratio > 0:
                        # Road-sign red: far more saturated and darker than the pink mat
                        # (photo 2026-12-15: red S 142 V 149, mat S 82 V 212). A dark
                        # line's blurred rim keeps the mat's saturation, so it is not red.
                        val = hsv[:, :, 2]
                        hue = hsv[:, :, 0].astype(np.int16)
                        mat_v = float(np.median(val[roi_top:]))
                        mat_h = int(np.median(hue[roi_top:]))
                        to_red = np.minimum(hue, 180 - hue)                  # hue distance to red (0)
                        d = np.abs(hue - mat_h)
                        to_mat = np.minimum(d, 180 - d)
                        # not near-black either: a dark pixel's hue and saturation are noise,
                        # and the dark rim of a line on the mat keeps the mat's hue
                        red = ((sat > cfg.sign_sat_ratio * floor_sat) & (to_red < to_mat)
                               & (val < 0.85 * mat_v) & (val > 0.45 * mat_v)).astype(np.uint8)
                        self._sign_px = cv2.dilate(red, np.ones((3, 3), np.uint8), iterations=2) > 0
                    bg_sat = cv2.morphologyEx(sat, cv2.MORPH_DILATE, self._bg_kernel)
                    extra |= sat.astype(np.float32) < cfg.low_sat_ratio * bg_sat.astype(np.float32)
            blob_mask = gray < self._paper_lim if cfg.dark_line_ratio > 0 else mask.copy()
            mask |= extra                     # dashes found this way count as dashes too
            blob_mask |= extra
            self._gray = gray
        else:                                                # white lines on a dark floor
            thr = cfg.bright_line_threshold if cfg.line_color == "auto" else cfg.line_threshold
            mask = gray > thr                                # FR-6
            core = mask.copy()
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
            self._find_blobs(blob_mask, h, w, roi_top, top_limit, core=core)
        far_row = int(np.clip(ground_row(lookahead_m, self._cam, w, h), top_limit, roi_top))

        gaps = 0
        if self._last_x is not None:
            points, gaps = self._track(mask, self._last_x, h, w, roi_top, top_limit)
            if cfg.require_dashes and gaps <= 0:
                points = []          # locked onto a solid edge line: drop it and search again
        else:
            points = []
        if len(points) < self._need(gaps):
            points, gaps = self._acquire(mask, h, w, roi_top, top_limit)
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        in_near = pts[(pts[:, 1] >= roi_top) & (pts[:, 1] <= roi_bottom)] if len(pts) else pts
        if len(in_near) < self._need(gaps):
            self._last_x = None  # lost: search again from the middle next frame, not the old spot
            self._hint_age += 1
            return LaneGeometry(w, h, pts, None, None, None, 0.0, (roi_top, roi_bottom), far_row)

        near_fit = np.polyfit(in_near[:, 1], in_near[:, 0], 1)  # FR-7
        y_near = (roi_top + roi_bottom) / 2
        x_near = float(np.polyval(near_fit, y_near))
        self._hint_x, self._hint_age = x_near, 0
        if cfg.require_dashes:
            # Dashed line: next frame starts at the dash seen nearest the car. A
            # straight fit through a bend's dashes, extended to the frame bottom,
            # lands beside the line, on the edge line.
            self._last_x = float(in_near[np.argmax(in_near[:, 1]), 0])
        else:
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
