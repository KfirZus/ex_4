"""Strict lane finding for the live fast run: middle line and both side lines, every frame.

Black lines on white or pink paper. The lane is followed outward from the car in
1 cm steps. At each step the picture is sampled straight across the lane (a profile
on the floor, 2 mm apart, read from a top-down picture made once per frame with the
lens model), and
the lane must fit as a whole: two side lines ``w`` either side of a middle line
(the middle is dashed, so it may be missing at a step; the side lines are solid).

Why it is strict (lessons from the earlier branches):

* **Lines only where paper is on both sides.** A line is a thin dark band with board
  brighter on *both* sides, and never next to floor (a board mask grown from the
  paper under the car, once per frame), so the board's edge and floor grout are
  never lines and a lane never lies on the floor.
* **Brightness = the brightest color channel.** Pink paper is as bright as white in
  it, black stays black, and a red road sign is bright too (red channel), so it does
  not look like a line.
* **One lane, three lines.** A step only counts if the found lines fit the lane
  model; one stray dark mark cannot pull the lane sideways.
* **No jumps.** From one step to the next the lane may move sideways at most
  ``max_shift_m`` and its width only a little, so it cannot hop onto a neighbouring
  lane in an S-bend or a hairpin (the 2026-12-19/20 'line jumped +16 cm' failures).
* **It knows when it does not know.** Steps with no fit are not guessed: after
  ``max_misses`` such steps the lane ends there, and ``reach_m`` says how far ahead
  the lane really was seen.

Car frame: x forward, y left, meters, origin under the lens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.camera.model import CameraModel
from rc_autodrive.config import CameraConfig, LaneConfig

FloatArray = npt.NDArray[np.float64]

SAMPLE_M = 0.002          # profile sample spacing across the lane
START_X_M = 0.07          # first row looked at (the nearest floor in view is ~6 cm ahead)
START_ROWS = 5
START_MIN = 0.45 * START_ROWS * 2.0     # a start must fit this well (all lines: 2.6 per row)
SIDE_GAP_STEPS = 5        # the middle line alone may carry the lane this many steps
TURN_TRIES: tuple[float, ...] = ()
STEP_M = 0.01             # march step along the lane
SIDE_PAD_M = 0.008        # a line needs paper this far either side of it
LINE_TOL_M = 0.006        # a found line may sit this far from where the lane model puts it
W_RATE = 0.004            # the half width may change this much per step
BEV_RES = 0.002            # top-down picture: cell size (= the profile sample spacing)
BEV_X0, BEV_X1 = 0.0, 0.60 # ... how far ahead it reaches
BEV_Y0 = -0.45             # ... and to each side
MASK_W, MASK_H = 160, 90   # board mask resolution
MASK_CLOSE_PX = 5          # dark lines thinner than this (in the mask image) are closed away
MASK_STEP = 4              # most color change from one mask pixel to the next inside the board
MASK_EDGE = 30.0           # color change per mask pixel that the board does not grow across
MASK_DARK = 0.45           # darker than this share of the paper: a line, never floor
MASK_GLARE = 1.15          # brighter than this share of the paper: glare on paper, never floor
MASK_GLARE_HALO_PX = 4     # ... and this many mask pixels around it
MASK_SEEDS = np.array([[0.07, -0.03], [0.07, 0.0], [0.07, 0.03], [0.09, 0.0]])   # the board under the car
OFF_BOARD_MAX = 0.15       # share of the lane's inside that may be floor, not board
FOLD_STEPS = 6            # a lane that comes back to within FOLD_M of where it was this many
FOLD_M = 0.03             # ... steps before has folded back on itself: it ends before that
CORNER_X_M = 0.13         # a 90-degree corner: the outer side line runs across the view; looked for
CORNER_COLS = (-0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09)     # ... along these columns (y) ahead of the car
CORNER_MIN_DEG = 40.0     # ... and taken as a corner's outer line when it runs at least this far across
LANE_TURN_MAX_DEG = 160.0   # a lane seen turning more than this is curled stray marks
SIDE_TURN_MAX_DEG = 110.0   # a side line followed turns at most this much (a 90-degree corner and some)
EXTEND_MIN_M = 0.03       # a side line followed on past the lane's end must add this much
EDGE_COLS = (-0.06, -0.045, -0.03, -0.015, 0.0, 0.015, 0.03, 0.045, 0.06)   # the board's edge ahead: looked for along these columns (y) ...
EDGE_NEAR_M = 0.06        # ... from here ...
EDGE_FAR_M = 0.50         # ... to here
EDGE_UP_PX = 26           # the exact edge: looked for this far up the picture from the mask's edge (720-row picture) ...
EDGE_DOWN_PX = 12         # ... and this far down
EDGE_CLOSE_PX = 9         # dark lines thinner than this are closed away first
EDGE_STEP = 18.0          # least color change (three channels summed) that is an edge
EDGE_CLEAR_DEG = 55.0     # an edge the board mask puts at least this far across the view, with its side known, is clear
EDGE_SIDE_DEG = 35.0      # ... and the side it gives holds from here on: more along the car, it is the board's side edge
EDGE_SIDE_M = 0.30        # how far to either side the board is followed just before that edge
EDGE_SIDE_MORE_M = 0.05   # the board must go on this much further to one side to name the corner's side
# The same edge, looked for as one wide straight front where the color steps down from paper to
# floor. The board mask needs a clear edge all round the board; in darker light it leaks out onto
# floor as bright as the paper and shows no edge at all (2026-12-22, 23:01 run, last corner).
# Rows are even in 1/distance, which is even in picture rows.
FRONT_RHO = np.arange(1.7, 7.0, 0.05)     # 1 / distance ahead (59 cm .. 14 cm), 1/m
FRONT_COLS, FRONT_SUB = 41, 3             # columns across the view, each the mean of this many rays
FRONT_ETA = 0.61                          # tangent of the outermost ray's angle
FRONT_DEG = np.arange(-35.0, 36.0, 7.0)   # how far the front may lie off straight across
FRONT_ROWS, FRONT_GAP = 5, 2              # rows compared on either side of the front, and left out at it
FRONT_CLOSE = 7                           # dark lines thinner than this many rows are closed away
FRONT_STEP = 0.05         # a column shows the front when its color falls by this share there ...
FRONT_MEAN = 0.07         # ... and the columns straight ahead must fall by this much on average
FRONT_MID, FRONT_MID_SHARE = 0.10, 0.75   # straight ahead: rays this close to the middle; share that must show it
FRONT_SHARE = 0.4         # a nearer front counts when it falls by at least this share of the strongest one
FRONT_MIN_COLS = 12       # columns in a row (one miss allowed to each side) that must show it
FRONT_SIDE_M = (0.10, 0.22)   # which side the board goes on to: the front is looked for this far out
FRONT_SIDE_SHARE = 0.35   # ... and falls on the other side by less than this share
FRONT_PAST_M = 0.03       # a front this much past the edge the board mask sees is not the board's
SHADOW_NEAR_M, SHADOW_FAR_M, SHADOW_ROWS = 0.012, 0.056, 12   # a line running into the edge: looked for this far before it (longer than a pen mark there)
SHADOW_COLS_M = 0.09      # ... this far to either side
SHADOW_LINE_PX = 11       # ... thinner than this across (mm)
SHADOW_LINE_DARK = 0.12   # ... darker than the paper beside it by this share
SHADOW_SHIFT_PX = 3       # ... and moving at most this far to the side from one row to the next (mm)
SIDE_FOLLOW_BELOW_M = 0.08   # three-line march shorter than this: try following one side line


@dataclass
class LaneTrack:
    """The lane ahead as found in one frame (car frame of that frame)."""

    center: FloatArray = field(default_factory=lambda: np.zeros((0, 2)))   # (N, 2) middle of the lane
    normal: FloatArray = field(default_factory=lambda: np.zeros((0, 2)))   # (N, 2) unit, to the left
    half_width: FloatArray = field(default_factory=lambda: np.zeros(0))    # (N,) w per point
    seen: npt.NDArray[np.int8] = field(default_factory=lambda: np.zeros((0, 3), np.int8))  # L, M, R found
    reach_m: float = 0.0          # lane length confirmed by lines
    score: float = 0.0            # mean fit per step (0..2.6)

    @property
    def ok(self) -> bool:
        return len(self.center) >= 2

    @property
    def side_left(self) -> FloatArray:
        return self.center + self.half_width[:, None] * self.normal

    @property
    def side_right(self) -> FloatArray:
        return self.center - self.half_width[:, None] * self.normal

    def shifted(self, xy: FloatArray, normal: FloatArray) -> "LaneTrack":
        return replace(self, center=xy, normal=normal)


class _Sampler:
    """Brightness (brightest channel) at floor points, read from one picture.

    It also tells board from floor with a **board mask**, made once per frame: on a
    160 x 90 copy of the picture the thin dark lines are closed away, then the board is
    grown pixel by pixel from the paper just in front of the car (the car stands on the
    board). A step to the next pixel may change the color only a little, so the slow
    drift across the paper (the car's blue light near the lens, white farther out,
    glare) is followed, while the sharp step at the board's edge stops it. Whatever
    the board did not reach is floor. A lane never lies on floor, and a line needs
    board on both sides.

    (2026-12-20: a single reference color taken in front of the car marked most of the
    real board as floor - that paper is blue from the car's light - and the car never
    drove. The mask replaced it.)"""

    def __init__(self, model: CameraModel, image: npt.NDArray[np.uint8]) -> None:
        self.model = model
        self.image = image
        self.board: npt.NDArray[np.bool_] | None = None
        h, w = image.shape[:2]
        self._sx = MASK_W / w
        self._sy = MASK_H / h
        # one top-down picture per frame: every floor point after this is an array lookup
        mapx, mapy, self._bev_ok = _bev_maps(model.cfg, w, h)
        bev = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if image.ndim == 3:
            self.board = self._board_mask()
            b, g, r = cv2.split(bev)
            bev = cv2.max(cv2.max(b, g), r)
        self._bev = bev
        if self.board is not None:
            bm = cv2.remap(self.board.astype(np.uint8), mapx * self._sx, mapy * self._sy, cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_REPLICATE)
            self._bev_floor = bm == 0
        else:
            self._bev_floor = None

    def _board_mask(self) -> npt.NDArray[np.bool_] | None:
        small = cv2.resize(self.image, (MASK_W, MASK_H), interpolation=cv2.INTER_AREA)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (MASK_CLOSE_PX, MASK_CLOSE_PX))
        closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k)
        clean = cv2.GaussianBlur(closed, (3, 3), 0)
        # sharp color edges are walls the growing board may not cross: a soft edge (the
        # board's edge, smoothed by the lens and the resize) is passed in small steps
        # otherwise, and the board leaks out onto the floor
        grad = np.zeros((MASK_H, MASK_W), np.float32)
        for ch in cv2.split(closed.astype(np.float32)):
            gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3)
            grad = np.maximum(grad, cv2.magnitude(gx, gy) * 0.25)
        mask = np.zeros((MASK_H + 2, MASK_W + 2), np.uint8)
        mask[1:-1, 1:-1][grad > MASK_EDGE] = 1
        uv, ok = self.model.ground_to_pixel(MASK_SEEDS)
        d = (MASK_STEP,) * 3
        flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY
        seeded = False
        for (u, v), k_ok in zip(uv, ok):
            x, y = int(u * self._sx), int(v * self._sy)
            if not k_ok or not (0 <= x < MASK_W and 0 <= y < MASK_H) or mask[y + 1, x + 1]:
                continue
            cv2.floodFill(clean, mask, (x, y), (0, 0, 0), d, d, flags)
            seeded = True
        if not seeded:
            return None
        board = mask[1:-1, 1:-1] == 255
        # edge pixels inside the board (paper texture, a dash's outline) belong to it
        board = cv2.morphologyEx(board.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        edge = mask[1:-1, 1:-1] == 1
        # Floor: outside the board, and like paper or a floor in brightness. Dark is a
        # line (a thick dash right in front of the lens is wider than the closing); much
        # brighter than the paper is glare on paper; an edge pixel alone (the rim of a
        # glare spot) is not floor either, but the floor's own body reaches over the
        # edge band at the board's edge.
        b, g, r = cv2.split(small)
        raw = cv2.max(cv2.max(b, g), r)
        bright = cv2.erode(raw, np.ones((3, 3), np.uint8))
        cb, cg, cr = cv2.split(clean)
        level = float(np.median(cv2.max(cv2.max(cb, cg), cr)[board]))
        # a glare spot and the soft halo around it (a few pixels) are paper washed out
        glare = cv2.dilate((raw > MASK_GLARE * level).astype(np.uint8), np.ones((3, 3), np.uint8),
                           iterations=MASK_GLARE_HALO_PX) > 0
        core = ~board & ~edge & ~glare & (bright >= MASK_DARK * level)
        floor = cv2.dilate(core.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
        return ~(floor & ~board)

    def _pixels(self, pts: FloatArray) -> tuple[FloatArray, npt.NDArray[np.bool_], FloatArray]:
        uv, ok = self.model.ground_to_pixel(pts)
        ok &= pts[:, 0] > 0.01
        mx = np.where(ok, uv[:, 0], -10).astype(np.float32).reshape(1, -1)
        my = np.where(ok, uv[:, 1], -10).astype(np.float32).reshape(1, -1)
        px = cv2.remap(self.image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return px.reshape(-1, px.shape[-1] if px.ndim == 3 else 1).astype(np.float64), ok, uv

    def __call__(self, pts: FloatArray) -> tuple[FloatArray, npt.NDArray[np.bool_]]:
        val, ok, _ = self.with_floor(pts)
        return val, ok

    def with_floor(self, pts: FloatArray) -> tuple[FloatArray, npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        """(brightness, seen, is floor) at the points, read from the top-down picture."""
        fi = (pts[:, 0] - BEV_X0) / BEV_RES
        fj = (pts[:, 1] - BEV_Y0) / BEV_RES
        nx, ny = self._bev.shape
        i = np.rint(fi).astype(np.int64)
        j = np.rint(fj).astype(np.int64)
        inside = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        ic, jc = np.clip(i, 0, nx - 1), np.clip(j, 0, ny - 1)
        ok = inside & self._bev_ok[ic, jc] & (pts[:, 0] > 0.01)
        val = cv2.remap(self._bev, fj.astype(np.float32).reshape(1, -1), fi.astype(np.float32).reshape(1, -1),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1).astype(np.float64)
        if self._bev_floor is None:
            return val, ok, np.zeros(len(val), bool)
        return val, ok, ok & self._bev_floor[ic, jc]


@lru_cache(maxsize=4)
def _bev_maps(camera: CameraConfig, w: int, h: int
              ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """Camera pixel of every top-down cell (rows = x ahead, columns = y left), once per camera."""
    model = _model(camera, w, h)
    xs = np.arange(BEV_X0, BEV_X1 + 1e-9, BEV_RES)
    ys = np.arange(BEV_Y0, -BEV_Y0 + 1e-9, BEV_RES)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    uv, ok = model.ground_to_pixel(np.stack([X.ravel(), Y.ravel()], axis=1))
    mapx = np.where(ok, uv[:, 0], -10.0).reshape(X.shape).astype(np.float32)
    mapy = np.where(ok, uv[:, 1], -10.0).reshape(X.shape).astype(np.float32)
    return mapx, mapy, ok.reshape(X.shape)


@lru_cache(maxsize=4)
def _front_maps(camera: CameraConfig, w: int, h: int
                ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], FloatArray,
                           npt.NDArray[np.intp], npt.NDArray[np.bool_]]:
    """For ``_front_edge``, once per camera: the camera pixel of every (1/distance, ray), the
    columns' ray tangents, and for every line tried (angle, distance) its row in each column."""
    rays = np.linspace(-FRONT_ETA, FRONT_ETA, FRONT_COLS * FRONT_SUB)
    R, E = np.meshgrid(FRONT_RHO, rays, indexing="ij")
    uv, ok = _model(camera, w, h).ground_to_pixel(np.stack([(1.0 / R).ravel(), (E / R).ravel()], axis=1))
    mapx = np.where(ok, uv[:, 0], -10.0).reshape(R.shape).astype(np.float32)
    mapy = np.where(ok, uv[:, 1], -10.0).reshape(R.shape).astype(np.float32)
    eta = rays.reshape(FRONT_COLS, FRONT_SUB).mean(axis=1)
    # the ground line x = d + y tan(a) is the straight line rho = (1 - eta tan(a)) / d here
    rho = np.stack([(1.0 - math.tan(math.radians(a)) * eta[None, :]) * FRONT_RHO[:, None] for a in FRONT_DEG])
    row = np.round((rho - FRONT_RHO[0]) / (FRONT_RHO[1] - FRONT_RHO[0])).astype(np.intp)
    edge = FRONT_ROWS + FRONT_GAP
    return mapx, mapy, eta, np.clip(row, 0, len(FRONT_RHO) - 1), (row >= edge) & (row < len(FRONT_RHO) - edge)


@lru_cache(maxsize=4)
def _model(camera: CameraConfig, w: int, h: int) -> CameraModel:
    return CameraModel(replace(camera, width_px=w, height_px=h))


class LiveLaneFinder:
    def __init__(self, camera: CameraConfig, lane: LaneConfig, contrast: float = 0.22,
                 far_m: float = 0.45, max_shift_m: float = 0.008, max_misses: int = 4,
                 max_kappa: float = 30.0, middle_gap_max_m: float = 0.026) -> None:
        self.camera = camera
        self.far_m = far_m
        self.max_shift = max_shift_m
        self.max_misses = max_misses
        self.max_kappa = max_kappa        # sharpest middle-line bend followed (1/m)
        self.tune(lane, contrast, middle_gap_max_m)
        half = self.w_max + SIDE_PAD_M + 0.02
        self._u = np.arange(-half, half + 1e-9, SAMPLE_M)
        self._uw = np.arange(-0.18, 0.18 + 1e-9, SAMPLE_M)      # start rows: wider
        self._pad = int(round(SIDE_PAD_M / SAMPLE_M))
        self.last_ms = 0.0
        self.last_sample: "_Sampler | None" = None
        self.last_mode = ""

    def tune(self, lane: LaneConfig, contrast: float, middle_gap_max_m: float) -> None:
        """Settings that differ between boards; may change while driving, between two frames."""
        self.lane = lane
        self.contrast = contrast
        # the dashed middle is never missing longer than this many steps; a 'middle'
        # missing longer is not the middle (lane read one line over)
        self.mid_gap_steps = int(math.ceil(middle_gap_max_m / STEP_M - 1e-9))
        self.mid_gap_m = middle_gap_max_m
        self.w_min = lane.half_width_min_m
        self.w_max = lane.half_width_max_m
        self._start_widths = np.unique(np.round(np.concatenate([
            np.arange(self.w_min, self.w_max + 1e-9, 0.0075), [lane.half_width_m]]), 4))

    # -- one profile ---------------------------------------------------------------
    def _profile(self, sample: _Sampler, p: FloatArray, n: FloatArray, wide: bool = False
                 ) -> tuple[FloatArray, npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        """(line response, seen with both sides seen, is floor) along the profile."""
        u = self._uw if wide else self._u
        pts = p[None, :] + u[:, None] * n[None, :]
        val, ok, floor = sample.with_floor(pts)
        k = self._pad
        # paper level: the brighter part of the profile (lines are thin)
        seen = val[ok]
        if seen.size > 8:
            q = int(0.75 * (seen.size - 1))
            paper = float(np.partition(seen, q)[q])
        else:
            paper = float("nan")
        # each sample against the darker of the two points ``k`` either side of it
        side = np.fmin(val[:-2 * k], val[2 * k:])
        mid = slice(k, len(val) - k)
        okk = np.zeros(len(val), bool)
        okk[mid] = ok[mid] & ok[:-2 * k] & ok[2 * k:]
        # both sides must be paper-bright, and board, not floor
        good = okk[mid] & (side > 0.55 * paper) & ~floor[:-2 * k] & ~floor[2 * k:]
        resp = np.zeros(len(val))
        resp[mid] = np.where(good, (side - val[mid]) / max(paper, 1.0), 0.0)
        return resp, okk, floor

    def _peaks(self, resp: FloatArray, wide: bool = False) -> FloatArray:
        """Offsets (m) of line centers: local maxima above the contrast."""
        r = resp
        m = (r[1:-1] >= r[:-2]) & (r[1:-1] > r[2:]) & (r[1:-1] > self.contrast)
        idx = np.flatnonzero(m) + 1
        if idx.size == 0:
            return np.zeros(0)
        # sub-sample center (parabola)
        a, b, c = r[idx - 1], r[idx], r[idx + 1]
        den = a - 2 * b + c
        frac = np.where(np.abs(den) > 1e-9, 0.5 * (a - c) / np.where(np.abs(den) > 1e-9, den, 1), 0.0)
        return (self._uw if wide else self._u)[idx] + np.clip(frac, -0.5, 0.5) * SAMPLE_M

    def _fit_at(self, sample: _Sampler, p: FloatArray, theta: float, lim: float,
                wr: tuple[float, float], w: float, middle_only_ok: bool, mid_gap: int = 0
                ) -> tuple[tuple[float, float, float, tuple[int, int, int]] | None, FloatArray,
                           npt.NDArray[np.bool_]]:
        n = np.array([-math.sin(theta), math.cos(theta)])
        resp, okk, floor = self._profile(sample, p, n)
        fit = self._fit(self._peaks(resp), okk, (-lim, lim), wr, 0.0, w, middle_only_ok, floor, mid_gap)
        return fit, n, okk

    def _fit(self, peaks: FloatArray, okk: npt.NDArray[np.bool_], d_range: tuple[float, float],
             w_range: tuple[float, float], d_pref: float, w_pref: float, middle_only_ok: bool = False,
             floor: npt.NDArray[np.bool_] | None = None, mid_gap: int = 0
             ) -> tuple[float, float, float, tuple[int, int, int]] | None:
        """Best lane (shift d, half width w) for these lines: (score, d, w, seen L/M/R).

        Every way of reading the lines as left side / middle / right side is tried; the
        winner is then placed by least squares on the lines it explains."""
        if peaks.size == 0:
            return None
        cands: list[tuple[float, float]] = []
        for pk in peaks:
            cands += [(pk, w_pref), (pk - w_pref, w_pref), (pk + w_pref, w_pref)]
        for i, a in enumerate(peaks):         # two side lines pin both d and w
            for b in peaks[i + 1:]:
                w = (b - a) / 2.0
                if w_range[0] <= w <= w_range[1]:
                    cands.append(((a + b) / 2.0, w))
                w = b - a                     # a side line and the middle pin both too
                if w_range[0] <= w <= w_range[1]:
                    cands += [(a, w), (b, w)]
        c = np.array(cands)
        keep = ((c[:, 0] >= d_range[0] - 0.002) & (c[:, 0] <= d_range[1] + 0.002)
                & (c[:, 1] >= w_range[0]) & (c[:, 1] <= w_range[1]))
        c = c[keep]
        if len(c) == 0:
            return None
        d, w = c[:, 0], c[:, 1]
        u0 = float(self._u[0])
        score, hits, found = self._score(peaks, okk, u0, d, w, mid_gap)
        good = np.ones(len(c), bool)
        if floor is not None:                  # the lane would lie on the floor
            good &= _floor_share(floor, u0, d, w) <= OFF_BOARD_MAX
        # the middle line alone only carries on a lane whose side line was seen
        # a few steps back (a sharp corner hides the inner side line)
        sides = hits[:, 0] | hits[:, 2]
        good &= sides | (middle_only_ok & hits[:, 1])
        if not good.any():
            return None
        # refine: least squares over the lines this reading explains
        offs = np.stack([w, np.zeros_like(w), -w], axis=1)
        res = np.where(hits, found - offs, 0.0)
        d2 = np.clip(res.sum(axis=1) / np.maximum(hits.sum(axis=1), 1), *d_range)
        both = hits[:, 0] & hits[:, 2]
        w2 = np.where(both, np.clip((found[:, 0] - found[:, 2]) / 2.0, *w_range), w)
        score = score - 4.0 * np.abs(d2 - d_pref) - 6.0 * np.abs(w2 - w_pref)   # stay near the prediction
        score = np.where(good, score, -np.inf)
        k = int(np.argmax(score))
        h = hits[k]
        return float(score[k]), float(d2[k]), float(w2[k]), (int(h[0]), int(h[1]), int(h[2]))

    def _score(self, peaks: FloatArray, okk: npt.NDArray[np.bool_], u0: float, d: FloatArray,
               w: FloatArray, mid_gap: int = 0) -> tuple[FloatArray, npt.NDArray[np.bool_], FloatArray]:
        """Fit of lane readings (arrays of shift d and half width w): score, which of the
        left / middle / right lines were found (C, 3), and where (C, 3).

        ``mid_gap``: steps since the middle line was last seen; a dashed middle is missing
        for a step or two, a 'middle' missing for longer is not the middle (a lane read
        one line over: middle taken as a side line)."""
        g = self.mid_gap_steps
        mid_miss = 0.0 if mid_gap < g - 1 else 0.5 * (mid_gap - g + 2)
        offs = np.stack([d + w, d, d - w], axis=1)                       # (C, 3)
        dist = np.abs(peaks[None, None, :] - offs[:, :, None])           # (C, 3, P)
        j = np.argmin(dist, axis=2)
        found = peaks[j]
        hits = np.take_along_axis(dist, j[:, :, None], axis=2)[:, :, 0] <= LINE_TOL_M
        weight = np.array([1.0, 0.6, 1.0])
        miss = np.array([0.35, mid_miss, 0.35])
        i = np.rint((offs - u0) / SAMPLE_M).astype(np.int64)
        inside = (i >= 0) & (i < len(okk))
        seen = inside & okk[np.clip(i, 0, len(okk) - 1)]
        # a solid side line must be there if the paper is seen
        score = (hits * weight).sum(axis=1) - ((~hits & seen) * miss).sum(axis=1)
        # a line inside the lane (other than the middle) is wrong: penalise
        inner = np.abs(peaks[None, :] - d[:, None])
        stray = ((inner > LINE_TOL_M + 0.004) & (inner < (w - LINE_TOL_M - 0.004)[:, None])).sum(axis=1)
        return score - 0.5 * stray, hits, found

    # -- the whole lane ------------------------------------------------------------
    def find(self, image: npt.NDArray[np.uint8], prior: LaneTrack | None = None,
             turn: float = 0.0) -> LaneTrack:
        """Follow the lane out from the car. ``prior``: the last lane, moved into this
        frame's car frame (from the car's predicted motion), to start near it. ``turn``:
        the side (+1 left, -1 right) of a corner the car is known to be in, or 0."""
        import time
        t0 = time.perf_counter()
        h, w_img = image.shape[:2]
        sample = _Sampler(_model(self.camera, w_img, h), image)
        self.last_sample = sample           # for the operator's view: the top-down picture, the board
        self.last_mode = "no lane start"
        start = self._start(sample, prior)
        if start is None:
            track = self._corner(sample, turn)
            if track.ok:
                self.last_mode = "corner: outer line only"
            self.last_ms = (time.perf_counter() - t0) * 1000.0
            return track
        p, theta, w, kappa = start
        p_start, th_start, w_start = p.copy(), theta, w
        pts: list[FloatArray] = []
        nrms: list[FloatArray] = []
        ws: list[float] = []
        seen: list[tuple[int, int, int]] = []
        heads: list[float] = []
        misses, confirmed, total = 0, 0, 0.0
        since_side = 0
        since_mid = 0
        s = 0.0
        while s < 0.9 and p[0] < self.far_m:
            lim = self.max_shift * min(1 + misses, 2)
            wr = (max(self.w_min, w - W_RATE), min(self.w_max, w + W_RATE))
            fit, n, okk = self._fit_at(sample, p, theta, lim, wr, w, since_side < SIDE_GAP_STEPS, since_mid)
            if okk.mean() < 0.25:
                break
            if fit is None or fit[0] < 1.9:
                # a weak fit: the lane may be turning harder than predicted. A profile
                # across the lane shows the lines closest together (w); one at an angle
                # shows them w / cos(angle) apart, so the best-fitting angle is the lane's.
                best = (fit[0] if fit is not None else -9.0, 0.0, fit, n, okk)
                for dth in TURN_TRIES:
                    f2, n2, ok2 = self._fit_at(sample, p, theta + dth, lim, wr, w,
                                               since_side < SIDE_GAP_STEPS)
                    if f2 is not None and f2[0] - 0.4 * abs(dth) > best[0] - 0.4 * abs(best[1]) + 0.05:
                        best = (f2[0], dth, f2, n2, ok2)
                if best[1] != 0.0:
                    theta += best[1]
                    kappa = float(np.clip(0.5 * kappa + 0.5 * best[1] / (2 * STEP_M),
                                          -self.max_kappa, self.max_kappa))
                    heads.clear()
                fit, n, okk = best[2], best[3], best[4]
            if fit is not None and fit[0] > 0.5:
                score, d, w, hits = fit
                since_side = 0 if hits[0] or hits[2] else since_side + 1
                since_mid = 0 if hits[1] else since_mid + 1
                p = p + d * n
                if len(pts) > FOLD_STEPS:
                    back = np.linalg.norm(np.array(pts[:-FOLD_STEPS]) - p, axis=1)
                    if back.min() < FOLD_M:          # marching in circles over stray marks
                        confirmed = int(np.argmin(back)) + 1
                        break
                misses = 0
                total += score
                pts.append(p.copy()); nrms.append(n.copy()); ws.append(w); seen.append(hits)
                confirmed = len(pts)
                # heading = direction over the last few confirmed points; bend = its change
                k = len(pts)
                if k >= 3:
                    j = max(0, k - 4)
                    v = pts[-1] - pts[j]
                    th_new = math.atan2(v[1], v[0])
                    th_new = theta + _wrap(th_new - theta)
                    heads.append(th_new)
                    if len(heads) >= 3:
                        kap = _wrap(heads[-1] - heads[-3]) / (2 * STEP_M)
                        kappa = float(np.clip(0.5 * kappa + 0.5 * kap, -self.max_kappa, self.max_kappa))
                    theta = th_new + kappa * STEP_M * (k - 1 - j) / 2.0     # from mid-chord to the end
                    if len(heads) < 2:
                        theta = theta + 0.5 * math.atan2(d, STEP_M)
                else:
                    theta += 0.5 * math.atan2(d, STEP_M)
            else:
                misses += 1
                if misses > self.max_misses:
                    break
                pts.append(p.copy()); nrms.append(n.copy()); ws.append(w); seen.append((0, 0, 0))
            p = p + STEP_M * np.array([math.cos(theta + kappa * STEP_M / 2), math.sin(theta + kappa * STEP_M / 2)])
            theta += kappa * STEP_M
            s += STEP_M
        pts, nrms, ws, seen = pts[:confirmed], nrms[:confirmed], ws[:confirmed], seen[:confirmed]
        if len(pts) >= 9:
            d_ = np.diff(np.array(pts)[::3], axis=0)
            h_ = np.unwrap(np.arctan2(d_[:, 1], d_[:, 0]))
            if np.ptp(h_) > math.radians(LANE_TURN_MAX_DEG):
                pts = []                           # curled round over stray marks: no lane
                self.last_mode = "lane curled round - rejected"
        reach = (float(np.sum(np.linalg.norm(np.diff(np.array(pts), axis=0), axis=1)))
                 if len(pts) >= 2 else 0.0)
        track = (LaneTrack(np.array(pts), np.array(nrms), np.array(ws), np.array(seen, np.int8),
                           reach, total / max(len(pts), 1)) if len(pts) >= 2 else LaneTrack())
        if track.ok:
            self.last_mode = "3 lines"
        if reach < SIDE_FOLLOW_BELOW_M:
            # A hairpin tighter than the lane is wide: the middle line turns away within a
            # few cm and the inner side line folds, so the three-line march ends at once.
            # The OUTER side line still runs on smoothly (radius = middle's + w): follow it
            # alone and put the middle w inside it.
            for sgn in (1.0, -1.0):
                alt = self._side_follow(sample, p_start, th_start, w_start, sgn)
                if alt.ok and alt.reach_m > max(track.reach_m, 0.0) + 0.04:
                    track = alt
                    self.last_mode = "one side line (hairpin)"
        elif track.ok and track.center[-1, 0] < self.far_m - 0.03:
            # The march ended short of the view: at a 90-degree corner the middle turns too
            # sharply to follow, but the outer side line runs on round it. Follow it on.
            c, nn = track.center, track.normal
            v = c[-1] - c[max(0, len(c) - 4)]
            th_end = math.atan2(v[1], v[0])
            best = None
            for sgn in (1.0, -1.0):
                alt = self._side_follow(sample, c[-1], th_end, float(track.half_width[-1]), sgn)
                if alt.ok and alt.reach_m > EXTEND_MIN_M and (best is None or alt.reach_m > best.reach_m):
                    best = alt
            if best is not None:
                track = LaneTrack(np.vstack([c, best.center[1:]]), np.vstack([nn, best.normal[1:]]),
                                  np.concatenate([track.half_width, best.half_width[1:]]),
                                  np.vstack([track.seen, best.seen[1:]]),
                                  track.reach_m + best.reach_m, track.score)
                self.last_mode = "3 lines + outer line round the corner"
        if track.reach_m < SIDE_FOLLOW_BELOW_M:
            alt = self._corner(sample, turn)
            if alt.ok and alt.reach_m > track.reach_m + 0.04:
                track = alt
                self.last_mode = "corner: outer line only"
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return track

    def edge_ahead(self) -> tuple[float, float, float] | None:
        """The board's edge straight ahead in the last picture: (distance m, side the board
        goes on to: +1 left, -1 right, 0 unclear, how far across the view the edge runs: 90 deg =
        straight across, 0 = along the car), or None when no edge is seen ahead.

        A corner at the board's edge shows this way long before the lane can be followed
        round it: the board ends ahead, and goes on to one side only. Read from the board
        mask; when that does not give a clear answer, from the front of the paper itself."""
        sample = self.last_sample
        if sample is None:
            return None
        edge = self._mask_edge(sample)
        if edge is None or edge[1] == 0.0 or edge[2] < EDGE_CLEAR_DEG:
            front = self._front_edge(sample)
            # a front past the edge the mask sees is something on the floor behind the board
            if front is not None and (edge is None or front[0] <= edge[0] + FRONT_PAST_M):
                keep = edge is not None and edge[1] != 0.0 and edge[2] >= EDGE_SIDE_DEG
                edge = (front[0], edge[1], front[2]) if edge is not None and keep else front
        if edge is not None and self._line_runs_into(sample, edge[0]):
            return None
        return edge

    def _line_runs_into(self, sample: _Sampler, dist: float) -> bool:
        """A line on the board runs on right up to the edge at ``dist``: a shadow on the board,
        not its edge (2026-12-22, 22:41 run). The lines stay a margin inside the real edge and
        turn with it: just before it there is only bare paper, or a line running across."""
        half = SHADOW_COLS_M
        xs = dist - np.linspace(SHADOW_NEAR_M, SHADOW_FAR_M, SHADOW_ROWS)
        ys = np.arange(-half, half + 1e-9, 0.001)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        uv, ok = sample.model.ground_to_pixel(np.stack([X.ravel(), Y.ravel()], axis=1))
        if not ok.all():
            return False
        rows = cv2.remap(sample.image, uv[:, 0].reshape(X.shape).astype(np.float32),
                         uv[:, 1].reshape(X.shape).astype(np.float32), cv2.INTER_LINEAR)
        if rows.ndim == 3:
            rows = rows.max(axis=2)
        paper = cv2.morphologyEx(rows, cv2.MORPH_CLOSE, np.ones((1, SHADOW_LINE_PX), np.uint8))
        dark = (paper.astype(np.float32) - rows) / np.maximum(paper, 30.0) > SHADOW_LINE_DARK
        # the same line from row to row, running forward; one row may miss it
        k = np.ones((1, 2 * SHADOW_SHIFT_PX + 1), np.uint8)
        last = [np.zeros((1, len(ys)), np.uint8)] * 2
        most = 0
        for r in dark:
            before = np.maximum(cv2.dilate(last[1], k), cv2.dilate(last[0], k, iterations=2))
            last = [last[1], np.where(r, before + 1, 0).astype(np.uint8)]
            most = max(most, int(last[1].max()))
        return most >= SHADOW_ROWS - 1

    def _front_edge(self, sample: _Sampler) -> tuple[float, float, float] | None:
        """The nearest wide straight front ahead where the picture steps down from paper to
        floor, in the color that shows it best. Same answer as ``edge_ahead``."""
        if sample.image.ndim != 3:
            return None
        mapx, mapy, eta, row, row_ok = _front_maps(sample.model.cfg, *sample.image.shape[1::-1])
        view = cv2.remap(sample.image, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        view = cv2.morphologyEx(view, cv2.MORPH_CLOSE, np.ones((FRONT_CLOSE, 1), np.uint8))
        paper = view.reshape(len(FRONT_RHO), FRONT_COLS, FRONT_SUB, 3).astype(np.float32).mean(axis=2)
        cum = np.concatenate([np.zeros((1, FRONT_COLS, 3), np.float32), np.cumsum(paper, axis=0)])
        n, gap = FRONT_ROWS, FRONT_GAP
        i = np.arange(n + gap, len(FRONT_RHO) - n - gap)
        near = (cum[i + gap + n] - cum[i + gap]) / n
        far = (cum[i - gap] - cum[i - gap - n]) / n
        step = np.zeros_like(paper)
        step[i] = (near - far) / np.maximum(near, 30.0)
        # along every line tried (angle, distance): how much each column falls there
        fall = np.where(row_ok[..., None], step[row, np.arange(FRONT_COLS)], 0.0)     # angle, row, column, color
        shows = fall >= FRONT_STEP
        c = FRONT_COLS // 2
        mid = np.abs(eta) <= FRONT_MID
        left = (np.cumsum(~shows[:, :, c:], axis=2) <= 1).sum(axis=2)
        right = (np.cumsum(~shows[:, :, c::-1], axis=2) <= 1).sum(axis=2)
        score = fall[:, :, mid].mean(axis=2)
        score[(shows[:, :, mid].mean(axis=2) < FRONT_MID_SHARE) | (left + right < FRONT_MIN_COLS)
              | (score < FRONT_MEAN)] = 0.0
        best = score.max(axis=(0, 2))
        rows = np.flatnonzero(best > FRONT_SHARE * best.max())
        if not rows.size:
            return None
        # the nearest front: from where it first shows, on up to its strongest row
        j, last = int(rows[-1]), -1
        while j != last:
            last = j
            lo = max(0, j - n - gap)
            j = lo + int(np.argmax(best[lo:j + 1]))
        a, ch = np.unravel_index(int(np.argmax(score[:, j])), score[:, j].shape)
        if a in (0, len(FRONT_DEG) - 1):
            return None                       # slants more than was tried: its distance is a guess
        dist = float(1.0 / FRONT_RHO[j])
        # the board goes on to the side where the front still shows further out
        y = eta * dist
        out = [float(np.median(fall[a, j, m, ch])) if m.sum() >= 2 else 0.0
               for m in ((sgn * y >= FRONT_SIDE_M[0]) & (sgn * y <= FRONT_SIDE_M[1]) for sgn in (1.0, -1.0))]
        side = 0.0
        if max(out) >= FRONT_STEP and min(out) < FRONT_SIDE_SHARE * max(out):
            side = 1.0 if out[0] > out[1] else -1.0
        return dist, side, 90.0 - abs(float(FRONT_DEG[a]))

    def _mask_edge(self, sample: _Sampler) -> tuple[float, float, float] | None:
        """``edge_ahead`` from the board mask."""
        xs = np.arange(EDGE_NEAR_M, EDGE_FAR_M, BEV_RES)
        hits = []
        for y in EDGE_COLS:
            _, ok, floor = sample.with_floor(np.stack([xs, np.full_like(xs, y)], axis=1))
            f = np.flatnonzero(ok & floor)
            if f.size:
                hits.append((y, self._edge_exact(sample, float(xs[f[0]]), y)))
        near = [x for y, x in hits if abs(y) <= 0.016]
        if len(near) < 2:
            return None
        dist = float(np.median(near))
        h = np.array(hits)
        slopes = [(b[1] - a[1]) / (b[0] - a[0]) for i, a in enumerate(h) for b in h[i + 2:]]
        across = 90.0 - math.degrees(math.atan(abs(float(np.median(slopes))))) if slopes else 0.0
        ys = np.arange(0.0, EDGE_SIDE_M, BEV_RES)
        room = {1.0: [], -1.0: []}
        for back in (0.03, 0.045, 0.06):
            for sgn, out in room.items():
                pts = np.stack([np.full_like(ys, max(dist - back, 0.05)), sgn * ys], axis=1)
                _, ok, floor = sample.with_floor(pts)
                f = np.flatnonzero(floor | ~ok)
                out.append(float(ys[f[0]]) if f.size else EDGE_SIDE_M)
        more = float(np.median(room[1.0]) - np.median(room[-1.0]))
        return dist, (math.copysign(1.0, more) if abs(more) >= EDGE_SIDE_MORE_M else 0.0), across

    def _edge_exact(self, sample: _Sampler, x: float, y: float) -> float:
        """The board's edge near (x, y), read from the full picture. The board mask is coarse
        (160 x 90) and puts a far edge up to 10 cm too close (2026-12-22): from there, look
        up the picture for the sharpest change from paper to floor, thin lines closed away."""
        model, img = sample.model, sample.image
        k = img.shape[0] / 720.0
        uv, ok = model.ground_to_pixel(np.array([[x, y]]))
        if not ok[0]:
            return x
        v0 = int(round(uv[0, 1]))
        lo, hi = max(v0 - int(EDGE_UP_PX * k), 0), min(v0 + int(EDGE_DOWN_PX * k), img.shape[0])
        # the ground column's own pixels (it leans in the picture)
        gx = np.arange(max(x - 0.05, EDGE_NEAR_M), EDGE_FAR_M + 0.25, 0.004)
        g, gok = model.ground_to_pixel(np.stack([gx, np.full_like(gx, y)], axis=1))
        g, gx = g[gok], gx[gok]
        if len(g) < 5:
            return x
        rows = np.arange(lo, hi)
        o = np.argsort(g[:, 1])
        cols = np.interp(rows, g[o, 1], g[o, 0])
        strip = cv2.remap(img, cols.astype(np.float32).reshape(-1, 1), rows.astype(np.float32).reshape(-1, 1),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        size = max(3, int(EDGE_CLOSE_PX * k) | 1)
        strip = cv2.morphologyEx(strip, cv2.MORPH_CLOSE, np.ones((size, 1), np.uint8)).reshape(len(rows), -1)
        n = max(2, int(5 * k))
        if len(rows) < 2 * n + 2:
            return x
        cum = np.vstack([np.zeros((1, strip.shape[1])), np.cumsum(strip.astype(np.float64), axis=0)])
        i = np.arange(n, len(rows) - n)
        step = np.abs((cum[i] - cum[i - n]) - (cum[i + n] - cum[i])).sum(axis=1) / n
        j = int(np.argmax(step))
        if step[j] < EDGE_STEP:
            return x
        return float(np.interp(rows[i[j]], g[o, 1], gx[o]))

    def _corner(self, sample: _Sampler, turn: float) -> LaneTrack:
        """No lane starts in front of the car: inside a 90-degree corner the camera sees
        only the corner's outer side line, running across the view. Follow that line
        toward the turn and put the middle a half width on the car's side of it. Only
        when the side of the turn is known (``turn``): a lone line does not say which
        side of it the lane is."""
        if turn == 0.0:
            return LaneTrack()
        cols = []
        for y in CORNER_COLS:
            resp, _, _ = self._profile(sample, np.array([CORNER_X_M, y]), np.array([1.0, 0.0]), wide=True)
            pk = CORNER_X_M + self._peaks(resp, wide=True)
            cols.append((y, pk[pk > START_X_M - 0.005]))
        # the line crossing most columns (two neighbouring columns' lines, extended)
        best: tuple[int, float, npt.NDArray[np.float64]] | None = None
        for (y1, p1), (y2, p2) in zip(cols, cols[1:]):
            for x1 in p1:
                for x2 in p2:
                    b = (x2 - x1) / (y2 - y1)
                    pts = []
                    for y, pk in cols:
                        if pk.size:
                            e = np.abs(pk - (x1 + b * (y - y1)))
                            if e.min() < 0.010:
                                pts.append((float(pk[np.argmin(e)]), y))
                    key = (len(pts), -min(x1, x2))
                    if len(pts) >= 3 and (best is None or key > (best[0], best[1])):
                        best = (len(pts), -min(x1, x2), np.array(pts))
        if best is None:
            return LaneTrack()
        h = best[2]
        b, a = np.polyfit(h[:, 1], h[:, 0], 1)              # x = a + b y
        th_r = math.atan2(-1.0, -b)                       # along the line toward the right
        th_l = math.atan2(1.0, b)                         # ... toward the left
        for th, side in ([(th_r, -1.0)] if turn < 0 else [(th_l, 1.0)]):
            if not (math.radians(CORNER_MIN_DEG) <= abs(th) <= math.radians(135.0)):
                continue
            y0 = h[:, 1].max() if side < 0 else h[:, 1].min()   # start at the end away from the turn
            q = np.array([a + b * y0, y0])
            n = np.array([-math.sin(th), math.cos(th)])
            sgn = -side                                   # a right turn's outer line is its left side
            w = self.lane.half_width_m
            alt = self._side_follow(sample, q - sgn * w * n, th, w, sgn)
            if alt.ok and alt.reach_m >= 0.06:
                return alt
        return LaneTrack()

    def _side_follow(self, sample: _Sampler, p0: FloatArray, theta: float, w: float,
                     sgn: float) -> LaneTrack:
        """The lane from one solid side line (``sgn`` +1 left, -1 right of the middle at
        ``p0``). The line must show at the start and have no dash gaps."""
        n = np.array([-math.sin(theta), math.cos(theta)])
        q = p0 + sgn * w * n
        kappa = 0.0
        line: list[FloatArray] = []
        normals: list[FloatArray] = []
        heads: list[float] = []
        widths: list[float] = []
        misses = 0
        s = 0.0
        theta0 = theta
        while s < 0.6 and q[0] < self.far_m:
            if abs(theta - theta0) > math.radians(SIDE_TURN_MAX_DEG):
                break                              # curling round: stray marks, not a side line
            n = np.array([-math.sin(theta), math.cos(theta)])
            resp, okk, _ = self._profile(sample, q, n)
            pk = self._peaks(resp)
            j = int(np.argmin(np.abs(pk))) if pk.size else -1
            if j >= 0 and abs(pk[j]) <= self.max_shift * (1 + misses):
                q = q + pk[j] * n
                misses = 0
                # a middle dash where the lane puts it corrects the width
                rel = pk - pk[j]
                mid = rel[np.abs(rel + sgn * w) < 0.012]
                if mid.size:
                    w_seen = float(np.abs(mid[np.argmin(np.abs(mid + sgn * w))]))
                    w = float(np.clip(0.6 * w + 0.4 * w_seen, self.w_min, self.w_max))
                line.append(q.copy()); normals.append(n.copy()); widths.append(w)
                if len(line) >= 3:
                    v = line[-1] - line[max(0, len(line) - 4)]
                    th_new = theta + _wrap(math.atan2(v[1], v[0]) - theta)
                    heads.append(th_new)
                    if len(heads) >= 3:
                        kap = _wrap(heads[-1] - heads[-3]) / (2 * STEP_M)
                        kappa = float(np.clip(0.5 * kappa + 0.5 * kap, -self.max_kappa, self.max_kappa))
                    theta = th_new + kappa * STEP_M * (min(len(line), 4) - 1) / 2.0
            else:
                if not line or okk.mean() < 0.25:
                    break
                misses += 1
                if misses > 1:                     # solid: a dash gap ends it
                    break
            q = q + STEP_M * np.array([math.cos(theta + kappa * STEP_M / 2), math.sin(theta + kappa * STEP_M / 2)])
            theta += kappa * STEP_M
            s += STEP_M
        if len(line) < 4:
            return LaneTrack()
        L, N, W = np.array(line), np.array(normals), np.array(widths)
        c = L - sgn * W[:, None] * N
        if np.any(c[:, 0] < 0.0):
            return LaneTrack()
        seen = np.zeros((len(c), 3), np.int8)
        seen[:, 0 if sgn > 0 else 2] = 1
        reach = float(np.sum(np.linalg.norm(np.diff(L, axis=0), axis=1)))
        return LaneTrack(c, N, W, seen, reach, 1.0)

    def _row_peaks(self, sample: _Sampler, x: float, phi: float = 0.0
                   ) -> tuple[FloatArray, npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        """Lines crossing a row ``x`` ahead in the direction ``phi`` (profile across it)."""
        c, s_ = math.cos(phi), math.sin(phi)
        resp, okk, floor = self._profile(sample, np.array([x * c, x * s_]), np.array([-s_, c]), wide=True)
        return self._peaks(resp, wide=True), okk, floor

    def _start(self, sample: _Sampler, prior: LaneTrack | None
               ) -> tuple[FloatArray, float, float, float] | None:
        """Where the lane starts in front of the car: position, heading, width, bend.

        Five rows straight across the car, 1 cm apart, just past the nearest floor the
        camera sees. Every lane hypothesis (heading, shift, width) predicts where its
        three lines cross each row; the one that the found lines fit best wins. A lane
        at an angle crosses the rows with its lines further apart (w / cos(heading)),
        so a corner seen at 60 degrees is found as well as a straight. If nothing fits,
        the rows are turned 55 degrees to either side (a car facing out of a bend)."""
        best = self._start_dir(sample, prior, 0.0)
        if best is None:          # turned rows see less well (further away): only as a last resort
            for phi in (math.radians(55.0), math.radians(-55.0)):
                res = self._start_dir(sample, None, phi)
                if res is not None and (best is None or res[0] > best[0]):
                    best = res
        if best is None:
            return None
        return best[1], best[2], best[3], 0.0

    def _start_dir(self, sample: _Sampler, prior: LaneTrack | None, phi: float
                   ) -> tuple[float, FloatArray, float, float] | None:
        x0 = START_X_M if phi == 0.0 else START_X_M + 0.02
        rows = [self._row_peaks(sample, x0 + k * STEP_M, phi) for k in range(START_ROWS)]
        hyp: list[tuple[float, float, float]] = []          # (heading, y at x0, w), rows' frame
        if prior is not None and prior.ok:
            c = prior.center
            j = int(np.argmin(np.abs(c[:, 0] - x0)))
            if abs(c[j, 0] - x0) < 0.04:
                # heading and shift from a straight line through the next ~6 cm of the
                # last lane (one 1 cm chord is too noisy: its first step jumps)
                seg = c[j:j + 7]
                if len(seg) >= 3:
                    dx, dy_ = seg[-1] - seg[0]
                    th = math.atan2(dy_, dx)
                    ca, sa = math.cos(th), math.sin(th)
                    along = (seg[:, 0] - seg[0, 0]) * ca + (seg[:, 1] - seg[0, 1]) * sa
                    slope, icpt = np.polyfit(along, (seg[:, 1] - seg[0, 1]) * ca - (seg[:, 0] - seg[0, 0]) * sa, 1)
                    th += math.atan(slope)
                    y_line = seg[0, 1] + icpt * math.cos(th)
                    y_pr = float(y_line + (x0 - seg[0, 0]) * math.tan(th))
                else:
                    th = 0.0
                    y_pr = float(c[j, 1])
                for dth in np.radians([-8.0, -4.0, 0.0, 4.0, 8.0]):
                    for dy in (-0.006, 0.0, 0.006):
                        hyp.append((th + dth, y_pr + dy, float(prior.half_width[j])))
        n_prior = len(hyp)
        pk0 = rows[0][0] if rows[0][0].size else rows[1][0]
        # floor share inside each hypothesis' lane, from cumulative counts per row
        fcum = [np.concatenate([[0], np.cumsum(r[2])]) for r in rows]
        w_mid = self.lane.half_width_m
        for th in np.radians(np.arange(-70.0, 70.1, 7.0)):
            sec = 1.0 / math.cos(th)
            for pk in pk0:
                for w in self._start_widths:
                    ws = w * sec
                    hyp += [(th, pk, w), (th, pk - ws, w), (th, pk + ws, w)]
            for i, a in enumerate(pk0):
                for b in pk0[i + 1:]:
                    w = (b - a) / 2.0 / sec
                    if self.w_min <= w <= self.w_max:
                        hyp.append((th, (a + b) / 2.0, w))
                    w = (b - a) / sec
                    if self.w_min <= w <= self.w_max:
                        hyp += [(th, a, w), (th, b, w)]
        if not hyp:
            return None
        H = np.array(hyp)                                       # (n, 3)
        th, y0, w = H[:, 0], H[:, 1], H[:, 2]
        sec = 1.0 / np.cos(th)
        tan = np.tan(th)
        total = np.zeros(len(H))
        sides = np.zeros(len(H))
        u0 = self._uw[0]
        floor_bad = np.zeros(len(H), bool)
        mid_hits = np.zeros(len(H))
        mid_seen = np.zeros(len(H))
        for k, (pk, okk, _fl) in enumerate(rows):
            yc = y0 + tan * k * STEP_M
            a = np.clip(np.rint((yc - w * sec - u0) / SAMPLE_M).astype(int), 0, len(okk))
            z = np.clip(np.rint((yc + w * sec - u0) / SAMPLE_M).astype(int), 0, len(okk))
            span = np.maximum(z - a, 1)
            floor_bad |= (fcum[k][z] - fcum[k][a]) / span > OFF_BOARD_MAX
            for sgn, weight, miss in ((1.0, 1.0, 0.35), (0.0, 0.6, 0.0), (-1.0, 1.0, 0.35)):
                off = yc + sgn * w * sec
                if pk.size:
                    dist = np.min(np.abs(off[:, None] - pk[None, :]), axis=1)
                    hit = dist <= LINE_TOL_M * sec
                else:
                    hit = np.zeros(len(H), bool)
                idx = np.rint((off - u0) / SAMPLE_M).astype(int)
                inside = (idx >= 0) & (idx < len(okk))
                seen = np.zeros(len(H), bool)
                seen[inside] = okk[idx[inside]]
                total += np.where(hit, weight, np.where(seen, -miss, 0.0))
                if weight == 1.0:
                    sides += hit
                else:
                    mid_hits += hit
                    mid_seen += seen
            if pk.size:
                inner = np.abs(pk[None, :] - yc[:, None])
                stray = ((inner > (LINE_TOL_M + 0.004) * sec[:, None])
                         & (inner < (w[:, None] - LINE_TOL_M - 0.004) * sec[:, None])).sum(axis=1)
                total -= 0.5 * stray
        total += np.where(np.arange(len(H)) < n_prior, 0.8, -0.2 * np.abs(y0) / 0.05)
        total[sides < 4] = -np.inf
        total[floor_bad] = -np.inf
        # five rows 1 cm apart always cross a dash of a middle with short gaps (white_1, pink_1)
        if self.mid_gap_m < (START_ROWS - 1) * STEP_M:
            total[(mid_seen >= 4) & (mid_hits == 0)] = -np.inf
        b = int(np.argmax(total))
        if not np.isfinite(total[b]) or total[b] < START_MIN:
            return None
        c, s_ = math.cos(phi), math.sin(phi)
        p = np.array([x0 * c - y0[b] * s_, x0 * s_ + y0[b] * c])
        return float(total[b]), p, float(th[b]) + phi, float(w[b])


def _floor_share(floor: npt.NDArray[np.bool_], u0: float, d: FloatArray, w: FloatArray) -> FloatArray:
    """Share of the profile between the side lines (d - w .. d + w) that is floor."""
    cs = np.concatenate([[0.0], np.cumsum(floor, dtype=np.float64)])
    a = np.maximum(np.rint((d - w - u0) / SAMPLE_M).astype(np.int64), 0)
    z = np.minimum(np.rint((d + w - u0) / SAMPLE_M).astype(np.int64), len(floor))
    n = z - a
    return np.where(n > 0, (cs[np.clip(z, 0, len(floor))] - cs[np.clip(a, 0, len(floor))]) / np.maximum(n, 1), 0.0)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi
