"""Board mask and line candidates in the bird's-eye view (milestone 6).

* Board: the bright region the car stands on. The floor around it is darker or
  textured; whatever is outside the board is OFF-BOARD and is never a lane line
  (lesson: board edge, tile grout and a dark tray were taken for side lines).
* Lines: thin dark marks inside the board. A black-hat filter keeps only marks
  narrower than about 1.6 cm, so a dark floor beyond the board edge (a step, not a
  thin mark) gives nothing. The threshold follows the board's own brightness, so a
  dim room needs no other setting (lesson: floor median 59-70 against 145).
* Glare: saturated, smooth patches; lines there cannot be seen, so they lower the
  confidence instead of making lines.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.perception.birdseye import BirdsEyeView

Mask = npt.NDArray[np.bool_]
LINE_KERNEL_M = 0.016      # widest mark that still counts as a line
LINE_CONTRAST = 0.10       # darker than the board around it by this share
MIN_LINE_PX = 4            # smaller specks are noise


@dataclass
class Candidates:
    gray: npt.NDArray[np.float32]       # the top-down picture
    board: Mask                         # the board the car stands on
    lines: Mask                         # line pixels on the board
    off_lines: Mask                     # line-like marks off the board (floor, grout)
    glare: Mask
    board_level: float                  # median board brightness
    dark: bool                          # too dark to trust
    contrast: npt.NDArray[np.float32]   # line strength 0..1 per pixel

    @property
    def line_px(self) -> int:
        return int(self.lines.sum())


def find_candidates(eye: BirdsEyeView, image: npt.NDArray[np.uint8]) -> Candidates:
    gray = eye.warp(image)
    valid = eye.valid
    k = max(3, int(round(LINE_KERNEL_M / eye.res)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)      # the picture with lines removed
    local = cv2.blur(closed, (k, k))
    black = closed - gray
    contrast = np.where(valid, black / np.maximum(local, 20.0), 0).astype(np.float32)

    board = _board_mask(closed, valid, eye)
    vals = gray[board] if board.any() else gray[valid]
    level = float(np.median(vals)) if vals.size else 0.0
    glare = valid & (closed > 248) & (cv2.blur(np.abs(gray - local), (k, k)) < 2.0)

    raw = (contrast > LINE_CONTRAST) & valid & ~glare
    raw = _drop_specks(raw)
    # a line belongs to the board when most of it lies on the board (with a margin): the
    # fitted board edge may graze a side line that runs 1-2 cm inside the real edge
    near = cv2.dilate(board.astype(np.uint8), np.ones((2 * int(0.012 / eye.res) + 1,) * 2, np.uint8)) > 0
    n, lab = cv2.connectedComponents(raw.astype(np.uint8), connectivity=8)
    tot = np.bincount(lab.ravel(), minlength=n)
    ins = np.bincount(lab.ravel(), weights=near.ravel().astype(np.float64), minlength=n)
    on = ins >= 0.7 * np.maximum(tot, 1)
    on[0] = False
    lines = on[lab]
    off = raw & ~lines
    return Candidates(gray, board, lines, off, glare, level, level < 45.0, contrast)


def _drop_specks(mask: Mask) -> Mask:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= MIN_LINE_PX
    return keep[lab]


@dataclass(frozen=True)
class Edge:
    """A straight board edge: points with n . p > d (car frame) are off the board."""
    normal: tuple[float, float]
    d: float
    contrast: float


def _board_mask(closed: npt.NDArray[np.float32], valid: Mask, eye: BirdsEyeView) -> Mask:
    board, _ = board_from_edges(closed, valid, eye)
    return board


def board_from_edges(closed: npt.NDArray[np.float32], valid: Mask, eye: BirdsEyeView,
                     min_dist_m: float = 0.06, min_len_m: float = 0.08,
                     min_step: float = 0.10) -> tuple[Mask, list[Edge]]:
    """The board is a rectangle: its edges are straight steps in brightness, brighter on
    the car's side. Everything beyond such an edge is off the board.

    (A brightness threshold does not work on the real board: glare streaks and the
    lens' fall-off make the board itself vary more than the board-floor step.)"""
    level = float(np.median(closed[valid])) if valid.any() else 0.0
    sm = cv2.GaussianBlur(np.where(valid, closed, level).astype(np.float32), (0, 0), 1.5)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    mag = np.hypot(gx, gy)
    inner = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    edges_px = (inner & (mag > max(3.0, 0.025 * level))).astype(np.uint8) * 255
    edges: list[Edge] = []
    board = valid.copy()
    if edges_px.sum() == 0:
        return board, edges
    lines = cv2.HoughLines(edges_px, 1, np.pi / 90, int(min_len_m / eye.res * 0.6))
    if lines is None:
        return board, edges
    rows, cols = valid.shape
    probe = max(2, int(round(0.016 / eye.res)))   # far rows are blurred in depth
    for rho, theta in lines[:24, 0]:
        # line in grid coords: col cos t + row sin t = rho; unit normal (cos t, sin t) in (col, row)
        nc, nr = float(np.cos(theta)), float(np.sin(theta))
        # sample points along the line inside the view
        t = np.arange(-max(rows, cols), max(rows, cols), 1.0)
        c0, r0 = rho * nc, rho * nr
        cc, rr = c0 - t * nr, r0 + t * nc
        ok = (cc >= probe) & (cc < cols - probe) & (rr >= probe) & (rr < rows - probe)
        cc, rr = cc[ok], rr[ok]
        if cc.size == 0:
            continue
        ci, ri = np.rint(cc).astype(int), np.rint(rr).astype(int)
        on = inner[ri, ci]
        if on.sum() * eye.res < min_len_m:
            continue
        a_c = np.clip(np.rint(cc + probe * nc).astype(int), 0, cols - 1)
        a_r = np.clip(np.rint(rr + probe * nr).astype(int), 0, rows - 1)
        b_c = np.clip(np.rint(cc - probe * nc).astype(int), 0, cols - 1)
        b_r = np.clip(np.rint(rr - probe * nr).astype(int), 0, rows - 1)
        good = on & valid[a_r, a_c] & valid[b_r, b_c]
        if good.sum() * eye.res < min_len_m:
            continue
        va, vb = sm[a_r[good], a_c[good]], sm[b_r[good], b_c[good]]
        step = (va - vb) / np.maximum(np.maximum(va, vb), 20.0)
        # strong and of one sign over at least min_len (the board edge may cross only
        # part of the view: a side edge ends where the far edge starts)
        pos, neg = step > min_step, step < -min_step
        if max(pos.sum(), neg.sum()) * eye.res < min_len_m:
            continue
        sel = pos if pos.sum() >= neg.sum() else neg
        if sel.sum() < 2 * min(pos.sum(), neg.sum()) + 1:
            continue                                  # both signs: a glare streak, not an edge
        med = float(np.median(step[sel]))
        # a real edge is a sharp step; glare streaks and the lens' fall-off are gentle ramps
        # (across the view the picture is sharp; along the depth it is blurred, so ask less)
        sp = max(1, probe // 4)
        g2 = good.copy()
        g2[good] = sel
        def at(dr: float, dc: float) -> npt.NDArray[np.float32]:
            return sm[np.clip(np.rint(rr + dr).astype(int), 0, rows - 1)[g2],
                      np.clip(np.rint(cc + dc).astype(int), 0, cols - 1)[g2]]
        sa, sb = at(sp * nr, sp * nc), at(-sp * nr, -sp * nc)
        near_step = np.median((sa - sb) / np.maximum(np.maximum(sa, sb), 20.0))
        need = 0.25 if abs(nr) > 0.7 else 0.5
        if near_step / med < need:
            continue
        # refine: the strongest gradient across the line, per sample, then a fitted line
        offs = np.arange(-probe, probe + 1)
        best = []
        for k in np.flatnonzero(g2)[:: max(1, int(g2.sum() // 40))]:
            pr = np.clip(np.rint(rr[k] + offs * nr).astype(int), 0, rows - 1)
            pc = np.clip(np.rint(cc[k] + offs * nc).astype(int), 0, cols - 1)
            j = int(np.argmax(mag[pr, pc]))
            best.append((pc[j], pr[j]))
        if len(best) >= 4:
            vx, vy, x0, y0 = cv2.fitLine(np.array(best, np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            nc, nr = float(vy), float(-vx)
            if nc * np.cos(theta) + nr * np.sin(theta) < 0:
                nc, nr = -nc, -nr
            c0, r0 = float(x0), float(y0)
        # car frame: grid (row, col) -> car (x, y) = (x_far - row res, y_half - col res)
        p = eye.to_car(np.array([[r0, c0]]))[0]
        n_car = np.array([-nr, -nc])                  # grid normal (col, row) in car axes
        d = float(n_car @ p)
        bright_on_plus = med > 0                      # 'a' side = +normal in grid
        if bright_on_plus:
            n_car, d = -n_car, -d                     # off-board is where n . p > d
        d += 0.002                                    # keep the edge's own blur on the board side
        if d < min_dist_m:                            # the car itself must be on the board
            continue
        edges.append(Edge((float(n_car[0]), float(n_car[1])), d, abs(med)))
    if edges:
        r, c = np.mgrid[0:rows, 0:cols]
        xy = eye.to_car(np.stack([r.ravel(), c.ravel()], axis=1))
        for e in edges:
            off = (xy @ np.array(e.normal)) > e.d
            board &= ~off.reshape(rows, cols)
    return board, edges
