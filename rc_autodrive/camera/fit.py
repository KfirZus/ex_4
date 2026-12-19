"""Fit the camera model to real frames of a known board (milestone 5).

The camera's height, tilt, field of view and lens bend were guesses. Here they
are measured: in a few frames where the car stands on a known part of the
board, the board's lines (side lines and middle dashes) are projected into
the image with a trial camera and car pose, and the camera and poses are
moved until the projected lines lie on the dark lines the real camera saw.

Cost: for each projected line point, the distance (pixels) to the nearest
detected dark-line pixel, capped so other dark things (the wall, the board
edge) cannot pull hard. Solved with Levenberg-Marquardt on a numeric Jacobian.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.camera.model import CameraModel
from rc_autodrive.config import CameraConfig
from rc_autodrive.world.board import Board
from rc_autodrive.world.pose import Pose

Image = npt.NDArray[np.uint8]
CAP_PX = 12.0


def line_mask(image: Image, horizon_v: float | None = None, kernel_frac: float = 0.012) -> Image:
    """Dark thin lines on the bright board (the lines' own width is a few pixels)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    k = max(5, int(round(gray.shape[1] * kernel_frac)) | 1)
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    mask = (bh > 25).astype(np.uint8) * 255
    if horizon_v is not None:
        mask[: int(max(0, horizon_v))] = 0
    return mask


@dataclass
class FitFrame:
    image: Image
    s_m: float              # guess: distance along the middle line
    left_m: float = 0.0     # guess: offset from the middle line
    yaw_deg: float = 0.0    # guess: heading against the middle line


@dataclass
class FitResult:
    camera: CameraConfig
    poses: list[Pose]
    rms_px: float
    inliers: float          # share of line points within 3 px of a detected line


# camera parameters the fit moves: name, step for the numeric Jacobian, lower, upper
CAM_PARAMS = (("height_m", 1e-4, 0.01, 0.15), ("pitch_deg", 0.02, -25.0, 40.0),
              ("hfov_deg", 0.05, 60.0, 180.0), ("k1", 1e-3, -0.5, 0.5))


def _with(cam: CameraConfig, vals: npt.NDArray[np.float64]) -> CameraConfig:
    d = list(cam.distortion)
    d[0] = float(vals[3])
    return replace(cam, height_m=float(vals[0]), pitch_deg=float(vals[1]), hfov_deg=float(vals[2]),
                   distortion=tuple(d))  # type: ignore[arg-type]


def all_line_points(board: Board) -> npt.NDArray[np.float64]:
    """Every painted line point of the board (side lines without corner folds, dashes)."""
    pts = board.side_runs(board.side_left) + board.side_runs(board.side_right)
    return np.concatenate(pts + [board.middle[board.dash_mask]])


def board_line_points(board: Board, pose: Pose, ahead: tuple[float, float] = (0.04, 0.45),
                      step_m: float = 0.005,
                      allp: npt.NDArray[np.float64] | None = None) -> npt.NDArray[np.float64]:
    """Points on the board's lines (sides + middle dashes) in front of the car, car frame."""
    allp = all_line_points(board) if allp is None else allp
    car = pose.to_car(allp)
    keep = (car[:, 0] > ahead[0]) & (np.hypot(car[:, 0], car[:, 1]) < ahead[1])   # far lines are too thin to see
    car = car[keep]
    stride = max(1, int(round(step_m / 0.002)))   # the board stores points every 2 mm
    return car[::stride]


def _sample(img: npt.NDArray[np.float32], uv: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    h, w = img.shape
    u = np.clip(uv[:, 0], 0, w - 1.001)
    v = np.clip(uv[:, 1], 0, h - 1.001)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = u - u0, v - v0
    return (img[v0, u0] * (1 - fu) * (1 - fv) + img[v0, u0 + 1] * fu * (1 - fv)
            + img[v0 + 1, u0] * (1 - fu) * fv + img[v0 + 1, u0 + 1] * fu * fv)


def _residuals(cam: CameraConfig, poses: list[Pose], dts: list[npt.NDArray[np.float32]],
               ref_pts: list[npt.NDArray[np.float64]], ref_poses: list[Pose],
               seen: list[npt.NDArray[np.float64]], cap: float, blur: float) -> npt.NDArray[np.float64]:
    """Both ways: each model line point to the nearest seen line (model -> image), and
    each clearly seen line pixel in the lower image to the nearest model line (image ->
    model). One way alone has a cheap way out: shrink the board into a corner of clutter."""
    model = CameraModel(cam)
    out = []
    for pose, dt, pts, ref, px in zip(poses, dts, ref_pts, ref_poses, seen):
        car = pose.to_car(ref.to_board(pts))
        uv, ok = model.ground_to_pixel(car)
        ok &= model.in_image(uv)
        val = np.minimum(_sample(dt, uv), cap)
        # a line point outside the picture says nothing (the lens' edge is uncertain); the
        # image -> model half stops the fit from hiding lines out of view
        out.append(np.where(ok, val, 0.0))
        # image -> model: draw the projected lines, distance from the seen pixels
        h, w = dt.shape
        canvas = np.full((h, w), 255, np.uint8)
        q = np.round(uv[ok] * 4).astype(np.int32)
        near = np.linalg.norm(np.diff(pts[ok], axis=0), axis=1) < 0.008
        segs = np.stack([q[:-1][near], q[1:][near]], axis=1)
        cv2.polylines(canvas, list(segs.reshape(-1, 2, 2)), False, 0, 1, cv2.LINE_8, 2)
        mdt = cv2.distanceTransform(canvas, cv2.DIST_L2, 3)
        if blur > 0.5:
            mdt = cv2.GaussianBlur(mdt, (0, 0), blur)
        out.append(np.minimum(_sample(mdt, px), cap))
    return np.concatenate(out)


def _lm(res, p, steps, lo, hi, free, iterations):
    """Levenberg-Marquardt on the ``free`` parameters (numeric Jacobian, box bounds)."""
    r = res(p)
    cost = float(r @ r)
    lam = 1e-2
    idx = np.flatnonzero(free)
    for _ in range(iterations):
        jac = np.empty((len(r), len(idx)))
        for j, i in enumerate(idx):
            q = p.copy()
            q[i] += steps[i]
            jac[:, j] = (res(q) - r) / steps[i]
        jtj, jtr = jac.T @ jac, jac.T @ r
        gain = 0.0
        while lam < 1e8:
            q = p.copy()
            q[idx] = p[idx] - np.linalg.solve(jtj + lam * np.diag(np.diag(jtj) + 1e-9), jtr)
            q = np.clip(q, lo, hi)
            rq = res(q)
            cq = float(rq @ rq)
            if cq < cost:
                gain = cost - cq
                p, r, cost, lam = q, rq, cq, max(lam * 0.3, 1e-6)
                break
            lam *= 10
        if gain < 1e-5 * cost:
            break
    return p, r


def fit_camera(frames: list[FitFrame], board: Board, start: CameraConfig,
               iterations: int = 60,
               hfov_starts: tuple[float, ...] = (95.0, 110.0, 125.0)) -> FitResult:
    """The field of view changes the cost only a little (the lines cover the middle of
    the picture), so a single start can stop short; fit from several and keep the best."""
    best: FitResult | None = None
    for hfov in hfov_starts or (start.hfov_deg,):
        res = _fit_once(frames, board, replace(start, hfov_deg=hfov), iterations)
        if best is None or res.rms_px < best.rms_px:
            best = res
    assert best is not None
    return best


def _fit_once(frames: list[FitFrame], board: Board, start: CameraConfig,
              iterations: int = 60) -> FitResult:
    """Coarse to fine: first only the tilt, field of view and car poses against a
    blurred, far-reaching line distance (finds the right lines), then everything
    against the sharp distance (lines land on lines)."""
    h, w = frames[0].image.shape[:2]
    cam0 = replace(start, width_px=w, height_px=h)
    horizon = CameraModel(cam0).horizon_v()
    masks = [line_mask(f.image, horizon - 0.12 * h) for f in frames]
    rng = np.random.default_rng(0)
    seen = []
    for m in masks:   # clearly seen line pixels, well below the horizon (no wall clutter)
        vs, us = np.nonzero(m[int(horizon + 0.12 * h):])
        pts = np.stack([us, vs + int(horizon + 0.12 * h)], axis=1).astype(np.float64)
        if len(pts) > 400:
            pts = pts[rng.choice(len(pts), 400, replace=False)]
        seen.append(pts)
    dts = [cv2.distanceTransform(255 - m, cv2.DIST_L2, 3).astype(np.float32) for m in masks]
    ref_poses = [board.pose_at(f.s_m, f.left_m, math.radians(f.yaw_deg)) for f in frames]
    allp = all_line_points(board)
    ref_pts = [board_line_points(board, p, allp=allp) for p in ref_poses]
    nf = len(frames)
    p = np.array([cam0.height_m, cam0.pitch_deg, cam0.hfov_deg, cam0.distortion[0]] + [0.0] * 3 * nf)
    steps = np.array([c[1] for c in CAM_PARAMS] + [1e-4, 1e-4, 0.02] * nf)
    lo = np.array([c[2] for c in CAM_PARAMS] + [-0.06, -0.04, -12.0] * nf)
    hi = np.array([c[3] for c in CAM_PARAMS] + [0.06, 0.04, 12.0] * nf)

    def unpack(q: npt.NDArray[np.float64]) -> tuple[CameraConfig, list[Pose]]:
        cam = _with(cam0, q[:4])
        poses = [ref.moved(q[4 + 3 * i], q[5 + 3 * i], math.radians(q[6 + 3 * i]))
                 for i, ref in enumerate(ref_poses)]
        return cam, poses

    stages = (  # (blur sigma px, cap px, free camera params: height, pitch, hfov, k1)
        (0.012 * w, 0.08 * w, (False, True, True, False)),
        (0.004 * w, 0.03 * w, (True, True, True, False)),
        # k1 stays: with lines only in the middle of the picture it trades with hfov
        (0.0015 * w, 0.015 * w, (True, True, True, False)),
    )
    r = np.zeros(1)
    for sigma, cap, cam_free in stages:
        blurred = [cv2.GaussianBlur(d, (0, 0), max(sigma, 0.5)) for d in dts]

        def res(q: npt.NDArray[np.float64], blurred=blurred, cap=cap) -> npt.NDArray[np.float64]:
            cam, poses = unpack(q)
            return _residuals(cam, poses, blurred, ref_pts, ref_poses, seen, cap, sigma)

        free = np.array(list(cam_free) + [True] * 3 * nf)
        p, r = _lm(res, p, steps, lo, hi, free, iterations)
    final_cap = stages[-1][1]
    cam, poses = unpack(p)
    return FitResult(cam, poses, math.sqrt(float(r @ r) / len(r)),
                     float(np.mean(r < 0.005 * w)))


def main(argv: list[str] | None = None) -> int:
    """``python -m rc_autodrive.camera.fit runs/<a> runs/<b> ... [--s 0.05] [--frame 5]``

    Each run's frame ``--frame`` must show the car standing ``--s`` meters along the
    board's middle line (default: just placed at the start). Prints the fitted camera
    values for config.center.yaml."""
    import argparse
    from rc_autodrive.config import load_config
    ap = argparse.ArgumentParser(prog="python -m rc_autodrive.camera.fit")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--config", default="config.center.yaml")
    ap.add_argument("--board", default=None, help="default: sim.board of the config")
    ap.add_argument("--s", type=float, default=0.05)
    ap.add_argument("--frame", type=int, default=5)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    board = Board.load(args.board or cfg.sim.board, cfg.lane)
    frames = []
    for run in args.runs:
        cap = cv2.VideoCapture(f"{run}/camera.mp4")
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
        ok, img = cap.read()
        if not ok:
            print(f"{run}: no frame {args.frame}")
            return 1
        frames.append(FitFrame(cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA), args.s))
    res = fit_camera(frames, board, cfg.camera)
    c = res.camera
    print(f"height_m: {c.height_m:.4f}\npitch_deg: {c.pitch_deg:.2f}\nhfov_deg: {c.hfov_deg:.2f}\n"
          f"rms {res.rms_px:.2f} px at 640x360, {res.inliers:.0%} of points within 3 px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
