"""Visual odometry: how far the car moved and turned between two camera frames.

Each frame is warped to a top-down picture of the floor in front of the car
(a bird's-eye view, with the same ``CameraModel`` perception uses). Between
two frames the floor picture only shifts and rotates, so OpenCV's ECC image
alignment finds that rigid motion; converted back to meters it is the car's
move (forward, left) and turn.

Used by the calibration run (milestone 4) and, later, by the stop-and-go
controller to check each move landed where it was planned.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.camera.model import CameraModel
from rc_autodrive.config import CameraConfig

Image = npt.NDArray[np.uint8]


@dataclass(frozen=True)
class Motion:
    """The car's move from frame A to frame B, in A's car frame."""

    forward_m: float
    left_m: float
    turn_rad: float        # + = left
    score: float           # ECC correlation 0..1 (higher = surer)
    ok: bool


class BirdsEye:
    """Top-down floor picture: rows go from far (top) to near, columns from left to right."""

    def __init__(self, camera: CameraConfig, image_size: tuple[int, int],
                 x_range: tuple[float, float] = (0.06, 0.40), y_half_m: float = 0.20,
                 m_per_px: float = 0.0025) -> None:
        w, h = image_size
        self.model = CameraModel(replace(camera, width_px=w, height_px=h))
        self.x_near, self.x_far = x_range
        self.y_half = y_half_m
        self.res = m_per_px
        rows = int(round((self.x_far - self.x_near) / m_per_px)) + 1
        cols = int(round(2 * y_half_m / m_per_px)) + 1
        r, c = np.mgrid[0:rows, 0:cols].astype(np.float64)
        x = self.x_far - r * m_per_px
        y = self.y_half - c * m_per_px
        uv, ok = self.model.ground_to_pixel(np.stack([x.ravel(), y.ravel()], axis=1))
        ok &= self.model.in_image(uv)
        self._mx = np.where(ok, uv[:, 0], -1).reshape(rows, cols).astype(np.float32)
        self._my = np.where(ok, uv[:, 1], -1).reshape(rows, cols).astype(np.float32)
        mask = ok.reshape(rows, cols).astype(np.uint8) * 255
        # stay a few pixels inside the visible area: its rim is blurred by the remap
        self.mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
        self.shape = (rows, cols)
        self._o = np.array([self.x_far, self.y_half])

    def view(self, image: Image) -> npt.NDArray[np.float32]:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = gray.astype(np.float32)
        # high-pass: the lens darkens the corners (vignette) the same way in every frame;
        # left in, that fixed pattern pulls the match toward "no motion" (-20 % distance in
        # the sim). Only the floor's own detail is kept.
        sigma = max(2.0, gray.shape[1] / 80.0)
        detail = gray - cv2.GaussianBlur(gray, (0, 0), sigma)
        return cv2.remap(detail, self._mx, self._my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # -- metric <-> pixel warp -----------------------------------------------------
    def _warp_from_motion(self, fwd: float, left: float, turn: float) -> npt.NDArray[np.float32]:
        # p_A = R p_B + t (meters, car frames); pixel q: p = o + res * S q, S = [[0,-1],[-1,0]]
        c, s = math.cos(turn), math.sin(turn)
        rot = np.array([[c, -s], [s, c]])
        S = np.array([[0.0, -1.0], [-1.0, 0.0]])
        a = S @ rot @ S
        b = S @ (rot @ self._o + np.array([fwd, left]) - self._o) / self.res
        return np.hstack([a, b[:, None]]).astype(np.float32)

    def _motion_from_warp(self, warp: npt.NDArray[np.float32]) -> tuple[float, float, float]:
        a, b = warp[:, :2].astype(np.float64), warp[:, 2].astype(np.float64)
        turn = math.atan2(a[0, 1], a[0, 0])
        c, s = math.cos(turn), math.sin(turn)
        rot = np.array([[c, -s], [s, c]])
        S = np.array([[0.0, -1.0], [-1.0, 0.0]])
        t = S @ b * self.res - rot @ self._o + self._o
        return float(t[0]), float(t[1]), turn

    def motion(self, bev_a: npt.NDArray[np.float32], bev_b: npt.NDArray[np.float32],
               guess: tuple[float, float, float] = (0.0, 0.0, 0.0),
               min_score: float = 0.6) -> Motion:
        """The car's move from frame A to frame B (bird's-eye views of both)."""
        warp = self._warp_from_motion(*guess)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
        try:
            score, warp = cv2.findTransformECC(bev_b, bev_a, warp, cv2.MOTION_EUCLIDEAN, crit,
                                               self.mask, 5)
        except cv2.error:
            return Motion(*guess, score=0.0, ok=False)
        fwd, left, turn = self._motion_from_warp(warp)
        return Motion(fwd, left, turn, float(score), bool(score >= min_score))


class Odometer:
    """Follows the car frame by frame: each frame is matched to a key frame, and the
    key frame moves on after ``key_move_m`` or ``key_turn_deg``. Matching against a
    key frame instead of the previous frame keeps small per-frame errors from adding
    up (sim: 4 % distance error instead of 6-8 %)."""

    def __init__(self, eye: BirdsEye, key_move_m: float = 0.06, key_turn_deg: float = 15.0) -> None:
        self.eye = eye
        self.key_move_m = key_move_m
        self.key_turn = math.radians(key_turn_deg)
        self._key: npt.NDArray[np.float32] | None = None
        self._key_pose = (0.0, 0.0, 0.0)
        self._rel = (0.0, 0.0, 0.0)
        self._step = (0.0, 0.0, 0.0)
        self.pose = (0.0, 0.0, 0.0)          # x, y, yaw from the first frame
        self.lost = 0

    @staticmethod
    def _compose(p: tuple[float, float, float], d: tuple[float, float, float]) -> tuple[float, float, float]:
        c, s = math.cos(p[2]), math.sin(p[2])
        return (p[0] + c * d[0] - s * d[1], p[1] + s * d[0] + c * d[1], p[2] + d[2])

    def update(self, image: Image) -> Motion:
        """Add a frame; returns its match against the key frame (``pose`` is updated)."""
        view = self.eye.view(image)
        if self._key is None:
            self._key = view
            return Motion(0.0, 0.0, 0.0, 1.0, True)
        guess = tuple(r + d for r, d in zip(self._rel, self._step))
        m = self.eye.motion(self._key, view, guess)   # type: ignore[arg-type]
        if not m.ok:
            # keep the guess (constant motion) and start over from this frame
            self.lost += 1
            rel = guess
        else:
            rel = (m.forward_m, m.left_m, m.turn_rad)
        self._step = tuple(a - b for a, b in zip(rel, self._rel))   # type: ignore[assignment]
        self._rel = rel                                             # type: ignore[assignment]
        self.pose = self._compose(self._key_pose, rel)
        if (not m.ok or math.hypot(rel[0], rel[1]) > self.key_move_m
                or abs(rel[2]) > self.key_turn):
            self._key, self._key_pose, self._rel = view, self.pose, (0.0, 0.0, 0.0)
        return m
