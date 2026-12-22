"""Renders what the car's camera sees on a board, with a ground-truth label image.

Milestone 2 of the center-line redesign. Every pixel below the horizon is
traced to the floor with the same ``CameraModel`` the perception uses, then
looked up in a top-down texture of the board and the tile floor around it.
The label image comes from the board's own ground truth (``Board.label_map``),
so each pixel says whether it is the middle line, a side line, bare board or
off-board; perception is scored against it.

Lessons this models (see the redesign plan): the floor around the board has
dark tile grout that looks like lines, the room above the horizon has clutter,
light changes between runs (board median 59-145 gray), window glare washes
out the far band, the real stream is soft (H.265, defocus) and smears while
the car moves.

Speed: the ray for every pixel is fixed in the car frame, so only a rotation,
a shift and ``cv2.remap`` run per frame. Far pixels read a smaller copy of the
texture (a mip level chosen by each pixel's footprint), so thin far lines fade
the way they do on the real camera instead of flickering.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.camera.model import CameraModel
from rc_autodrive.config import CameraConfig
from rc_autodrive.world.board import Board, Label, LabelMap
from rc_autodrive.world.pose import Pose

FloatArray = npt.NDArray[np.float64]
Image = npt.NDArray[np.uint8]

SKY = 255   # label value for pixels above the horizon (never the board)


@dataclass(frozen=True)
class Look:
    """Colors of the world (BGR, 0-255). Defaults: the 12-17 board, white with black lines."""

    board_bgr: tuple[int, int, int] = (228, 230, 232)
    line_bgr: tuple[int, int, int] = (38, 38, 42)
    tile_bgr: tuple[int, int, int] = (140, 160, 175)     # beige floor tiles (Kfir's photo)
    grout_bgr: tuple[int, int, int] = (95, 105, 115)
    tile_m: float = 0.60            # floor tiles (about 60 cm in the photo)
    grout_m: float = 0.004
    texture_noise: float = 3.0      # paper and tile grain (gray levels)
    wall_bgr: tuple[int, int, int] = (150, 165, 175)
    texture_m_per_px: float = 0.001


@dataclass(frozen=True)
class Glare:
    """A bright smooth patch in the image (window light on the board)."""

    center: tuple[float, float]     # fractions of width and height
    radius: tuple[float, float]     # fractions of width and height
    strength: float = 1.0           # 1 = burns to white in the middle


@dataclass(frozen=True)
class Effects:
    """Camera and room effects. The defaults are a clean picture."""

    gain: float = 1.0                   # exposure: < 1 = a dim room
    white_balance: tuple[float, float, float] = (1.0, 1.0, 1.0)   # B, G, R multipliers
    vignette: float = 0.0               # 0..1 darkening at the corners
    glare: tuple[Glare, ...] = ()
    defocus_px: float = 0.0             # gaussian sigma
    motion_px: float = 0.0              # smear length while moving (pixels)
    motion_angle_deg: float = 90.0      # 90 = vertical smear (driving forward)
    noise_std: float = 0.0              # sensor noise (gray levels)
    jpeg_quality: int = 0               # 0 = off; stands in for the stream's H.265
    seed: int = 0

    @classmethod
    def real_like(cls, seed: int = 0) -> "Effects":
        """What a typical still frame of the real car looks like."""
        return cls(vignette=0.25, defocus_px=1.0, noise_std=3.0, jpeg_quality=60, seed=seed)


@dataclass
class Rendered:
    image: Image                        # BGR camera frame
    labels: npt.NDArray[np.uint8]       # Label per pixel; SKY above the horizon
    glare: npt.NDArray[np.bool_]        # pixels the glare washed out (perception may not see lines)
    pose: Pose = field(default_factory=lambda: Pose(0.0, 0.0, 0.0))


class Renderer:
    """Draws camera frames of one board for one camera."""

    def __init__(self, board: Board, camera: CameraConfig, size: tuple[int, int] | None = None,
                 look: Look | None = None, floor_margin_m: float = 1.5, levels: int = 4) -> None:
        self.board = board
        if look is None:     # the board's own colors (board.yaml look:), else the defaults
            look = replace(Look(), **{k: (tuple(v) if isinstance(v, list) else v)
                                      for k, v in board.look.items()})
        self.look = look
        w, h = size or (camera.width_px, camera.height_px)
        # the camera at the rendered size: same lens, fewer pixels
        self.camera = CameraModel(replace(camera, width_px=w, height_px=h))
        self.size = (w, h)
        self.labelmap: LabelMap = board.label_map(look.texture_m_per_px, floor_margin_m)
        self._levels = self._build_textures(levels)
        us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        uv = np.stack([us.ravel(), vs.ravel()], axis=1)
        ground, hit = self.camera.pixel_to_ground(uv)
        self._hit = hit.reshape(h, w)
        g = np.where(hit[:, None], ground, 0.0)
        self._gx = g[:, 0].reshape(h, w).astype(np.float32)     # car-frame floor point per pixel
        self._gy = g[:, 1].reshape(h, w).astype(np.float32)
        level_of = self._footprint_levels(ground, hit, (h, w), len(self._levels))
        # flat pixel indices per mip level (only floor pixels), so a frame is a few remaps
        flat_hit = self._hit.ravel()
        self._level_px = [np.flatnonzero((level_of.ravel() == lvl) & flat_hit)
                          for lvl in range(len(self._levels))]
        self._background = self._wall((h, w))

    # -- one-time setup -------------------------------------------------------
    def _build_textures(self, levels: int) -> list[Image]:
        lk, lm = self.look, self.labelmap
        h, w = lm.labels.shape
        tex = np.empty((h, w, 3), np.uint8)
        tex[:] = lk.tile_bgr
        # grout lines on the floor: dark straight lines, the classic false "line"
        rows = (np.arange(h) * lm.m_per_px + lm.origin[1]) % lk.tile_m < lk.grout_m
        cols = (np.arange(w) * lm.m_per_px + lm.origin[0]) % lk.tile_m < lk.grout_m
        tex[rows[::-1], :] = lk.grout_bgr
        tex[:, cols] = lk.grout_bgr
        labels = lm.labels
        tex[labels != Label.OFF_BOARD] = lk.board_bgr
        lines = np.isin(labels, (Label.MIDDLE, Label.SIDE_LEFT, Label.SIDE_RIGHT))
        tex[lines] = lk.line_bgr
        tex[labels == Label.OBSTACLE] = (55, 60, 70)
        self._paint_marks(tex)
        if lk.texture_noise > 0:
            grain = np.random.default_rng(12345).normal(0.0, lk.texture_noise, (h, w, 1))
            tex = np.clip(tex + grain, 0, 255).astype(np.uint8)
        out = [tex]
        for _ in range(levels - 1):
            out.append(cv2.pyrDown(out[-1]))
        return out

    def _paint_marks(self, tex: Image) -> None:
        """Other things on the board (board.yaml marks:), e.g. a road sign: never a lane line."""
        lm = self.labelmap
        h = lm.labels.shape[0]
        for mark in self.board.marks:
            if "disk" not in mark:
                continue
            x, y = mark["disk"]
            col = int(round((x - lm.origin[0]) / lm.m_per_px))
            row = int(round(h - (y - lm.origin[1]) / lm.m_per_px))
            r = int(round(float(mark.get("radius_m", 0.03)) / lm.m_per_px))
            cv2.circle(tex, (col, row), r, tuple(int(c) for c in mark.get("bgr", (40, 40, 200))), -1)
            if "ring_bgr" in mark:
                cv2.circle(tex, (col, row), r, tuple(int(c) for c in mark["ring_bgr"]),
                           max(1, int(round(0.004 / lm.m_per_px))))

    def _footprint_levels(self, ground: FloatArray, hit: npt.NDArray[np.bool_],
                          shape: tuple[int, int], levels: int) -> npt.NDArray[np.int8]:
        """Mip level per pixel: how many texture pixels one image pixel covers."""
        h, w = shape
        g = np.where(hit[:, None], ground, np.nan).reshape(h, w, 2)
        dv = np.linalg.norm(np.diff(g, axis=0, append=g[-1:]), axis=2)
        du = np.linalg.norm(np.diff(g, axis=1, append=g[:, -1:]), axis=2)
        foot = np.fmax(du, dv) / self.look.texture_m_per_px
        lvl = np.floor(np.log2(np.maximum(np.nan_to_num(foot, nan=1.0), 1.0)))
        return np.clip(lvl, 0, levels - 1).astype(np.int8)

    def _wall(self, shape: tuple[int, int]) -> Image:
        """Above the horizon: a plain wall with a dark baseboard and some clutter."""
        h, w = shape
        img = np.empty((h, w, 3), np.uint8)
        img[:] = self.look.wall_bgr
        rng = np.random.default_rng(7)
        for _ in range(6):           # furniture-like blocks of other colors
            x0, bw = rng.integers(0, w), rng.integers(w // 12, w // 4)
            top = rng.integers(0, max(1, h // 3))
            img[top:, x0:x0 + bw] = rng.integers(60, 230, 3)
        horizon = int(round(self.camera.horizon_v()))
        base = slice(max(0, horizon - max(2, h // 40)), max(0, horizon))
        img[base] = (70, 72, 75)
        return img

    # -- per frame ------------------------------------------------------------------
    def render(self, pose: Pose, effects: Effects = Effects()) -> Rendered:
        h, w = self.size[1], self.size[0]
        # car frame -> board -> texture pixel is one affine map: col = a gx + b gy + c, row = ...
        lm = self.labelmap
        c, s_ = math.cos(pose.yaw), math.sin(pose.yaw)
        k = 1.0 / lm.m_per_px
        rows_total = lm.labels.shape[0]
        mx = ((c * self._gx - s_ * self._gy) + (pose.x - lm.origin[0])) * k - 0.5
        my = rows_total - ((s_ * self._gx + c * self._gy) + (pose.y - lm.origin[1])) * k - 0.5
        mx, my = mx.astype(np.float32), my.astype(np.float32)
        image = self._background.copy()
        flat = image.reshape(-1, 3)
        for lvl, tex in enumerate(self._levels):
            idx = self._level_px[lvl]
            if idx.size == 0:
                continue
            scale = 1.0 / (1 << lvl)
            # remap only this level's pixels, packed into a block 4096 wide (remap's size limit)
            n = idx.size
            pad = (-n) % 4096
            sx = np.pad((mx.ravel()[idx] + 0.5) * scale - 0.5, (0, pad)).reshape(-1, 4096)
            sy = np.pad((my.ravel()[idx] + 0.5) * scale - 0.5, (0, pad)).reshape(-1, 4096)
            part = cv2.remap(tex, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                             borderValue=self.look.tile_bgr)
            flat[idx] = part.reshape(-1, 3)[:n]
        labels = cv2.remap(lm.labels, mx, my, cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=int(Label.OFF_BOARD))
        labels[~self._hit] = SKY
        image, glare = self._apply(image, effects)
        return Rendered(image, labels, glare, pose)

    def _corner_falloff(self) -> npt.NDArray[np.float32]:
        """0 in the middle of the image, 1 in the corners (for the vignette)."""
        if not hasattr(self, "_falloff"):
            w, h = self.size
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
            self._falloff = np.clip(r2 / 2.0, 0, 1).astype(np.float32)
        return self._falloff

    def _apply(self, image: Image, fx: Effects) -> tuple[Image, npt.NDArray[np.bool_]]:
        h, w = image.shape[:2]
        rng = np.random.default_rng(fx.seed)
        img = image.astype(np.float32)
        img *= np.asarray(fx.white_balance, np.float32) * fx.gain
        if fx.vignette > 0:
            img *= (1.0 - fx.vignette * self._corner_falloff())[..., None]
        glare = np.zeros((h, w), bool)
        for g in fx.glare:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            d2 = ((xx - g.center[0] * w) / (g.radius[0] * w)) ** 2 + ((yy - g.center[1] * h) / (g.radius[1] * h)) ** 2
            a = np.clip(1.0 - d2, 0.0, 1.0) * g.strength
            img = img * (1 - a[..., None]) + 255.0 * a[..., None]
            glare |= a > 0.8          # lines there are below 1/5 of their contrast
        if fx.motion_px >= 1.0:
            k = int(round(fx.motion_px)) | 1
            kernel = np.zeros((k, k), np.float32)
            kernel[k // 2, :] = 1.0 / k
            rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), fx.motion_angle_deg, 1.0)
            kernel = cv2.warpAffine(kernel, rot, (k, k))
            kernel /= max(kernel.sum(), 1e-6)
            img = cv2.filter2D(img, -1, kernel)
        if fx.defocus_px > 0:
            img = cv2.GaussianBlur(img, (0, 0), fx.defocus_px)
        if fx.noise_std > 0:
            img += rng.standard_normal(img.shape, dtype=np.float32) * np.float32(fx.noise_std)
        out = np.clip(img, 0, 255).astype(np.uint8)
        if fx.jpeg_quality > 0:
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(fx.jpeg_quality)])
            if ok:
                out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return out, glare


def label_preview(labels: npt.NDArray[np.uint8]) -> Image:
    """Colors for looking at a label image: middle green, left side blue, right side
    orange, board light gray, off-board dark gray, sky pale blue, obstacle red."""
    colors = {Label.OFF_BOARD: (80, 80, 80), Label.BOARD: (225, 225, 225),
              Label.MIDDLE: (60, 200, 60), Label.SIDE_LEFT: (220, 120, 40),
              Label.SIDE_RIGHT: (40, 140, 240), Label.OBSTACLE: (40, 40, 220), SKY: (215, 190, 160)}
    out = np.zeros(labels.shape + (3,), np.uint8)
    for k, c in colors.items():
        out[labels == k] = c
    return out

