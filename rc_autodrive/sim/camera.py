"""FPV camera renderer: ray-casts a pinhole camera onto the 3D track floor.

For every pixel a ray leaves the lens (at the camera height, tilted down by
the pitch, with the real field of view). Where it hits the floor plane, the
floor texture is sampled; rays that miss the floor see the room's walls. This
is exact perspective for a flat floor, which is what the real track is.
(SRS SIM-1, SIM-5, SIM-7, SIM-9.)
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.config import CameraConfig, SimConfig
from rc_autodrive.sim.track import TEXTURE_M_PER_PX, Track

MAX_VIEW_M = 6.0  # floor farther than this fades into the wall color


class FpvCamera:
    """Pinhole camera fixed to the car.

    The floor is flat and the camera is rigid on the car, so where each pixel's
    ray hits the floor, in the car's own frame, never changes. That is worked
    out once here; each frame only rotates and shifts those points by the car's
    pose, which keeps rendering fast enough for 30+ fps (SRS NFR-SIM-3).
    """

    def __init__(self, cam: CameraConfig, sim: SimConfig, size: tuple[int, int],
                 seed: int = 2) -> None:
        self._sim = sim
        self._out_size = size
        ss = sim.supersample
        w, h = size[0] * ss, size[1] * ss
        self._f_out = (size[0] / 2) / math.tan(math.radians(cam.hfov_deg) / 2)
        f = (w / 2) / math.tan(math.radians(cam.hfov_deg) / 2)
        u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        xc = (u - w / 2) / f   # right
        yc = (v - h / 2) / f   # down
        pitch = math.radians(cam.pitch_deg)
        cp, sp = math.cos(pitch), math.sin(pitch)
        # Ray in the car frame: forward, left, up.
        r_fwd = cp - sp * yc
        r_left = -xc
        r_up = -sp - cp * yc
        hits = r_up < -1e-6
        t = np.where(hits, cam.height_m / np.maximum(-r_up, 1e-6), 0.0)
        self._fwd = (r_fwd * t).astype(np.float32)
        self._left = (r_left * t).astype(np.float32)
        dist = np.hypot(self._fwd, self._left)
        fade = np.clip((dist - MAX_VIEW_M * 0.6) / (MAX_VIEW_M * 0.4), 0.0, 1.0)
        self._fade = np.where(hits, fade, 1.0).astype(np.float32)[:, :, None]
        shade = np.linspace(1.05, 0.85, h, dtype=np.float32)[:, None, None]
        self._wall_term = (np.array(sim.wall_bgr, np.float32) * shade) * self._fade
        self._floor_keep = 1.0 - self._fade
        self._rng = np.random.default_rng(seed)

    def render(self, track: Track, x: float, y: float, yaw: float,
               light: float = 1.0) -> npt.NDArray[np.uint8]:
        """Return the BGR frame the car's camera sees at pose (x, y, yaw)."""
        sim = self._sim
        c, s = math.cos(yaw), math.sin(yaw)
        ox, oy = track.origin
        k = 1.0 / TEXTURE_M_PER_PX
        ck, sk = np.float32(c * k), np.float32(s * k)
        map_x = np.float32((float(x) - ox) * k) + ck * self._fwd - sk * self._left
        map_y = np.float32((oy - float(y)) * k) - sk * self._fwd - ck * self._left
        floor = cv2.remap(track.texture, map_x, map_y, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=sim.floor_bgr)
        img = floor.astype(np.float32) * self._floor_keep + self._wall_term
        if light != 1.0:
            img *= light
        if img.shape[1] != self._out_size[0]:
            img = cv2.resize(img, self._out_size, interpolation=cv2.INTER_AREA)
        if sim.shake_deg > 0:  # small pitch wobble = small vertical image shift
            dy = self._f_out * math.radians(self._rng.normal(0.0, sim.shake_deg))
            m = np.array([[1, 0, 0], [0, 1, dy]], dtype=np.float32)
            img = np.asarray(cv2.warpAffine(img, m, self._out_size,
                                            borderMode=cv2.BORDER_REPLICATE), np.float32)
        if sim.blur_px > 0:
            img = cv2.GaussianBlur(img, (0, 0), sim.blur_px)
        if sim.noise_std > 0:
            img += self._rng.normal(0.0, sim.noise_std, img.shape).astype(np.float32)
        out: npt.NDArray[np.uint8] = np.clip(img, 0, 255).astype(np.uint8)
        if sim.jpeg_quality > 0:
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, sim.jpeg_quality])
            if ok:
                out = np.asarray(cv2.imdecode(buf, cv2.IMREAD_COLOR), np.uint8)
        return out
