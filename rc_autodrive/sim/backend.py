"""Live simulator backend for the app window (SRS SIM-10, SIM-11).

Implements the same Camera / DriveOutput interfaces as the real car, so the
control loop, watchdog and keys work unchanged. A background thread runs the
physics in real time, renders camera frames at the configured frame rate and
hands them over after the simulated WiFi video delay.
"""

from __future__ import annotations

import collections
import logging
import threading
import time

import numpy as np
import numpy.typing as npt

from rc_autodrive.config import AppConfig
from rc_autodrive.hal.base import Camera, DriveOutput
from rc_autodrive.models import DriveCommand, FarStrip
from rc_autodrive.sim.world import SimWorld

log = logging.getLogger(__name__)


class SimDriveOutput(DriveOutput):
    def __init__(self, world: SimWorld, lock: threading.Lock) -> None:
        self._world = world
        self._lock = lock

    def send(self, command: DriveCommand) -> None:
        with self._lock:
            self._world.send(command)


class SimCamera(Camera):
    def __init__(self, cfg: AppConfig) -> None:
        super().__init__()
        self.world = SimWorld(cfg)
        self.lock = threading.Lock()
        self._cfg = cfg
        self._running = threading.Event()
        self._thread: threading.Thread | None = None
        self._laps_logged = 0

    def start(self) -> None:
        self._running.set()
        self._thread = threading.Thread(target=self._run, name="sim", daemon=True)
        self._thread.start()
        log.info("simulator started", extra={"track": self._cfg.sim.track,
                                              "lap_m": round(self.world.track.length_m, 2)})

    def status_lines(self) -> list[str]:
        with self.lock:
            sc = self.world.score
            off = self.world.out_of_lane
            best = min(sc.lap_times) if sc.lap_times else None
        text = f"sim lap {sc.laps}" + (f"  best {best:.1f}s" if best else "")
        return [text + ("  OFF TRACK" if off else "")]

    def _run(self) -> None:
        sim = self._cfg.sim
        dt = 1.0 / sim.physics_hz
        frame_period = 1.0 / sim.fps
        pending: collections.deque[tuple[float, npt.NDArray[np.uint8], FarStrip | None]] = collections.deque()
        t_wall0 = time.monotonic()
        next_frame = 0.0
        while self._running.is_set():
            target = time.monotonic() - t_wall0
            image = far = None
            with self.lock:
                while self.world.time_s < target:
                    self.world.step(dt)
                if self.world.time_s >= next_frame:
                    image = self.world.render()
                    far = self.world.render_far()
                    next_frame += frame_period
                laps = self.world.score.laps
            if image is not None:
                pending.append((time.monotonic() + sim.video_delay_s, image, far))
            while pending and pending[0][0] <= time.monotonic():
                _, image, far = pending.popleft()
                self.buffer.put(image, far)
            if laps > self._laps_logged:
                self._laps_logged = laps
                log.info("lap", extra={"laps": laps})
            time.sleep(0.002)

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def create_sim(cfg: AppConfig) -> tuple[Camera, DriveOutput]:
    camera = SimCamera(cfg)
    return camera, SimDriveOutput(camera.world, camera.lock)
