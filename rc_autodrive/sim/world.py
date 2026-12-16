"""Simulated world: track + car + camera + WiFi delays + lap scoring.

``SimWorld`` advances in fixed steps and can run faster than real time for
benchmarks (SRS SIM-13). Video and command delays model the WiFi link
(SIM-8). Lap counting and lane-exit detection are for benchmarks only
(SIM-12); real races are still counted by the observer.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt

from rc_autodrive.config import AppConfig
from rc_autodrive.models import DriveCommand, FarStrip
from rc_autodrive.sim.camera import FpvCamera
from rc_autodrive.sim.car_model import BicycleCar
from rc_autodrive.sim.track import Track
from rc_autodrive.sim.vehicle import load_vehicle


@dataclass
class Score:
    laps: int = 0
    time_s: float = 0.0
    out_of_lane_s: float = 0.0
    max_offset_m: float = 0.0
    sum_abs_offset: float = 0.0
    sum_speed: float = 0.0
    samples: int = 0
    lap_times: list[float] | None = None

    @property
    def mean_offset_m(self) -> float:
        return self.sum_abs_offset / self.samples if self.samples else 0.0

    @property
    def mean_speed_mps(self) -> float:
        return self.sum_speed / self.samples if self.samples else 0.0


class SimWorld:
    def __init__(self, cfg: AppConfig, track: Track | None = None, seed: int = 2) -> None:
        self.cfg = cfg
        self.track = track or Track.build(cfg.sim)
        x, y, yaw = self.track.start_pose()
        # A track that names the real car's spec file drives the sim car with it;
        # the pilot keeps its own (measured) model, cfg.car (see sim.vehicle).
        self.vehicle = load_vehicle(self.track.vehicle) if self.track.vehicle else None
        base = self.vehicle.sim_car(cfg.car) if self.vehicle else cfg.car
        if cfg.sim.car_speed == "measured":
            # The spec's 3 km/h is ~6x what the real car does (0.05 m/s at 35 %),
            # so throttle % tuned on a spec-speed sim car were far too low for the
            # real car. Drive the sim car as fast as measured, like the real one.
            base = replace(base, max_speed_mps=cfg.car.max_speed_mps)
        car_cfg = replace(base, max_speed_mps=base.max_speed_mps * cfg.sim.real_speed_factor,
                          max_steer_deg=base.max_steer_deg * cfg.sim.real_steer_factor)
        self.car = BicycleCar(car_cfg, x, y, yaw, cfg.sim.real_left_steer_factor)
        self.camera = FpvCamera(cfg.camera, cfg.sim, cfg.timing.processing_size, seed)
        # pilot.far_preview reads the far floor at the real camera's full size: render that band too
        self.far_camera = None
        if cfg.pilot.far_preview and cfg.sim.far_size[0] > 0:
            self.far_camera = FpvCamera(cfg.camera, replace(cfg.sim, supersample=1, shake_deg=0.0),
                                        cfg.sim.far_size, seed, band=cfg.pilot.far_band)
        self.time_s = 0.0
        self.score = Score(lap_times=[])
        self._commands: collections.deque[tuple[float, DriveCommand]] = collections.deque()
        self._applied = DriveCommand.neutral()
        self._progress_idx, _ = self.track.nearest(x, y)
        self._lane_idx = self._progress_idx
        self._dist_since_lap = 0.0
        self._last_lap_t = 0.0
        self.offset_m = 0.0

    # -- commands with WiFi delay ---------------------------------------------
    def send(self, command: DriveCommand) -> None:
        self._commands.append((self.time_s + self.cfg.sim.command_delay_s, command))

    def _current_command(self) -> DriveCommand:
        while self._commands and self._commands[0][0] <= self.time_s:
            self._applied = self._commands.popleft()[1]
        return self._applied

    # -- physics + scoring -------------------------------------------------------
    def step(self, dt: float) -> None:
        self.car.step(self._current_command(), dt)
        self.time_s += dt
        st = self.car.state
        idx, offset = self.track.nearest(st.x, st.y)
        n = len(self.track.center)
        delta = (idx - self._progress_idx + n // 2) % n - n // 2  # signed index step
        self._progress_idx = idx
        step_m = self.track.length_m / n
        self._dist_since_lap += delta * step_m
        if self._dist_since_lap >= self.track.length_m:
            self._dist_since_lap -= self.track.length_m
            self.score.laps += 1
            assert self.score.lap_times is not None
            self.score.lap_times.append(self.time_s - self._last_lap_t)
            self._last_lap_t = self.time_s
        self.offset_m = offset
        sc = self.score
        sc.time_s = self.time_s
        sc.samples += 1
        sc.sum_abs_offset += abs(offset)
        sc.sum_speed += st.speed_mps
        sc.max_offset_m = max(sc.max_offset_m, abs(offset))
        self._lane_idx = idx
        if abs(offset) > self.track.lane_limit(idx, offset):
            sc.out_of_lane_s += dt

    def render(self) -> npt.NDArray[np.uint8]:
        st = self.car.state
        return self.camera.render(self.track, st.x, st.y, st.yaw)

    def render_far(self) -> FarStrip | None:
        """The far band at full size (pilot.far_preview), or None."""
        if self.far_camera is None:
            return None
        st = self.car.state
        img = self.far_camera.render(self.track, st.x, st.y, st.yaw)
        return FarStrip(img, self.far_camera.row0, self.cfg.sim.far_size)

    @property
    def out_of_lane(self) -> bool:
        return abs(self.offset_m) > self.track.lane_limit(self._lane_idx, self.offset_m)
