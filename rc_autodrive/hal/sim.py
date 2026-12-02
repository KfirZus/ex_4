"""3D simulator backend (SRS section 8). See ``rc_autodrive.sim``."""

from __future__ import annotations

from rc_autodrive.config import AppConfig
from rc_autodrive.hal.base import Camera, DriveOutput


def create_sim(cfg: AppConfig) -> tuple[Camera, DriveOutput]:
    from rc_autodrive.sim.backend import create_sim as _create
    return _create(cfg)
