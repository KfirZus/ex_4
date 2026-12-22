"""3D simulator backend (SRS section 8). See ``rc_autodrive.sim``."""

from __future__ import annotations

from rc_autodrive.config import AppConfig
from rc_autodrive.hal.base import Camera, DriveOutput


def create_sim(cfg: AppConfig) -> tuple[Camera, DriveOutput]:
    if cfg.sim.board:
        from rc_autodrive.sim.session import create_board_sim
        return create_board_sim(cfg)
    from rc_autodrive.sim.backend import create_sim as _create
    return _create(cfg)
