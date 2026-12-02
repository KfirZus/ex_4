"""3D simulator backend (SRS section 8). Placeholder until SOW WP-1.3 to WP-1.6.

It will implement the same Camera / DriveOutput interfaces, so the control
loop runs on it unchanged (SRS SIM-10).
"""

from __future__ import annotations

from rc_autodrive.config import AppConfig
from rc_autodrive.hal.base import Camera, DriveOutput


def create_sim(cfg: AppConfig) -> tuple[Camera, DriveOutput]:
    raise NotImplementedError(
        "The 3D simulator is not built yet (SOW Phase 1). Use backend: mock for now."
    )
