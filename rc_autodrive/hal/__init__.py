"""Hardware abstraction layer. ``create_backend`` is the only entry point."""

from __future__ import annotations

from rc_autodrive.config import AppConfig, Backend
from rc_autodrive.hal.base import Camera, DriveOutput


def create_backend(cfg: AppConfig) -> tuple[Camera, DriveOutput]:
    """Build the camera + drive output for the configured backend.

    Imports happen here, lazily, so the mock backend runs on machines where
    the real-car libraries or network are not available.
    """
    if cfg.backend is Backend.MOCK:
        from rc_autodrive.hal.mock import MockCamera, MockDriveOutput
        return MockCamera(cfg.timing.processing_size), MockDriveOutput()
    if cfg.backend is Backend.UDP:
        from rc_autodrive.hal.udp_car import RtspCamera, UdpDriveOutput
        return RtspCamera(cfg.network, cfg.timing), UdpDriveOutput(cfg.network, cfg.protocol)
    from rc_autodrive.hal.sim import create_sim
    return create_sim(cfg)


__all__ = ["Camera", "DriveOutput", "create_backend"]
