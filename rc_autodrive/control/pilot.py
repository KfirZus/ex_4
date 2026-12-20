"""Pilot interface: turns a frame into a drive command.

``LanePilot`` (control/lane_pilot.py) is the real one. ``HoldPilot`` keeps the
car still and is used to test the loop and safety parts on their own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.models import DriveCommand, Frame

if TYPE_CHECKING:
    from rc_autodrive.config import CameraConfig, CarConfig, PilotConfig
    from rc_autodrive.perception.lane import LaneGeometry


@dataclass(frozen=True)
class PilotOutput:
    command: DriveCommand
    line_found: bool = False
    debug: dict[str, float] = field(default_factory=dict)  # slope, error, ... for the screen
    geometry: "LaneGeometry | None" = None                 # detected line, for the overlay


class Pilot(Protocol):
    def decide(self, frame: Frame, race: RaceSnapshot) -> PilotOutput: ...


class HoldPilot:
    """Placeholder: steering straight, speed 0. Never moves the car."""

    def decide(self, frame: Frame, race: RaceSnapshot) -> PilotOutput:
        return PilotOutput(DriveCommand.neutral(), line_found=False)


def make_pilot(pilot_cfg: "PilotConfig", cam: "CameraConfig", car: "CarConfig") -> Pilot:
    """The pilot ``pilot.mode`` asks for: ``race`` (RacePilot) or ``lane`` (the PD LanePilot)."""
    if pilot_cfg.mode == "lane":
        from rc_autodrive.control.lane_pilot import LanePilot
        return LanePilot(pilot_cfg, cam, car)
    from rc_autodrive.control.race_pilot import RacePilot
    return RacePilot(pilot_cfg, cam, car)
