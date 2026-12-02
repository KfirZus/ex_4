"""Pilot interface: turns a frame into a drive command.

The lane-following pilot (SRS 4.2 to 4.5, 4.9) arrives in the next milestone.
Until then ``HoldPilot`` keeps the car still, so the loop, watchdog and race
flow can be tested end to end without the car ever moving on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.models import DriveCommand, Frame


@dataclass(frozen=True)
class PilotOutput:
    command: DriveCommand
    line_found: bool = False
    debug: dict[str, float] = field(default_factory=dict)  # slope, error, ... for the overlay


class Pilot(Protocol):
    def decide(self, frame: Frame, race: RaceSnapshot) -> PilotOutput: ...


class HoldPilot:
    """Placeholder: steering straight, speed 0. Never moves the car."""

    def decide(self, frame: Frame, race: RaceSnapshot) -> PilotOutput:
        return PilotOutput(DriveCommand.neutral(), line_found=False)
