"""Drive packet builder: the only place that knows the car's byte format.

SRS FR-42: the rest of the program speaks steering 0..100 and speed 0..100 %;
this module maps them linearly to the firmware's bytes and adds the XOR
checksum. Pure functions, no I/O, so it is unit-tested without a car.
"""

from __future__ import annotations

from rc_autodrive.config import ProtocolConfig
from rc_autodrive.models import DriveCommand


class PacketBuilder:
    def __init__(self, cfg: ProtocolConfig) -> None:
        self._cfg = cfg
        self._base = cfg.base_packet

    def steering_byte(self, steering: float) -> int:
        """0 -> full left byte, 50 -> center, 100 -> full right (piecewise linear).

        Two half-ranges, so the center byte is exact even if the firmware's
        left and right limits are not symmetric around it.
        """
        c = self._cfg
        value = 100.0 - steering if c.invert_steering else steering
        value = min(100.0, max(0.0, value))
        if value <= 50.0:
            span = c.steering_center - c.steering_full_left
            return round(c.steering_full_left + span * value / 50.0)
        span = c.steering_full_right - c.steering_center
        return round(c.steering_center + span * (value - 50.0) / 50.0)

    def throttle_byte(self, speed: float) -> int:
        """0 % -> stop byte, 100 % -> throttle_max. Forward only (no reverse, per the brief)."""
        c = self._cfg
        speed = min(100.0, max(0.0, speed))
        return round(c.throttle_stop + (c.throttle_max - c.throttle_stop) * speed / 100.0)

    def build(self, command: DriveCommand) -> bytes:
        c = self._cfg
        packet = bytearray(self._base)
        packet[c.steering_offset] = self.steering_byte(command.steering)
        packet[c.throttle_offset] = self.throttle_byte(command.speed)
        checksum = 0
        for offset in c.checksum_inputs:
            checksum ^= packet[offset]
        packet[c.checksum_offset] = checksum
        return bytes(packet)
