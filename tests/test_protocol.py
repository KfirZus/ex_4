from rc_autodrive.config import ProtocolConfig
from rc_autodrive.hal.protocol import PacketBuilder
from rc_autodrive.models import DriveCommand


def test_neutral_packet_matches_base_controller() -> None:
    # Base controller: steering 0x80, throttle 0x80, checksum = 0x80^0x80^0x80.
    pkt = PacketBuilder(ProtocolConfig()).build(DriveCommand.neutral())
    assert len(pkt) == 16
    assert pkt[9] == 0x80 and pkt[10] == 0x80
    assert pkt[14] == 0x80 ^ 0x80 ^ 0x80
    assert pkt.hex(" ") == "ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99"


def test_steering_mapping_fr42() -> None:
    b = PacketBuilder(ProtocolConfig())
    assert b.steering_byte(0) == 0x40
    assert b.steering_byte(50) == 0x80
    assert b.steering_byte(100) == 0xC0
    assert b.steering_byte(-20) == 0x40 and b.steering_byte(150) == 0xC0


def test_invert_steering_switch() -> None:
    b = PacketBuilder(ProtocolConfig(invert_steering=True))
    assert b.steering_byte(0) == 0xC0 and b.steering_byte(100) == 0x40


def test_throttle_mapping_and_checksum() -> None:
    b = PacketBuilder(ProtocolConfig())
    pkt = b.build(DriveCommand(steering=75, speed=100))
    assert pkt[10] == 0xC0
    assert pkt[9] == 0xA0
    assert pkt[14] == pkt[9] ^ pkt[10] ^ pkt[11]


def test_drive_command_is_clipped_fr15() -> None:
    cmd = DriveCommand(steering=130, speed=-5)
    assert cmd.steering == 100 and cmd.speed == 0
