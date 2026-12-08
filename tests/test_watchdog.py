import time

from rc_autodrive.config import SafetyConfig
from rc_autodrive.hal.base import LatestFrameBuffer
from rc_autodrive.hal.mock import MockDriveOutput
from rc_autodrive.models import DriveCommand
from rc_autodrive.safety import CommandSender, TripReason, Watchdog

import numpy as np

# Ramp effectively off here: these tests check the latch, not the ramp.
SAFETY = SafetyConfig(stop_burst_count=3, stop_burst_interval_s=0.001, throttle_ramp_pct_per_s=1e9)


def make() -> tuple[MockDriveOutput, CommandSender, LatestFrameBuffer, Watchdog]:
    drive = MockDriveOutput()
    sender = CommandSender(drive, 20.0, SAFETY)
    frames = LatestFrameBuffer()
    return drive, sender, frames, Watchdog(SAFETY, sender, frames)


def test_sender_starts_latched_fr25() -> None:
    _, sender, _, _ = make()
    sender.set_command(DriveCommand(80, 50))
    assert sender.current().is_neutral


def test_loop_stall_trips_and_neutralises() -> None:
    drive, sender, frames, wd = make()
    wd.arm()
    sender.set_command(DriveCommand(80, 50))
    frames.put(np.zeros((2, 2, 3), np.uint8))
    now = time.monotonic()
    assert wd.check_once(now + SAFETY.loop_stall_timeout_s + 0.01) is TripReason.LOOP_STALL
    assert sender.current().is_neutral
    assert drive.count() == SAFETY.stop_burst_count  # stop burst sent directly
    assert all(c.is_neutral for _, c in drive.sent)


def test_frame_timeout_trips_fr4() -> None:
    _, sender, frames, wd = make()
    wd.arm()
    frames.put(np.zeros((2, 2, 3), np.uint8))
    later = time.monotonic() + SAFETY.frame_timeout_s + 0.01
    wd.pet()
    # keep loop alive, frames stale
    with wd._lock:  # noqa: SLF001 - simulate a loop that pets right up to `later`
        wd._last_pet = later
    assert wd.check_once(later) is TripReason.FRAME_TIMEOUT


def test_disarmed_watchdog_does_nothing() -> None:
    _, _, _, wd = make()
    assert wd.check_once(time.monotonic() + 100) is None


def test_emergency_stop_latches_until_rearm() -> None:
    _, sender, _, wd = make()
    wd.arm()
    wd.trip(TripReason.EMERGENCY_STOP)
    sender.set_command(DriveCommand(50, 60))
    assert sender.current().is_neutral and wd.tripped is TripReason.EMERGENCY_STOP
    wd.arm()
    sender.set_command(DriveCommand(50, 60))
    assert sender.current().speed == 60 and wd.tripped is None


def test_throttle_ramps_up_but_stops_instantly() -> None:
    """Battery protection: throttle rises gradually, a stop is never delayed."""
    sender = CommandSender(MockDriveOutput(), 20.0, SafetyConfig(throttle_ramp_pct_per_s=100.0))
    sender.release()
    sender.set_command(DriveCommand(50.0, 60.0))
    first = sender.current().speed
    assert first < 10.0                        # no jump straight to 60 %
    time.sleep(0.3)
    mid = sender.current().speed
    assert first < mid < 60.0                  # rising at ~100 %/s
    sender.set_command(DriveCommand(50.0, 0.0))
    assert sender.current().speed == 0.0       # stop is immediate
