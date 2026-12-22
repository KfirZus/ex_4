import time

from rc_autodrive.config import SafetyConfig
from rc_autodrive.hal.base import LatestFrameBuffer
from rc_autodrive.hal.mock import MockDriveOutput
from rc_autodrive.models import DriveCommand
from rc_autodrive.safety import CommandSender, TripReason, Watchdog

import numpy as np

SAFETY = SafetyConfig(stop_burst_count=3, stop_burst_interval_s=0.001)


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


def test_slow_loop_is_allowed_while_the_car_stands_still() -> None:
    """Stop-and-go looks at its still frames with zero throttle going out: a frame that
    takes longer than the moving limit must not trip (runs 2026-12-19 tripped 34 times)."""
    _, sender, frames, wd = make()
    wd.arm()
    sender.set_command(DriveCommand(50, 0))
    frames.put(np.zeros((2, 2, 3), np.uint8))
    now = time.monotonic()
    with sender._lock:  # noqa: SLF001 - zero throttle for 1 s; heartbeat alive throughout
        sender._still_since = now - 1.0
        sender._last_beat = now + 0.6
    with wd._lock:  # noqa: SLF001
        wd._last_pet = now
    assert wd.check_once(now + 0.6) is None
    with sender._lock:  # noqa: SLF001
        sender._last_beat = now + SAFETY.still_stall_timeout_s + 0.05
    assert wd.check_once(now + SAFETY.still_stall_timeout_s + 0.05) is TripReason.LOOP_STALL


def test_slow_loop_trips_at_once_when_the_car_may_be_moving() -> None:
    _, sender, frames, wd = make()
    wd.arm()
    sender.set_command(DriveCommand(50, 31))          # throttle on
    frames.put(np.zeros((2, 2, 3), np.uint8))
    assert sender.still_since == float("inf")
    sender.set_command(DriveCommand(50, 0))           # just let go: may still be rolling
    now = time.monotonic()
    with wd._lock:  # noqa: SLF001
        wd._last_pet = now
    assert wd.check_once(now + SAFETY.loop_stall_timeout_s + 0.05) is TripReason.LOOP_STALL
