"""Game-style manual driving: hold W to drive, S / SPACE brake, A / D steer."""

from __future__ import annotations

from rc_autodrive.manual_drive import FIRST_HOLD_S, REPEAT_HOLD_S, KeyHold, ManualDriver
from rc_autodrive.models import DriveCommand


def driver() -> ManualDriver:
    return ManualDriver(KeyHold("no such window", use_os_state=False))


def drive(d: ManualDriver, cmd: DriveCommand, t0: float, t1: float, speed: float = 35.0,
          step: float = 0.02) -> DriveCommand:
    t = t0
    while t <= t1 + 1e-9:
        cmd = d.update(cmd, speed, now=t)
        t += step
    return cmd


def test_w_drives_only_while_held() -> None:
    d = driver()
    d.keys.press("w", now=0.0)
    cmd = drive(d, DriveCommand.neutral(), 0.0, 0.2)
    assert cmd.speed == 35.0
    for t in (0.5, 0.53, 0.56, 0.59):                  # the OS auto-repeat keeps it held
        d.keys.press("w", now=t)
    cmd = drive(d, cmd, 0.2, 0.59 + REPEAT_HOLD_S - 0.02)
    assert cmd.speed == 35.0
    cmd = drive(d, cmd, 0.59 + REPEAT_HOLD_S + 0.01, 1.0)   # let go: no throttle
    assert cmd.speed == 0.0


def test_s_and_space_brake_over_w() -> None:
    for brake in ("s", " "):
        d = driver()
        d.keys.press("w", now=0.0)
        d.keys.press(brake, now=0.0)
        assert d.update(DriveCommand.neutral(), 35.0, now=0.0).speed == 0.0


def test_a_d_steer_gradually_and_return_to_straight() -> None:
    d = driver()
    d.keys.press("a", now=0.0)
    cmd = drive(d, DriveCommand.neutral(), 0.0, 0.1)
    assert 0.0 < cmd.steering < 50.0                   # turning left, not at once
    cmd = drive(d, cmd, 0.1, FIRST_HOLD_S - 0.02)
    assert cmd.steering == 0.0                         # full left while held
    cmd = drive(d, cmd, FIRST_HOLD_S + 0.01, FIRST_HOLD_S + 0.5)
    assert cmd.steering == 50.0                        # let go: back to straight
    d.keys.press("d", now=2.0)
    cmd = drive(d, cmd, 2.0, 2.4)
    assert cmd.steering == 100.0                       # full right


def test_reset_releases_every_key() -> None:
    d = driver()
    d.keys.press("w", now=0.0)
    d.reset()
    assert d.update(DriveCommand.neutral(), 35.0, now=0.01).speed == 0.0
