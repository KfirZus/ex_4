"""Game-style manual driving: hold W to drive, S / SPACE to brake, A / D to steer.

Hold W: throttle at the straight speed (keys 1/2 change it; the sender's
throttle ramp still softens the start). Let go: throttle 0, the car rolls to
a stop. S or SPACE: throttle 0 at once (the car has no reverse: the protocol
is forward only). Hold A / D: the wheel turns toward full lock; let go: it
returns to straight. C: straight at once.

OpenCV's window reports key presses but no key releases, so "held" needs a
key-state source:
  * Windows: the real key state (GetAsyncKeyState), read only while the
    driving window is in front, so typing in another program never drives.
  * Elsewhere (or when that fails): the keyboard's auto-repeat. A key counts
    as held while its repeat presses keep coming; the first repeat arrives
    after ~0.5 s, so the first press holds that long.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable

from rc_autodrive.models import STEERING_STRAIGHT, DriveCommand

STEER_RATE = 250.0       # steering units per second toward full lock while A / D is held (0.2 s to lock)
RETURN_RATE = 300.0      # steering units per second back to straight once A / D is let go
FIRST_HOLD_S = 0.55      # repeat fallback: a single press counts as held this long (OS repeat delay)
REPEAT_HOLD_S = 0.15     # ...and once the key repeats, this long after the last repeat
MAX_DT_S = 0.1           # a stalled window loop does not make the wheel jump

_VK = {"w": 0x57, "a": 0x41, "s": 0x53, "d": 0x44, " ": 0x20}


def _windows_key_reader(window_title: str) -> Callable[[str], bool] | None:
    """Real key state on Windows, only while ``window_title`` is the front window."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        user32.FindWindowW.restype = ctypes.c_void_p
        user32.GetForegroundWindow.restype = ctypes.c_void_p
    except (AttributeError, OSError):
        return None

    def focused() -> bool:
        ours = user32.FindWindowW(None, window_title)
        return bool(ours) and user32.GetForegroundWindow() == ours

    def held(ch: str) -> bool:
        return bool(user32.GetAsyncKeyState(_VK[ch]) & 0x8000)

    held.focused = focused  # type: ignore[attr-defined]
    return held


class KeyHold:
    """Which driving keys are held down right now."""

    def __init__(self, window_title: str, use_os_state: bool = True) -> None:
        self._os = _windows_key_reader(window_title) if use_os_state else None
        self._first: dict[str, float] = {}
        self._last: dict[str, float] = {}

    def press(self, ch: str, now: float | None = None) -> None:
        """A key press (or auto-repeat) reported by the window."""
        now = time.monotonic() if now is None else now
        if now - self._last.get(ch, -1e9) > FIRST_HOLD_S:
            self._first[ch] = now                    # a new press, not a repeat
        self._last[ch] = now

    def release_all(self) -> None:
        self._first.clear()
        self._last.clear()

    def held(self, ch: str, now: float | None = None) -> bool:
        if self._os is not None and self._os.focused():   # type: ignore[attr-defined]
            return self._os(ch)
        now = time.monotonic() if now is None else now
        last = self._last.get(ch)
        if last is None:
            return False
        repeating = last > self._first.get(ch, last)
        return now - last < (REPEAT_HOLD_S if repeating else FIRST_HOLD_S)


class ManualDriver:
    """Turns held keys into a drive command, a little at a time (call ``update`` often)."""

    def __init__(self, keys: KeyHold) -> None:
        self.keys = keys
        self._t: float | None = None

    def update(self, current: DriveCommand, drive_speed: float, now: float | None = None) -> DriveCommand:
        now = time.monotonic() if now is None else now
        dt = 0.0 if self._t is None else max(0.0, min(MAX_DT_S, now - self._t))
        self._t = now
        held = self.keys.held
        brake = held("s", now) or held(" ", now)
        speed = float(drive_speed) if held("w", now) and not brake else 0.0
        left, right = held("a", now), held("d", now)
        steer = current.steering
        if left != right:
            target = 0.0 if left else 100.0                       # steering 0 = full left
            step = STEER_RATE * dt
            if (target - STEERING_STRAIGHT) * (steer - STEERING_STRAIGHT) < 0:
                steer = STEERING_STRAIGHT                          # changing sides: from straight at once
            steer = min(steer + step, target) if target > steer else max(steer - step, target)
        elif not left:
            step = RETURN_RATE * dt
            if steer > STEERING_STRAIGHT:
                steer = max(STEERING_STRAIGHT, steer - step)
            else:
                steer = min(STEERING_STRAIGHT, steer + step)
        return DriveCommand(steer, speed)

    def reset(self) -> None:
        self._t = None
        self.keys.release_all()
