"""The window's keys work with Windows on English and on Hebrew."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from rc_autodrive.app import HEBREW_KEYS, App
from rc_autodrive.models import DriveCommand

HEBREW = {v: k for k, v in HEBREW_KEYS.items()}


def _pressed(code: int) -> tuple[bool, list[str]]:
    done: list[str] = []
    app = SimpleNamespace(
        loop=SimpleNamespace(manual=DriveCommand(50.0, 0.0),
                             set_manual=lambda c: done.append(f"manual {c.steering:.0f} {c.speed:.0f}")),
        race=SimpleNamespace(toggle_manual=lambda: done.append("mode") or SimpleNamespace(value="manual"),
                             adjust_straight=lambda d: done.append(f"straight {d}"),
                             adjust_turn=lambda d: done.append(f"turn {d}"),
                             snapshot=lambda: SimpleNamespace(turn_speed=38)),
        start_race=lambda: done.append("start"), emergency_stop=lambda: done.append("stop"),
        _screenshot=lambda: done.append("shot"))
    return App.handle_key(app, code), done


@pytest.mark.parametrize("key, does", [("g", "start"), ("x", "stop"), ("m", "mode"), ("p", "shot"),
                                       ("w", "manual 50 38"), ("a", "manual 45 0"), ("d", "manual 55 0"),
                                       ("c", "manual 50 0"), ("s", "manual 50 0")])
def test_keys_in_english_and_hebrew(key: str, does: str) -> None:
    for letter in (key, key.upper(), HEBREW[key]):
        assert _pressed(letter.encode("cp1255")[0]) == (True, [does])


def test_quit_and_unknown_keys() -> None:
    for code in (27, ord("q"), ord("Q"), HEBREW["q"].encode("cp1255")[0]):
        assert _pressed(code) == (False, [])
    for code in (0, 9, 217, 255, ord("k")):          # 217: no letter in code page 1255
        assert _pressed(code) == (True, [])
