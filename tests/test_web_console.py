"""Web console (rc_autodrive.web): API, manual dead man's switch, speed sliders."""

import json
import threading
import time
import urllib.request
from dataclasses import replace
from pathlib import Path

from rc_autodrive.app import App
from rc_autodrive.config import AppConfig, LoggingConfig, RaceConfig
from rc_autodrive.control.pilot import PilotOutput
from rc_autodrive.control.race import RaceState
from rc_autodrive.models import DriveCommand, Mode
from rc_autodrive.web.server import KEY_TIMEOUT_S, WebConsole, WebKeyHold


class StraightPilot:
    def decide(self, frame, race):  # type: ignore[no-untyped-def]
        return PilotOutput(DriveCommand(50, race.straight_speed), line_found=True)


def cfg(tmp_path: Path) -> AppConfig:
    return replace(AppConfig(),
                   race=RaceConfig(duration_s=0, speeds_file=str(tmp_path / "s.json")),
                   logging=LoggingConfig(record_dir=str(tmp_path / "runs")))


def test_web_keys_release_by_themselves() -> None:
    keys = WebKeyHold()
    keys.set_keys({"w", "a", "q"}, now=10.0)
    assert keys.held("w", 10.1) and keys.held("a", 10.1)
    assert not keys.held("q", 10.1)                       # only driving keys
    assert not keys.held("w", 10.0 + KEY_TIMEOUT_S + 0.01)  # browser went quiet: released


def test_set_speeds_keeps_turn_at_most_straight(tmp_path: Path) -> None:
    race = RaceState(RaceConfig(speeds_file=str(tmp_path / "s.json")))
    race.set_speeds(40, 60)
    snap = race.snapshot()
    assert (snap.straight_speed, snap.turn_speed) == (40, 40)
    race.set_speeds(straight=20)
    assert race.snapshot().turn_speed == 20
    assert json.loads((tmp_path / "s.json").read_text()) == {"straight_speed": 20, "turn_speed": 20}


def _post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=5))


def test_web_console_drives_and_stops(tmp_path: Path) -> None:
    app = App(cfg(tmp_path), pilot=StraightPilot())
    console = WebConsole(app, "127.0.0.1", 0)
    base = console.url.replace("localhost", "127.0.0.1")
    app._start_threads()
    console.start()
    stop = threading.Event()

    def main_loop() -> None:
        while not stop.is_set() and not console.quit_requested.is_set():
            console.tick()
            time.sleep(0.015)
    loop = threading.Thread(target=main_loop, daemon=True)
    loop.start()
    try:
        assert b"RC Auto-Driver" in urllib.request.urlopen(base, timeout=5).read()
        _post(base + "api/speeds", {"straight": 30, "turn": 20})
        assert _post(base + "api/action", {"action": "start"}) == {"value": None}
        time.sleep(0.4)
        state = json.load(urllib.request.urlopen(base + "api/state?since=0", timeout=5))
        assert state["status"]["mode"] == "auto"
        assert state["samples"] and state["samples"][-1]["sp"] > 0
        assert (state["status"]["straight"], state["status"]["turn"]) == (30, 20)

        assert _post(base + "api/action", {"action": "stop"}) == {"value": None}
        assert app.race.snapshot().mode is Mode.STOPPED
        assert "error" in _post(base + "api/action", {"action": "nope"})

        _post(base + "api/action", {"action": "mode"})            # free manual driving
        _post(base + "api/keys", {"keys": ["w"]})
        time.sleep(0.1)
        assert app.loop.manual.speed == 30
        time.sleep(KEY_TIMEOUT_S + 0.1)                           # no re-send: dead man's switch
        assert app.loop.manual.speed == 0

        _post(base + "api/action", {"action": "quit"})
        assert console.quit_requested.wait(1.0)
    finally:
        stop.set()
        loop.join(1.0)
        app._shutdown()
        console.stop()
