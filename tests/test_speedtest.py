"""The speed test must find the sim car's real speed, and be safe to stop."""

from dataclasses import replace
from pathlib import Path

import pytest

from rc_autodrive.config import load_config
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.models import Mode
from rc_autodrive.sim.session import SimSession
from rc_autodrive.speedtest import Run, SpeedTestPilot, ask_distances, plan, report, speeds
from rc_autodrive.world.board import Board

CFG = load_config(Path(__file__).parents[1] / "config.live.yaml")
AUTO = RaceSnapshot(Mode.AUTO, 0.0, 45, 45)
STOPPED = RaceSnapshot(Mode.STOPPED, 0.0, 45, 45)


def _drive(speed_factor: float) -> list[Run]:
    """All runs in the simulator, each from the same start, measured with a perfect ruler."""
    cfg = replace(CFG, simcar=replace(CFG.simcar, speed_noise=0.0, steer_noise=0.0))
    real = replace(cfg.simcar, battery=speed_factor)
    board = Board.load("board_1217", cfg.lane)
    now = [0.0]
    pilot = SpeedTestPilot(cfg, plan([25.0, 32.0], 1), clock=lambda: now[0])
    while not pilot.finished:
        n = pilot.done
        ses = SimSession.from_config(replace(cfg, simcar=real), board, size=(320, 180))
        base = now[0]
        for _ in range(12):
            ses.next_frame()
        pilot.on_start()
        while pilot.done == n:
            frame = ses.next_frame().frame
            now[0] = base + ses.time_s
            ses.send(pilot.decide(frame, AUTO).command)
        assert ses.car.state.speed_mps == 0.0            # stopped by itself
        pilot.runs[n].distance_cm = ses.car.state.odometer_m * 100
    return pilot.runs


@pytest.mark.parametrize("factor", [1.0, 2.0])
def test_finds_the_real_speed_and_delay(factor):
    runs = _drive(factor)
    got = {s.throttle: s.speed_mps for s in speeds(runs)}
    curve = {25.0: 0.078, 32.0: 0.18}
    for thr, v in curve.items():
        assert got[thr] == pytest.approx(v * factor, rel=0.07)
    # stays on a 60 cm straight even when the car is twice as fast as the config says
    assert max(r.distance_cm for r in runs) < 60.0
    assert all(r.delay_s == pytest.approx(0.72, abs=0.17) for r in runs)
    assert "cm/s real" in report(CFG, runs)


def test_stop_ends_the_throttle_and_the_run_is_repeated():
    now = [0.0]
    pilot = SpeedTestPilot(CFG, plan([32.0], 1), clock=lambda: now[0])
    ses = SimSession.from_config(CFG, Board.load("board_1217", CFG.lane), size=(320, 180))
    frame = ses.next_frame().frame
    assert pilot.decide(frame, AUTO).command.speed == 0.0     # nothing moves before G
    pilot.on_start()
    assert pilot.decide(frame, AUTO).command.speed == 32.0
    now[0] = 0.3
    assert pilot.decide(frame, STOPPED).command.is_neutral    # X
    assert pilot.decide(frame, AUTO).command.speed == 0.0     # and it stays still until G
    assert pilot.done == 0 and "repeated" in pilot.banner


def test_typed_distances():
    runs = [Run(32.0, 0.7, held_s=0.7), Run(32.0, 1.4, held_s=1.4), Run(25.0, 1.0)]
    answers = iter(["abc", "12,5 cm", "25.1"])
    ask_distances(runs, ask=lambda _: next(answers))          # the undriven run is not asked
    assert [r.distance_cm for r in runs] == [12.5, 25.1, None]
    assert speeds(runs)[0].speed_mps == pytest.approx(0.18)
