"""Milestone 4: the calibration drive gets back the numbers a sim car was built with."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from rc_autodrive.calib.analyze import _model_s, analyze, fit_move
from rc_autodrive.calib.plan import PARTS, CalibrationPilot, default_plan, plan_length_s, steer
from rc_autodrive.calib.simrun import exact, simulate
from rc_autodrive.config import RaceConfig, SimCarConfig, load_config
from rc_autodrive.control.race import RaceSnapshot, RaceState
from rc_autodrive.models import Frame, Mode
from rc_autodrive.world.board import Board

CFG = load_config("config.center.yaml")
# a car that differs from the config, so a fit that just echoes the config fails
TRUE = replace(exact(SimCarConfig()), breakaway_pct=40.0, keep_rolling_pct=33.0,
               right_lock_radius_m=0.10, coast_decel_mps2=1.5)


def _frame() -> Frame:
    return Frame(np.zeros((2, 2, 3), np.uint8), 0, 0.0)


def test_pilot_follows_the_plan_by_the_clock():
    moves = default_plan(("speed",), 30.0)
    assert [m.throttle for m in moves] == [30.0, 33.0, 36.0, 40.0]
    now = [100.0]
    pilot = CalibrationPilot(moves, clock=lambda: now[0])
    auto = RaceSnapshot(Mode.AUTO, 0.0, 45, 45)
    assert pilot.decide(_frame(), auto).command.is_neutral        # lead-in
    now[0] = 101.05
    cmd = pilot.decide(_frame(), auto).command
    assert (cmd.steering, cmd.speed) == (50, moves[0].throttle)
    now[0] = 101.0 + moves[0].hold_s + 0.05
    assert pilot.decide(_frame(), auto).command.speed == 0.0       # rest after the move
    now[0] = 100.0 + plan_length_s(moves) + 0.1
    assert pilot.decide(_frame(), auto).command.is_neutral and pilot.done


def test_start_part_stops_after_the_first_move_that_moved(tmp_path):
    from rc_autodrive.calib.plan import STATE_FILE, START_STEPS, schedule
    moves = default_plan(("start",))
    now = [0.0]
    pilot = CalibrationPilot(moves, clock=lambda: now[0], save_dir=tmp_path)
    auto = RaceSnapshot(Mode.AUTO, 0.0, 45, 45)
    still = np.full((180, 320, 3), 128, np.uint8)
    moved = still.copy()
    moved[120:, :160] = 30                    # the floor changed: the car moved
    starts = {s.move: s.t0_s for s in schedule(moves) if s.command.speed > 0}
    t = 0.0
    while t < 40.0:
        now[0] = t
        move = max([m for m, t0 in starts.items() if t0 <= t], default=-1)
        img = moved if move >= 3 and t > starts[3] + 0.5 else still
        pilot.decide(Frame(img, int(t * 25), t), auto)
        t += 0.04
    assert pilot.started_at_pct == START_STEPS[3]
    assert pilot.done
    assert json.loads((tmp_path / STATE_FILE).read_text())["start_pct"] == START_STEPS[3]


def test_pilot_is_neutral_unless_auto():
    pilot = CalibrationPilot(default_plan(("turns",)), clock=lambda: 5.0)
    out = pilot.decide(_frame(), RaceSnapshot(Mode.WAITING, 0.0, 45, 45))
    assert out.command.is_neutral


def test_every_part_has_moves_and_turns_alternate():
    for part in PARTS:
        assert default_plan((part,)), part
    turns = default_plan(("sharp",))
    assert [m.steering > 50 for m in turns] == [True, False] * 3
    assert steer(100) == 100 and steer(-100) == 0


def test_race_duration_zero_means_no_limit():
    race = RaceState(RaceConfig(duration_s=0.0, speeds_file="nonexistent_speeds.json"))
    race.start_race(now=0.0)
    assert not race.timer_expired(now=1e6)


def test_move_fit_recovers_a_clean_curve():
    ts = np.arange(0.0, 3.0, 0.04)
    ss = _model_s(ts, 0.72, 0.15, 0.17, 1.5, 0.8)
    t_on, tau, v, decel = fit_move(ts, ss, 0.8, 0.77)
    assert (t_on, tau, v, decel) == pytest.approx((0.72, 0.15, 0.17, 1.5), rel=0.02)


@pytest.fixture(scope="module")
def result():
    """The whole calibration in one run, as the operator drives it (car put back at the
    start before each part)."""
    from rc_autodrive.calib.simrun import simulate_all
    board = Board.load("board_1217", CFG.lane)
    rec, session, run = simulate_all(CFG, board, TRUE)
    assert run.finished and run.index == len(PARTS) - 1
    assert run.base == TRUE.breakaway_pct                      # found by the start part
    assert session.off_board_at is None, "a part left the board"
    return analyze(rec, CFG.simcar)


def test_calibration_finds_delay_and_lag(result):
    total = TRUE.command_delay_s + TRUE.video_delay_s
    assert result.delay_s == pytest.approx(total, abs=0.04)        # one frame
    assert result.tau_s == pytest.approx(TRUE.speed_tau_s, abs=0.04)


def test_calibration_finds_stiction(result):
    assert result.breakaway_pct == TRUE.breakaway_pct
    # the roll test tries base-3, base-6, base-10: the lowest that kept rolling
    assert TRUE.keep_rolling_pct <= result.keep_rolling_pct <= TRUE.keep_rolling_pct + 4


def test_calibration_finds_speed_and_coasting(result):
    from rc_autodrive.sim.car import SimCar
    from rc_autodrive.world.pose import Pose
    model = SimCar(TRUE, Pose(0, 0, 0))
    for pct, v in result.speed_curve:
        assert v == pytest.approx(model.target_speed(pct), rel=0.1), pct
    assert result.coast_decel_mps2 == pytest.approx(TRUE.coast_decel_mps2, rel=0.25)


def test_calibration_finds_steering(result):
    assert result.right_lock_radius_m == pytest.approx(TRUE.right_lock_radius_m, rel=0.08)
    assert result.pull_dps(TRUE.pull_ref_mps) == pytest.approx(TRUE.pull_dps, abs=1.5)
    for measured, true in ((result.steer_right, TRUE.steer_right),
                           (result.steer_left, TRUE.steer_left)):
        xs, ys = [p[0] for p in true], [p[1] for p in true]
        for pct, share in measured:
            # short moves (0.42 s, to stay on the board) leave little steady turning to measure
            assert share == pytest.approx(float(np.interp(pct, xs, ys)), abs=0.13), pct
    left30 = float(np.interp(30, [p[0] for p in result.steer_left], [p[1] for p in result.steer_left]))
    right30 = float(np.interp(30, [p[0] for p in result.steer_right], [p[1] for p in result.steer_right]))
    assert left30 < right30                                        # left is the weak side


def test_calibration_writes_a_simcar_block_that_loads(result, tmp_path):
    import yaml
    from rc_autodrive.config import _section, _validate_simcar, SimCarConfig
    block = yaml.safe_load(result.simcar_yaml(CFG.simcar))["simcar"]
    sc = _section(SimCarConfig, block, "simcar")
    _validate_simcar(sc)
    assert sc.breakaway_pct == 40.0 and math.isclose(sc.right_lock_radius_m, 0.1, rel_tol=0.08)


def test_moves_repeated_after_a_stop_are_matched_by_their_commands():
    from rc_autodrive.calib.analyze import _match, _segments
    moves = default_plan(("roll",), 24.0)            # 29->21, 29->18, 29->14
    cmds, t = [], 0.0
    for m, cut in [(moves[0], False), (moves[1], True), (moves[0], False),
                   (moves[1], False), (moves[2], False)]:
        cmds.append((t, m.steering, m.throttle))
        cmds.append((t + m.hold_s, m.steering, m.then_throttle))
        cmds.append((t + (0.3 if cut else m.hold_s + m.then_s), 50.0, 0.0))
        t += 3.0
    pairs, dropped = _match(moves, _segments(cmds))
    assert dropped == 1
    assert [m.name for m, _ in pairs] == [moves[0].name, moves[0].name, moves[1].name,
                                         moves[2].name]
