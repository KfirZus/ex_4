"""Stop-and-go pilot (control/step_pilot.py): plan on a standing frame, drive a stretch blind."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from rc_autodrive.config import StepConfig, load_config
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.control.step_pilot import DRIVE, SETTLE, STEER, StepPilot, order_path, plan_step
from rc_autodrive.models import STEERING_STRAIGHT, Frame, Mode
from rc_autodrive.sim.benchmark import run

PAPER = Path(__file__).resolve().parents[1] / "config.paper.yaml"
VIEW = (0.03, 0.35, math.radians(40))


def _arc(radius: float, length: float, right: bool) -> np.ndarray:
    """Floor points (forward, left) of a line starting 2 cm ahead, bending with this radius."""
    s = np.linspace(0.0, length, 60)
    a = s / radius
    sign = -1.0 if right else 1.0
    return np.stack([0.02 + radius * np.sin(a), sign * radius * (1 - np.cos(a))], axis=1)


def test_straight_line_gives_a_long_straight_step() -> None:
    car = load_config(str(PAPER)).car
    line = np.stack([np.linspace(0.04, 0.40, 40), np.zeros(40)], axis=1)
    plan = plan_step(line, StepConfig(), car, VIEW)
    assert plan is not None
    assert abs(plan.length_m - StepConfig().max_step_m) < 0.006
    assert all(abs(s - STEERING_STRAIGHT) < 3 for s in plan.steering)


def test_bend_turns_its_way_and_stops_while_the_line_is_in_view() -> None:
    car = load_config(str(PAPER)).car
    step = StepConfig(max_step_m=0.3)
    for right in (True, False):
        plan = plan_step(_arc(0.12, 0.30, right), step, car, VIEW)
        assert plan is not None
        turn = np.mean(plan.steering) - STEERING_STRAIGHT
        assert (turn > 5) if right else (turn < -5)
        # a tight bend: not the whole 30 cm in one go, the next stop must still see the line
        assert step.min_step_m <= plan.length_m < 0.25


def test_far_jump_to_another_part_of_the_track_is_cut() -> None:
    line = np.stack([np.linspace(0.04, 0.20, 17), np.zeros(17)], axis=1)
    jump = np.array([[0.21, 0.05], [0.21, 0.09]])        # sideways, at a right angle: not this line
    assert len(order_path(np.vstack([line, jump]))) == len(line)


def test_cycle_stops_waits_for_a_standing_frame_then_drives() -> None:
    cfg = load_config(str(PAPER))
    cfg = replace(cfg, sim=replace(cfg.sim, track="white_1"))
    from rc_autodrive.sim.world import SimWorld
    world = SimWorld(cfg)
    pilot = StepPilot(cfg.pilot, cfg.step, cfg.camera, cfg.car, timed_settle=True)
    race = RaceSnapshot(Mode.AUTO, 60.0, cfg.race.straight_speed, cfg.race.turn_speed)
    img, far = world.render(), world.render_far()
    phases = []
    t = 0.0
    for i in range(200):                       # the same standing frame; time runs on
        out = pilot.decide(Frame(img, i, t, far=far), race, now=t)
        phases.append((t, pilot._phase, out.command.speed))
        t += 0.04
    # first a plan right away (the car stands at the start), the wheel set before any throttle
    first_drive = next(tt for tt, ph, _ in phases if ph == DRIVE)
    first_steer = next(tt for tt, ph, _ in phases if ph == STEER)
    assert first_drive >= first_steer
    assert all(sp == 0 for _, ph, sp in phases if ph != DRIVE)
    # after the stretch: no new plan until the delay has passed (the simulator: the delay alone)
    stop = next(tt for tt, ph, _ in phases if tt > first_drive and ph == SETTLE)
    second = next(tt for tt, ph, _ in phases if tt > stop and ph == STEER)
    assert second - stop >= cfg.pilot.latency_s - 0.05


def test_manual_mode_never_moves() -> None:
    cfg = load_config(str(PAPER))
    from rc_autodrive.sim.world import SimWorld
    world = SimWorld(cfg)
    pilot = StepPilot(cfg.pilot, cfg.step, cfg.camera, cfg.car, timed_settle=True)
    race = RaceSnapshot(Mode.WAITING, 60.0, 40, 40)
    for i in range(30):
        out = pilot.decide(Frame(world.render(), i, i * 0.04, far=world.render_far()), race, now=i * 0.04)
        assert out.command.speed == 0


def test_step_pilot_follows_white_1_in_the_sim() -> None:
    cfg = load_config(str(PAPER))
    cfg = replace(cfg, step=replace(cfg.step, enabled=True), sim=replace(cfg.sim, track="white_1"))
    result = run(cfg, duration_s=20.0, stop_on_exit=True)
    assert result.score.time_s >= 19.9                     # never left the lane
    assert result.score.max_offset_m < 0.03


def test_odometry_measures_how_far_the_car_really_went_in_a_bend() -> None:
    from rc_autodrive.control.step_pilot import _poses, odometry
    car = load_config(str(PAPER)).car
    line = _arc(0.15, 0.35, right=True)
    plan = plan_step(line, StepConfig(max_step_m=0.15), car, VIEW)
    assert plan is not None and plan.line is not None
    for really in (0.8, 1.3):
        x, y, yaw = _poses(np.asarray(plan.kappa), 0.005 * really)   # the car went this much farther
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = plan.line[:, 0] - x, plan.line[:, 1] - y
        seen = np.stack([dx * c + dy * s, -dx * s + dy * c], axis=1)  # the line from where it stands now
        seen = seen[seen[:, 0] > 0.03]
        dist, _ = odometry(plan, seen)
        assert dist is not None and abs(dist - really) < 0.08


def test_throttle_ramp_makes_the_stretch_take_longer() -> None:
    cfg = load_config(str(PAPER))
    plain = StepPilot(cfg.pilot, cfg.step, cfg.camera, cfg.car)
    ramped = StepPilot(cfg.pilot, cfg.step, cfg.camera, cfg.car, ramp_pct_per_s=200.0)
    for p in (plain, ramped):
        p._speed, p._t_phase = 45.0, 0.0
    assert ramped._driven(0.1) < 0.5 * plain._driven(0.1)          # still speeding up
    late = plain._driven(1.0) - ramped._driven(1.0)                  # after the ramp: a fixed shortfall
    assert 0 < late < plain._driven(0.25) and abs(late - (plain._driven(2.0) - ramped._driven(2.0))) < 1e-6
