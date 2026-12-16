"""Battery governor: the pilot measures how hard the car really turns (camera)
and slows down when it turns much harder than the car model says."""

import math
from dataclasses import replace
from pathlib import Path

from rc_autodrive.config import load_config
from rc_autodrive.control.turn_gain import TurnGain
from rc_autodrive.sim.benchmark import run
from rc_autodrive.sim.world import SimWorld

PAPER = Path(__file__).resolve().parents[1] / "config.paper.yaml"


def test_turn_rate_is_measured_from_the_room() -> None:
    cfg = load_config(str(PAPER))
    world = SimWorld(cfg)
    tg = TurnGain(cfg.camera.hfov_deg)
    world.car.state.yaw = 0.0
    tg.update(world.render(), 1.0, 0.0)
    world.car.state.yaw = 0.05                          # turned 2.9 deg left in 40 ms
    tg.update(world.render(), 1.04, 1.0)
    assert abs(tg.rate - 0.05 / 0.04) < 0.25 * (0.05 / 0.04)


def test_gain_is_the_ratio_of_real_to_model_turning() -> None:
    cfg = load_config(str(PAPER))
    world = SimWorld(cfg)
    tg = TurnGain(cfg.camera.hfov_deg)
    model, real = 0.4, 1.6                              # rad/s: the car turns 4x the model
    for i in range(30):
        world.car.state.yaw = real * i * 0.04
        tg.update(world.render(), i * 0.04, model)
    assert 3.0 < tg.gain < 5.5
    tg2 = TurnGain(cfg.camera.hfov_deg)                 # a car like the model: gain ~1
    for i in range(30):
        world.car.state.yaw = model * i * 0.04
        tg2.update(world.render(), i * 0.04, model)
    assert 0.7 < tg2.gain < 1.4


def test_charged_battery_car_stays_in_the_lane() -> None:
    """2026-12-12: after a charge the same throttle drove ~4x faster; the pilot swung
    lock to lock and left the mat in 2 s. With the governor it slows itself down."""
    cfg = load_config(str(PAPER))
    # As then: the pilot's model 4x too slow (now: calibrated on a tired battery at a
    # quarter of the measured top speed); the sim car drives at the real top speed.
    cfg = replace(cfg, car=replace(cfg.car, max_speed_mps=0.15, speed_curve=()),     # the model of then
                  pilot=replace(cfg.pilot, latency_s=0.33, pursuit_seen_extra_m=0.0),
                  race=replace(cfg.race, straight_speed=35, turn_speed=30),
                  sim=replace(cfg.sim, track="paper_s", real_speed_factor=4.0,
                              video_delay_s=0.25, command_delay_s=0.08))
    result = run(cfg, duration_s=30.0, stop_on_exit=True)
    assert result.score.time_s >= 29.9
    off = replace(cfg, pilot=replace(cfg.pilot, turn_gain_ok=0.0, live_model=False),  # as then: no governor
                  race=replace(cfg.race, turn_speed=cfg.race.straight_speed))  # and no slowing in bends
    assert run(off, duration_s=30.0, stop_on_exit=True).score.time_s < 29.0


def test_governor_leaves_the_tuned_car_alone() -> None:
    cfg = load_config(str(PAPER))
    cfg = replace(cfg, sim=replace(cfg.sim, track="paper_loop"))
    on = run(cfg, duration_s=20.0, stop_on_exit=True).score
    off = run(replace(cfg, pilot=replace(cfg.pilot, turn_gain_ok=0.0)), duration_s=20.0,
              stop_on_exit=True).score
    assert math.isclose(on.sum_speed, off.sum_speed, rel_tol=0.02)
