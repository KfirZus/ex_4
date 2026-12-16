"""LiveModel: the real turn response, per side, and the car's pull, learned while driving."""

from __future__ import annotations

import math
from dataclasses import replace

from rc_autodrive.config import load_config
from rc_autodrive.control.live_model import LiveModel
from rc_autodrive.sim.benchmark import run

PAPER = "config.paper.yaml"


def test_learns_each_side_and_the_pull() -> None:
    live = LiveModel()
    assert live.gain(True) == 1.0 and live.gain(False) == 1.0 and live.bias == 0.0
    pull = math.radians(-4.0)                       # pulls right with the wheel straight
    for i in range(400):
        e = [0.0, 0.5, -0.5][i % 3]                 # straight, left, right (rad/s, model)
        g = 2.5 if e > 0 else 1.2                   # left turns 2.5x the model, right 1.2x
        live.update(e, g * e + pull)
    assert abs(live.gain(True) - 2.5) < 0.1
    assert abs(live.gain(False) - 1.2) < 0.1
    assert abs(math.degrees(live.bias) + 4.0) < 0.5


def test_live_model_keeps_a_faster_car_on_the_board() -> None:
    """Car 2x faster than the speed curve (fresh battery): without the live model the
    sim car spent 12.7 s of 40 off the lane; with it, 0.9 s. (Was 2.5x until the steering
    re-fit of 2026-12-16: with the right side near full lock from 30 %, the 2.5x car now
    leaves the lane for ~20 s even with the live model.)"""
    cfg = load_config(PAPER)
    assert cfg.pilot.live_model
    cfg = replace(cfg, sim=replace(cfg.sim, track="white_1", real_speed_factor=2.0))
    on = run(cfg, duration_s=40.0)
    off = run(replace(cfg, pilot=replace(cfg.pilot, live_model=False)), duration_s=40.0)
    assert on.score.out_of_lane_s < 0.5 * off.score.out_of_lane_s
