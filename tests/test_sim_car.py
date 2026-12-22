"""Milestone 3: the simulated car answers commands like the real one."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from rc_autodrive.config import AppConfig, Backend, ConfigError, SimCarConfig, load_config, validate
from rc_autodrive.models import DriveCommand
from rc_autodrive.sim.car import SimCar
from rc_autodrive.sim.session import SimSession
from rc_autodrive.world.board import Board
from rc_autodrive.world.pose import Pose

CFG = load_config("config.live.yaml")
# a fixed test car (the code defaults), so tuning config.live.yaml to the real car
# does not change what these tests check
EXACT = replace(SimCarConfig(), speed_noise=0.0, steer_noise=0.0)


def car(**kw) -> SimCar:
    return SimCar(replace(EXACT, **kw), Pose(0.0, 0.0, 0.0))


def run(c: SimCar, cmd: DriveCommand, seconds: float, dt: float = 0.005) -> None:
    c.send(cmd)
    for _ in range(round(seconds / dt)):
        c.step(dt)


def steer_for(pct_right: float) -> float:
    """Steering command for a share of full lock (+ = right)."""
    return 50.0 + pct_right / 2.0


@pytest.fixture(scope="module")
def board() -> Board:
    return Board.load("board_1217", CFG.lane)


def test_command_reaches_the_wheels_after_the_delay():
    c = car()
    c.send(DriveCommand(50, 45))
    for _ in range(round((EXACT.command_delay_s - 0.01) / 0.005)):
        c.step(0.005)
    assert c.state.pose.x == 0.0
    run(c, DriveCommand(50, 45), 0.0)
    for _ in range(40):
        c.step(0.005)
    assert c.state.pose.x > 0.0


def test_motion_shows_on_camera_after_the_measured_delay(board):
    s = SimSession(board, EXACT, None, board.pose_at(0.1), 25.0)
    s.send(DriveCommand(50, 45))
    while True:
        f = s.next_frame()
        if f.truth.speed_mps > 0.005:
            break
    # measured on the real car: 0.65-0.80 s from command to visible motion
    assert 0.65 <= f.frame.arrived_at <= 0.82


@pytest.mark.parametrize("pct", [0.0, 20.0, 35.0, 37.0])
def test_stiction_low_throttle_never_starts(pct):
    c = car()
    run(c, DriveCommand(50, pct), 3.0)
    assert c.state.odometer_m == 0.0 and not c.state.rolling


def test_once_rolling_it_keeps_going_down_to_keep_rolling():
    c = car()
    run(c, DriveCommand(50, 45), 1.0)
    run(c, DriveCommand(50, 33), 1.0)
    assert c.state.rolling and c.state.speed_mps > 0.0
    run(c, DriveCommand(50, 25), 1.0)
    assert not c.state.rolling and c.state.speed_mps == 0.0


@pytest.mark.parametrize("pct,mps", [(39, 0.10), (45, 0.17), (60, 0.46), (100, 0.76)])
def test_steady_speed_follows_the_measured_curve(pct, mps):
    c = car()
    run(c, DriveCommand(50, pct), 2.0)
    assert c.state.speed_mps == pytest.approx(mps, rel=0.02)


def test_battery_scales_speed():
    c = car(battery=0.8)
    run(c, DriveCommand(50, 60), 2.0)
    assert c.state.speed_mps == pytest.approx(0.8 * 0.46, rel=0.02)


def test_throttle_zero_coasts_to_a_stop():
    c = car()
    run(c, DriveCommand(50, 45), 2.0)
    v, odo = c.state.speed_mps, c.state.odometer_m
    run(c, DriveCommand(50, 0), 2.0)
    coast = c.state.odometer_m - odo
    expect = v * EXACT.command_delay_s + v * v / (2 * EXACT.coast_decel_mps2)
    assert c.state.speed_mps == 0.0
    assert coast == pytest.approx(expect, rel=0.05)


def test_held_right_turn_matches_the_table():
    c = car()
    run(c, DriveCommand(steer_for(40), 45), 2.0)
    v = c.state.speed_mps
    expect = v * (-0.68 / EXACT.right_lock_radius_m + math.radians(EXACT.pull_dps) / EXACT.pull_ref_mps)
    assert c.state.yaw_rate == pytest.approx(expect, rel=0.02)


def test_left_is_weaker_than_right():
    right, left = car(), car()
    run(right, DriveCommand(steer_for(28), 45), 2.0)
    run(left, DriveCommand(steer_for(-28), 45), 2.0)
    assert right.state.yaw_rate < 0 < left.state.yaw_rate
    assert abs(left.state.yaw_rate) < abs(right.state.yaw_rate)


def test_centered_wheel_pulls_right_9_deg_per_s():
    c = car()
    run(c, DriveCommand(50, 39), 2.0)
    assert math.degrees(c.state.yaw_rate) == pytest.approx(-9.0, abs=0.3)


def test_steering_while_stopped_does_not_turn_the_car():
    c = car()
    run(c, DriveCommand(100, 0), 1.0)
    assert c.state.pose.yaw == 0.0 and c.state.wheel == pytest.approx(1.0)


def test_servo_needs_time_to_reach_lock():
    c = car()
    c.send(DriveCommand(100, 0))
    for _ in range(round((EXACT.command_delay_s + EXACT.steer_full_s / 2) / 0.005)):
        c.step(0.005)
    assert 0.3 < c.state.wheel < 0.7


def test_same_seed_repeats_other_seeds_spread():
    def end(seed: int) -> Pose:
        c = SimCar(replace(SimCarConfig(), seed=seed), Pose(0, 0, 0))   # code defaults: YAML lock is unsettled
        for _ in range(5):
            run(c, DriveCommand(steer_for(20), 45), 0.8)
            run(c, DriveCommand(50, 0), 0.8)
        assert c.state.moves == 5
        return c.state.pose
    assert end(1) == end(1)
    ends = [end(k) for k in range(8)]
    xs = sorted(p.x for p in ends)
    assert xs[-1] - xs[0] > 0.01            # the spread is real
    assert xs[-1] - xs[0] < 0.25            # but not wild


def test_driving_straight_off_the_board_is_flagged(board):
    s = SimSession(board, EXACT, None, board.pose_at(0.1, yaw_off_rad=math.radians(-60)), 25.0)
    s.run(DriveCommand(50, 45), 4.0)
    assert not s.car.on_board and s.off_board_at is not None


def test_staying_on_the_start_straight_stays_on_board(board):
    s = SimSession(board, EXACT, None, board.pose_at(0.05), 25.0)
    s.run(DriveCommand(50, 39), 1.5)
    s.run(DriveCommand(50, 0), 1.0)
    assert s.car.on_board and s.off_board_at is None
    s_m, off = s.car.lane_offset()
    assert s_m > 0.1 and abs(off) < board.half_width.min()


def test_frame_clock_and_video_delay(board):
    s = SimSession(board, EXACT, None, board.pose_at(0.0), 25.0)
    frames = [s.next_frame() for _ in range(10)]
    assert [f.frame.index for f in frames] == list(range(10))
    for f in frames:
        assert f.frame.stream_time_s == pytest.approx(f.truth.taken_s, abs=1e-6)
        assert f.frame.arrived_at - f.truth.taken_s == pytest.approx(EXACT.video_delay_s, abs=1e-6)


def test_rendered_frames_show_the_true_pose(board):
    s = SimSession.from_config(CFG, board, size=(320, 180), start=board.pose_at(0.05))
    s.send(DriveCommand(50, 45))
    f = [s.next_frame() for _ in range(25)][-1]
    assert f.rendered is not None and f.rendered.pose == f.truth.pose
    assert f.frame.image.shape == (180, 320, 3)
    assert f.truth.speed_mps > 0.1


@pytest.mark.parametrize("change", [
    {"speed_curve": ((40.0, 0.1),)},
    {"steer_right": ((10.0, 0.2), (5.0, 0.3))},
    {"breakaway_pct": 20.0, "keep_rolling_pct": 30.0},
    {"right_lock_radius_m": 0.0},
    {"command_delay_s": -0.1},
])
def test_bad_simcar_values_are_rejected(change):
    with pytest.raises(ConfigError):
        validate(replace(AppConfig(), simcar=replace(SimCarConfig(), **change)))


def test_app_backend_runs_on_the_board_sim():
    import time
    from rc_autodrive.hal import create_backend
    cfg = replace(CFG, backend=Backend.SIM)
    camera, drive = create_backend(cfg)
    camera.start()
    try:
        drive.send(DriveCommand(50, 45))
        frame = camera.buffer.wait_newer(-1, timeout_s=5.0)
        assert frame is not None and frame.full is not None
        assert frame.image.shape[1::-1] == cfg.timing.processing_size
        time.sleep(0.3)
        assert camera.status_lines()
    finally:
        camera.stop()
