"""Standing start, learned steering kept between runs, and the steering calibration drive."""

from __future__ import annotations

import math

from rc_autodrive.calibrate import CURVE_SIZES, _suggest_curve, curve_bytes
from rc_autodrive.config import load_config
from rc_autodrive.control.motion import CarMotion
from rc_autodrive.hal.protocol import PacketBuilder


def _motion() -> CarMotion:
    cfg = load_config("config.paper.yaml")
    return CarMotion(cfg.pilot, cfg.car)


def _drive(m: CarMotion, t0: float, t1: float, steering: float, speed: float) -> None:
    t = t0
    while t < t1:
        m.record(t, steering, speed)
        t += 0.033


def test_standing_car_is_not_predicted_to_turn() -> None:
    m = _motion()
    _drive(m, 0.0, 1.0, 50, 0)              # stopped
    _drive(m, 1.0, 1.7, 65, 37)             # set off with the wheel right, not yet seen moving
    fwd, _, yaw = m.predict_pose(1.7)
    assert m.standing and abs(yaw) < 1e-9 and fwd == 0.0


def test_seen_moving_turns_from_when_it_set_off() -> None:
    m = _motion()
    _drive(m, 0.0, 1.0, 50, 0)
    _drive(m, 1.0, 1.8, 65, 37)
    m.saw_motion(1.8, True)                 # frame taken latency_s earlier shows motion
    _, _, yaw = m.predict_pose(1.8)
    assert not m.standing and yaw < -math.radians(1)        # turning right


def test_never_seen_moving_assumes_it_went() -> None:
    m = _motion()
    _drive(m, 0.0, 1.0, 50, 0)
    _drive(m, 1.0, 3.0, 50, 37)
    assert not m.standing


def test_learned_steering_survives_a_restart(tmp_path) -> None:
    m = _motion()
    m.size_gain[1, 2] = 0.42
    path = tmp_path / "learned_steering.json"
    m.save(path)
    m2 = _motion()
    assert m2.load(path) and abs(m2.size_gain[1, 2] - 0.42) < 1e-6
    assert not _motion().load(tmp_path / "missing.json")


def test_curve_drive_suggests_the_measured_table(capsys) -> None:
    cfg = load_config("config.paper.yaml")
    b = PacketBuilder(cfg.protocol)
    bytes_ = curve_bytes(cfg)
    assert len(bytes_) == 1 + 2 * len(CURVE_SIZES)
    # a car that turns right only half as much as the table says for small sizes
    res = {}
    for size in CURVE_SIZES:
        for sign in (-1, 1):
            w = 50 + sign * size / 2
            k = math.tan(cfg.car.wheel_rad(w)) / cfg.car.wheelbase_m
            half = 0.5 if (sign > 0 and size <= 20) else 1.0
            res[(b.steering_byte(w), 100)] = (0.08 * k * half, 0.08)   # wheel_rad: left positive, like the yaw rate
    _suggest_curve(cfg, res)
    out = capsys.readouterr().out
    assert "car.steer_curve_left" in out and "car.steer_curve_right" in out
