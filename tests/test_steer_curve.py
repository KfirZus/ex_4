"""car.steer_curve_*: the measured, non-linear steering (2026-12-16)."""

import math
from dataclasses import replace

import pytest

from rc_autodrive.config import AppConfig, CarConfig, ConfigError, load_config, validate


def test_no_curve_is_linear():
    car = CarConfig(max_steer_deg=30.0)
    assert math.degrees(car.wheel_rad(0.0)) == pytest.approx(30.0)
    assert math.degrees(car.wheel_rad(75.0)) == pytest.approx(-15.0)
    assert car.steering_for(math.radians(15.0)) == pytest.approx(25.0)


def test_curve_and_its_inverse_agree_on_both_sides():
    car = load_config("config.paper.yaml").car
    assert car.steer_curve_left and car.steer_curve_right
    for steering in (0.0, 10.0, 33.0, 45.0, 50.0, 55.0, 67.0, 90.0, 100.0):
        assert car.steering_for(car.wheel_rad(steering)) == pytest.approx(steering, abs=1e-6)
    # the real car (calibration drive 2026-12-16): a third of the right lock gives about 2/3 of it
    assert 0.5 * math.radians(car.max_steer_deg) < abs(car.wheel_rad(67.0)) < 0.8 * math.radians(car.max_steer_deg)
    # more than the weaker left lock can give -> full left, not past it
    assert car.steering_for(math.radians(40.0)) == pytest.approx(0.0)
    assert car.lock_rad() == pytest.approx(abs(car.wheel_rad(0.0)))


def test_a_curve_that_falls_is_refused():
    cfg = AppConfig()
    bad = replace(cfg, car=replace(cfg.car, steer_curve_left=((20.0, 0.5), (40.0, 0.4))))
    with pytest.raises(ConfigError):
        validate(bad)
