"""Run timer and lap counter (telemetry/laps.py): laps from the view at the start."""

from __future__ import annotations

import cv2
import numpy as np

from rc_autodrive.telemetry.laps import LapCounter, clock_text


def _room(seed: int = 0) -> np.ndarray:
    """A room seen all round: 360 degrees of blobs, 1920 px wide."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 255, (12, 48), np.uint8)
    a = np.hstack([a, a[:, :1]])
    return cv2.cvtColor(cv2.resize(a, (1960, 360), interpolation=cv2.INTER_CUBIC)[:, :1920], cv2.COLOR_GRAY2BGR)


def _view(room: np.ndarray, deg: float) -> np.ndarray:
    return np.roll(room, int(round(deg / 360 * 1920)), axis=1)[:, :640]


def _drive(counter: LapCounter, room: np.ndarray, laps: float, lap_s: float = 40.0, odo_per_lap: float = 2.6) -> None:
    n = int(laps * lap_s * 25)
    for i in range(n):
        turned = 360.0 * i / (lap_s * 25)
        counter.update(_view(room, turned), 100.0 + i * 0.04, odo_per_lap * turned / 360.0, -turned)


def test_counts_laps_and_times_them() -> None:
    c = LapCounter()
    _drive(c, _room(), 2.5)
    assert c.laps == 2
    assert abs(c.lap_times[0] - 40.0) < 2.0 and abs(c.lap_times[1] - 40.0) < 0.3
    assert abs(c.run_s - 100.0) < 0.1
    assert abs(c.lap_s - (c.run_s - sum(c.lap_times))) < 1e-6


def test_no_lap_before_the_view_comes_back_or_without_driving_round() -> None:
    c = LapCounter()
    _drive(c, _room(), 0.9)
    assert c.laps == 0
    c = LapCounter()                                    # looks away and back without going round
    room = _room()
    for i in range(600):
        c.update(_view(room, 90.0 * np.sin(i / 60.0)), i * 0.04, i * 0.004, 90.0 * np.sin(i / 60.0))
    assert c.laps == 0


def test_a_plain_view_is_not_counted() -> None:
    c = LapCounter()
    grey = np.full((360, 640, 3), 120, np.uint8)
    for i in range(50):
        assert not c.update(grey, i * 0.04, i * 0.1, i * 20.0)
    assert not c.can_count and c.laps == 0 and c.run_s > 1.9     # the timer still runs


def test_clock_text() -> None:
    assert clock_text(75.32) == "1:15.3" and clock_text(59.97) == "1:00.0" and clock_text(0.0) == "0:00.0"
