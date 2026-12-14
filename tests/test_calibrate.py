"""Calibration tool: packets with exact bytes and the delay finder."""

import numpy as np

from rc_autodrive.calibrate import best_lag, raw_packet
from rc_autodrive.config import AppConfig


def test_raw_packet_sets_bytes_and_checksum() -> None:
    cfg = AppConfig()
    p = cfg.protocol
    pkt = raw_packet(cfg, 0x00, 0x96)
    assert len(pkt) == 16 and pkt[p.steering_offset] == 0x00 and pkt[p.throttle_offset] == 0x96
    check = 0
    for off in p.checksum_inputs:
        check ^= pkt[off]
    assert pkt[p.checksum_offset] == check


def test_best_lag_finds_the_delay() -> None:
    rng = np.random.default_rng(0)
    u = np.repeat(rng.choice([-1.0, 0.0, 1.0], 40), 6)     # steering held for 6 frames at a time
    yaw = np.r_[np.zeros(10), 0.5 * u[:-10]] + rng.normal(0, 0.05, len(u))
    lag, r = best_lag(u, yaw, 20)
    assert abs(lag - 10) <= 1 and r > 0.8
