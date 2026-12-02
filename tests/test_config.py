from pathlib import Path

import pytest

from rc_autodrive.config import Backend, ConfigError, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_repo_config_loads() -> None:
    cfg = load_config(ROOT / "config.yaml")
    assert cfg.backend is Backend.MOCK
    assert cfg.timing.heartbeat_hz >= 20
    assert cfg.protocol.checksum_inputs == (9, 10, 11)


def test_typo_is_rejected(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("race:\n  straigth_speed: 50\n")
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(p)


def test_turn_speed_above_straight_rejected(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("race:\n  straight_speed: 40\n  turn_speed: 60\n")
    with pytest.raises(ConfigError, match="FR-23"):
        load_config(p)


def test_slow_heartbeat_rejected(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("timing:\n  heartbeat_hz: 5\n")
    with pytest.raises(ConfigError, match="NFR-3"):
        load_config(p)
