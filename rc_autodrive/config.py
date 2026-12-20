"""Load ``config.yaml`` into typed, validated, read-only settings.

All tuning values live in one YAML file (SRS NFR-10) so students change
numbers, not code. The file is parsed into frozen dataclasses: a typo or an
out-of-range value fails loudly at start-up instead of halfway through a race.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from enum import Enum
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when config.yaml is missing a value or holds an unsafe one."""


class Backend(str, Enum):
    """Which car the program drives. Only the HAL knows the difference."""

    MOCK = "mock"
    UDP = "udp"
    SIM = "sim"


@dataclass(frozen=True)
class NetworkConfig:
    car_ip: str = "172.16.11.1"
    control_port: int = 23458
    rtsp_url: str = "rtsp://172.16.11.1/live/ch00_1"
    connect_timeout_s: float = 5.0


@dataclass(frozen=True)
class ProtocolConfig:
    base_packet_hex: str = "ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99"
    steering_offset: int = 9
    throttle_offset: int = 10
    checksum_offset: int = 14
    checksum_inputs: tuple[int, ...] = (9, 10, 11)
    steering_full_left: int = 0x40
    steering_center: int = 0x80
    steering_full_right: int = 0xC0
    invert_steering: bool = False
    throttle_stop: int = 0x80
    throttle_max: int = 0xC0

    @property
    def base_packet(self) -> bytes:
        return bytes.fromhex(self.base_packet_hex)


@dataclass(frozen=True)
class TimingConfig:
    heartbeat_hz: float = 20.0
    max_frame_age_ms: float = 100.0
    processing_size: tuple[int, int] = (320, 240)


@dataclass(frozen=True)
class SafetyConfig:
    watchdog_hz: float = 50.0
    loop_stall_timeout_s: float = 0.30
    frame_timeout_s: float = 1.0
    stop_burst_count: int = 10
    stop_burst_interval_s: float = 0.02


@dataclass(frozen=True)
class RaceConfig:
    duration_s: float = 60.0
    straight_speed: int = 60
    turn_speed: int = 35
    speed_step: int = 5
    speeds_file: str = "speeds.json"


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"
    json: bool = False
    record_dir: str = "runs"


@dataclass(frozen=True)
class CameraConfig:
    """The real car's camera. The sim renders with it; the pilot uses it to
    turn a look-ahead distance into a frame row (SRS FR-48). ASSUMED values
    until measured from the course FPV video (SOW WP-1.2)."""

    height_m: float = 0.09
    pitch_deg: float = 18.0
    hfov_deg: float = 100.0


@dataclass(frozen=True)
class CarConfig:
    """Car motion limits (SRS SIM-6). ASSUMED until measured on the car."""

    wheelbase_m: float = 0.10
    max_steer_deg: float = 28.0
    max_speed_mps: float = 1.6
    accel_mps2: float = 3.0
    steer_rate_dps: float = 400.0


@dataclass(frozen=True)
class PilotConfig:
    """Lane-following tuning (SRS 4.2 to 4.5, 4.9)."""

    line_threshold: int = 160
    near_roi: tuple[float, float] = (0.62, 1.0)
    lookahead_min_row: float = 0.30
    max_jump_px: int = 18
    min_points: int = 8
    kp: float = 55.0
    kd: float = 8.0
    k_slope: float = 22.0
    slope_straight: float = 0.15
    slope_sharp: float = 0.60
    straight_hold_frames: int = 4
    lost_hold_frames: int = 5
    lost_stop_s: float = 1.0
    latency_s: float = 0.15
    lookahead_margin_m: float = 0.20
    # -- lines (both pilots) --
    line_polarity: str = "bright"        # bright: lines brighter than the floor; dark: black on white
    track_edges: bool = True             # also follow the solid edge lines
    center_needs_gaps: bool = True       # a long line with no gap is an edge, not the center line
    edge_min_sep_px: int = 12            # an edge is at least this far from the center line
    edge_max_gap_rows: int = 4           # an edge is solid: no gap longer than this (x2 rows)
    edge_min_span: float = 0.15          # ...and spans this much of the frame height
    # -- race pilot (control/race_pilot.py) --
    mode: str = "race"                   # race: path + planned speed + steering law; lane: the PD pilot
    steering: str = "mpc"                # pursuit | lqr | mpc
    max_view_m: float = 2.5              # floor points farther than this are not trusted
    edge_fallback: bool = True           # center line lost: steer by an edge line
    edge_max_jump_m: float = 0.08        # ...one whose lane center is within this of where the car was
    lane_half_width_m: float = 0.22      # center line to edge line (learned while driving)
    pp_l0_m: float = 0.25                # pure pursuit look-ahead: l0 + kv * v ...
    pp_kv_s: float = 0.35
    pp_min_m: float = 0.25               # ...within [min, max]
    pp_max_m: float = 0.9
    lqr_q_lat: float = 60.0              # LQR / MPC weights: lateral error (m)...
    lqr_q_head: float = 6.0              # ...heading error (rad)...
    lqr_r: float = 0.02                  # ...and curvature away from the path's (1/m)
    lqr_preview_s: float = 0.10          # feedforward: path curvature this far ahead
    lqr_min_speed_mps: float = 0.10
    mpc_steps: int = 12                  # MPC horizon, control steps (x frame period)
    mpc_r_rate: float = 0.01             # MPC penalty on changing the curvature
    mpc_iters: int = 30
    mpc_horizon_m: float = 0.0           # >0: the MPC looks this far ahead whatever the speed (slow car)
    observer_near_m: float = 0.15        # speed observer: floor patch it registers (forward range,
    observer_far_m: float = 0.6
    observer_half_m: float = 0.2         # ...half width, and resolution)
    observer_m_per_px: float = 0.004
    speed_observer: bool = True          # measure the real speed per throttle % from the camera
    observer_max_kappa: float = 0.6      # ...only while driving straighter than this (1/m)
    a_lat_mps2: float = 2.0              # speed planning: sideways acceleration in bends
    a_acc_mps2: float = 2.0              # how fast the car gains speed
    a_dec_mps2: float = 2.0              # how fast it loses speed with the throttle off
    map_enabled: bool = True             # learn the track on lap 1 (track_map.py)
    map_ds_m: float = 0.02
    map_min_lap_m: float = 3.0           # a lap is at least this long
    map_match_m: float = 1.2             # stretch of curvature matched to close / localize
    map_smooth_m: float = 0.3            # driven curvature averaged over this before matching
    map_close_corr: float = 0.9
    map_turn_tol: float = 0.6            # a closed lap turns 360 deg within this fraction
    map_confirm_frac: float = 0.3        # ...and keeps repeating for this part of a lap
    map_check_m: float = 0.25            # look for the lap's end this often (driving distance)
    map_max_record_m: float = 60.0       # no lap found in this much driving: drop the oldest half
    map_rematch_m: float = 0.25
    map_search_m: float = 0.6            # localization searches this far around the guess
    map_min_match: float = 0.6
    map_horizon_m: float = 2.0           # with a map, plan speed this far past the view
    raceline: bool = False               # drive the minimum-curvature line within the lane (see README)
    raceline_margin_m: float = 0.10      # keep the car's center this far inside the edge...
    raceline_max_m: float = 0.05         # ...and this close to the dashed line, which must stay in view
    raceline_ds_m: float = 0.05


@dataclass(frozen=True)
class SimConfig:
    """3D simulator (SRS section 8)."""

    track: str = "default"
    lane_half_width_m: float = 0.22
    line_width_m: float = 0.018
    boundary_width_m: float = 0.018
    dash_m: float = 0.10
    gap_m: float = 0.08
    floor_bgr: tuple[int, int, int] = (60, 62, 66)
    line_bgr: tuple[int, int, int] = (235, 235, 235)
    boundary_bgr: tuple[int, int, int] = (235, 235, 235)
    wall_bgr: tuple[int, int, int] = (150, 160, 170)
    fps: float = 25.0
    physics_hz: float = 200.0
    supersample: int = 2
    video_delay_s: float = 0.08
    command_delay_s: float = 0.04
    blur_px: float = 0.8
    noise_std: float = 4.0
    jpeg_quality: int = 70
    shake_deg: float = 0.4
    floor_texture_noise: float = 6.0
    # -- the real car is not the model: robustness knobs (DonkeyCar-style sim tests) --
    real_speed_factor: float = 1.0       # sim car speed / the pilot's model (battery: 0.5..4)
    real_steer_left: float = 1.0         # sim steering lock / the model's, per side
    real_steer_right: float = 1.0
    video_jitter_s: float = 0.0          # extra video delay, uniform 0..this, per frame
    frame_drop: float = 0.0              # chance a frame never arrives
    light: float = 1.0                   # brightness of the scene (exposure)
    camera_pitch_offset_deg: float = 0.0  # the real camera is tilted this much more than the model says
    camera_height_scale: float = 1.0
    texture_m_per_px: float = 0.004      # floor texture resolution (1 mm for 5 mm marker lines)
    missing_center: tuple[float, float] = (0.0, 0.0)  # (start m along the lap, length m) of center line rubbed off


@dataclass(frozen=True)
class AppConfig:
    backend: Backend = Backend.MOCK
    network: NetworkConfig = field(default_factory=NetworkConfig)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    race: RaceConfig = field(default_factory=RaceConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    car: CarConfig = field(default_factory=CarConfig)
    pilot: PilotConfig = field(default_factory=PilotConfig)
    sim: SimConfig = field(default_factory=SimConfig)


def _section(cls: type, raw: Any, name: str) -> Any:
    """Build one dataclass section, rejecting unknown keys (catches typos)."""
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ConfigError(f"'{name}' must be a mapping")
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ConfigError(f"unknown key(s) in '{name}': {sorted(unknown)}")
    values = dict(raw)
    for key in ("checksum_inputs", "processing_size", "near_roi", "floor_bgr",
                "line_bgr", "boundary_bgr", "wall_bgr", "missing_center"):
        if key in values:
            values[key] = tuple(values[key])
    return cls(**values)


def validate(cfg: AppConfig) -> None:
    """Check the values that could make the car unsafe or the packet invalid."""
    p, t, s, r = cfg.protocol, cfg.timing, cfg.safety, cfg.race
    if len(p.base_packet) != 16:
        raise ConfigError("protocol.base_packet_hex must be 16 bytes (SRS 2.5)")
    for name in ("steering_offset", "throttle_offset", "checksum_offset"):
        if not 0 <= getattr(p, name) < 16:
            raise ConfigError(f"protocol.{name} must be 0..15")
    for name in ("steering_full_left", "steering_center", "steering_full_right",
                 "throttle_stop", "throttle_max"):
        if not 0 <= getattr(p, name) <= 0xFF:
            raise ConfigError(f"protocol.{name} must be a byte (0..255)")
    if not p.steering_full_left < p.steering_center < p.steering_full_right:
        raise ConfigError("protocol: need full_left < center < full_right")
    if p.throttle_max <= p.throttle_stop:
        raise ConfigError("protocol.throttle_max must be above throttle_stop")
    if t.heartbeat_hz < 20.0:
        raise ConfigError("timing.heartbeat_hz must be >= 20 (SRS NFR-3)")
    if s.stop_burst_count * s.stop_burst_interval_s > 0.5:
        raise ConfigError("stop burst must finish within 0.5 s (SRS NFR-6)")
    if s.loop_stall_timeout_s <= 0 or s.frame_timeout_s <= 0:
        raise ConfigError("safety timeouts must be positive")
    for name in ("straight_speed", "turn_speed"):
        if not 0 <= getattr(r, name) <= 100:
            raise ConfigError(f"race.{name} must be 0..100 %")
    if not 0.0 <= cfg.camera.pitch_deg < 89.0 or cfg.camera.height_m <= 0:
        raise ConfigError("camera: need 0 <= pitch_deg < 89 and height_m > 0")
    pl = cfg.pilot
    if pl.line_polarity not in ("bright", "dark"):
        raise ConfigError("pilot.line_polarity must be bright or dark")
    if pl.mode not in ("race", "lane"):
        raise ConfigError("pilot.mode must be race or lane")
    if pl.steering not in ("pursuit", "lqr", "mpc"):
        raise ConfigError("pilot.steering must be pursuit, lqr or mpc")
    if min(pl.a_lat_mps2, pl.a_acc_mps2, pl.a_dec_mps2) <= 0:
        raise ConfigError("pilot accelerations must be positive")
    if not 0.0 <= cfg.pilot.near_roi[0] < cfg.pilot.near_roi[1] <= 1.0:
        raise ConfigError("pilot.near_roi must be (top, bottom) fractions, top < bottom")
    if cfg.sim.supersample < 1:
        raise ConfigError("sim.supersample must be >= 1")
    if r.turn_speed > r.straight_speed:
        raise ConfigError("race.turn_speed must not exceed straight_speed (SRS FR-23)")


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    """Read, type and validate the YAML config. Missing file -> safe defaults."""
    path = Path(path)
    raw: dict[str, Any] = {}
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if loaded is not None and not isinstance(loaded, dict):
            raise ConfigError(f"{path} must hold a mapping at the top level")
        raw = loaded or {}
    sections = {
        "network": NetworkConfig, "protocol": ProtocolConfig, "timing": TimingConfig,
        "safety": SafetyConfig, "race": RaceConfig, "logging": LoggingConfig,
        "camera": CameraConfig, "car": CarConfig, "pilot": PilotConfig, "sim": SimConfig,
    }
    unknown = set(raw) - set(sections) - {"backend"}
    if unknown:
        raise ConfigError(f"unknown top-level key(s): {sorted(unknown)}")
    try:
        backend = Backend(raw.get("backend", Backend.MOCK.value))
    except ValueError as exc:
        raise ConfigError(f"backend must be one of {[b.value for b in Backend]}") from exc
    cfg = AppConfig(
        backend=backend,
        **{name: _section(cls, raw.get(name), name) for name, cls in sections.items()},
    )
    validate(cfg)
    return cfg
