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
    rtsp_low_delay: bool = True    # FFmpeg nobuffer/low_delay; set false if the stream breaks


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
    still_stall_timeout_s: float = 2.5   # the loop may take this long once the car stands still
    still_after_s: float = 0.6           # zero throttle this long = standing still (coast + margin)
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
    record_camera: bool = False    # udp backend: raw video to runs/<time>/camera.mp4 for replay
    record_stop_views: bool = True  # stop-and-go: the driver view at each stop, runs/<time>/stops/


@dataclass(frozen=True)
class CameraConfig:
    """The real car's camera. The sim renders with it; the pilot uses it to
    turn a look-ahead distance into a frame row (SRS FR-48). ASSUMED values
    until measured from the course FPV video (SOW WP-1.2)."""

    height_m: float = 0.09
    pitch_deg: float = 18.0
    hfov_deg: float = 100.0
    # Used by the center-line pipeline (camera/model.py). Defaults = a plain pinhole.
    model: str = "pinhole"          # pinhole | fisheye (equidistant, OpenCV's k1..k4)
    width_px: int = 1280            # the stream's own size: perception works at full size
    height_px: int = 720
    fps: float = 25.0               # stream clock (Frame.stream_time_s)
    forward_m: float = 0.0          # lens ahead of the car's reference point
    distortion: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # fisheye k1..k4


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


@dataclass(frozen=True)
class LaneConfig:
    """The painted lane (center-line redesign). w = half the road width."""

    half_width_m: float = 0.054       # middle line to each side line (12-17 board: 10.8 cm apart)
    half_width_min_m: float = 0.045   # sanity range for a measured w
    half_width_max_m: float = 0.065
    line_width_m: float = 0.004       # marker line width
    dash_m: float = 0.017             # middle-line dash length
    gap_m: float = 0.021              # gap between dashes
    edge_margin_m: float = 0.03       # side line to the board edge


@dataclass(frozen=True)
class SimConfig:
    """3D simulator (SRS section 8)."""

    track: str = "default"
    board: str = ""     # center-line redesign: tracks/<board>/board.yaml + the sim car; "" = old sim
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


@dataclass(frozen=True)
class SimCarConfig:
    """How the simulated car moves (center-line redesign, milestone 3).

    Built from the real car's measurements (Dec 2026). Values marked ASSUMED
    are replaced by the calibration run (milestone 4).

    Steering tables: (command % away from center, fraction of full-lock
    curvature). Right is from the 18:55 calibration drive (net turn rates at
    38 %), left the same drive scaled to the right lock.
    """

    command_delay_s: float = 0.27     # command -> wheels and throttle (ASSUMED split)
    video_delay_s: float = 0.45       # camera -> PC; with command_delay = 0.72 s measured
    # steady speed on the board (m/s) per throttle %; nothing below breakaway_pct from a stop
    speed_curve: tuple[tuple[float, float], ...] = (
        (37.0, 0.07), (39.0, 0.10), (45.0, 0.17), (60.0, 0.46), (100.0, 0.76))
    breakaway_pct: float = 38.0       # needed to start rolling (stiction)
    keep_rolling_pct: float = 30.0    # once rolling it keeps going down to here
    speed_tau_s: float = 0.15         # speed follows the throttle with this lag (ASSUMED)
    coast_decel_mps2: float = 1.2     # throttle 0: rolling stops at this rate (ASSUMED)
    right_lock_radius_m: float = 0.12  # tightest right circle (ASSUMED; ~0.10-0.14)
    steer_right: tuple[tuple[float, float], ...] = (
        (0.0, 0.0), (10.0, 0.21), (14.0, 0.29), (20.0, 0.39), (28.0, 0.55),
        (40.0, 0.68), (65.0, 0.95), (100.0, 1.0))
    steer_left: tuple[tuple[float, float], ...] = (
        (0.0, 0.0), (5.0, 0.04), (10.0, 0.08), (14.0, 0.10), (20.0, 0.20),
        (28.0, 0.38), (40.0, 0.65), (65.0, 0.81), (100.0, 0.80))
    pull_dps: float = -9.0            # turn rate with the wheel centered, at pull_ref_mps
    pull_ref_mps: float = 0.10
    steer_full_s: float = 0.15        # servo: center to full lock (ASSUMED)
    speed_noise: float = 0.08         # per-move random speed factor (std of a gain near 1)
    steer_noise: float = 0.08         # per-move random steering factor
    battery: float = 1.0              # scales every speed (a weak battery < 1)
    seed: int = 0


@dataclass(frozen=True)
class LiveConfig:
    """The live fast run: non-stop, steering from the camera only (no recorded map).

    Every frame: find the lane (middle line and both side lines) in a top-down view,
    predict where the car will be when the next command takes effect (the whole
    command + video delay, from the commands already sent), and steer along a line
    that keeps the car's body inside the side lines.
    """

    latency_s: float = 0.72           # MEASURED 0.62-0.80 s: command sent -> motion seen in the video
    video_delay_s: float = 0.45       # the part of it from the lens to the PC (the rest is the command)
    car_half_width_m: float = 0.022   # ASSUMED: half the car's body width (the body must stay inside)
    line_margin_m: float = 0.008      # and keep this much paper between body and side line
    speed_max_mps: float = 0.22       # top speed on a long clear straight
    speed_min_mps: float = 0.07       # never slower while driving (the car stalls below ~0.06)
    lat_accel_mps2: float = 0.35      # corner speed: v^2 * curvature <= this
    corner_turn_m: float = 0.215      # board edge this far ahead when the wheels react: full lock (0 = off)
    corner_slow_m: float = 0.06       # drop to speed_min this much before that
    corner_side: str = "both"         # way the corners at the board's edge turn: right, left or both
    lookahead_m: float = 0.07         # pure pursuit: aim this far past the predicted pose ...
    lookahead_s: float = 0.15         # ... plus this many seconds of driving
    reach_margin_m: float = 0.03      # keep this much seen lane beyond the aim point
    lost_slow_s: float = 0.25         # lane not seen this long: drive at speed_min
    lost_stop_s: float = 0.8          # ... this long: stop and wait until the lane is seen again
    restart_frames: int = 3           # frames in a row with a good lane before driving off again
    max_turn_rate_dps: float = 400.0  # sanity limit on the steering prediction
    line_contrast: float = 0.22       # a line is this much darker than the board around it
    middle_gap_max_m: float = 0.026   # longest gap between middle-line dashes (+5 mm); 12-17 board: 0.065
    min_reach_m: float = 0.10         # less lane than this ahead counts as not seen
    birdseye_res_m: float = 0.004     # top-down grid cell
    view_far_m: float = 0.45          # top-down grid: how far ahead
    view_half_m: float = 0.30         # ... and how far to each side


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
    lane: LaneConfig = field(default_factory=LaneConfig)
    simcar: SimCarConfig = field(default_factory=SimCarConfig)
    live: LiveConfig = field(default_factory=LiveConfig)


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
    for key in ("speed_curve", "steer_right", "steer_left"):
        if key in values:
            values[key] = tuple(tuple(float(v) for v in pair) for pair in values[key])
    for key in ("checksum_inputs", "processing_size", "near_roi", "floor_bgr",
                "line_bgr", "boundary_bgr", "wall_bgr", "distortion"):
        if key in values:
            values[key] = tuple(values[key])
    return cls(**values)


def _validate_camera(c: CameraConfig) -> None:
    # The real lens looks straight ahead (horizon at mid-frame), so pitch 0 is legal.
    if not -30.0 < c.pitch_deg < 89.0 or c.height_m <= 0:
        raise ConfigError("camera: need -30 < pitch_deg < 89 and height_m > 0")
    if not 10.0 <= c.hfov_deg <= 200.0:
        raise ConfigError("camera.hfov_deg must be 10..200")
    if c.model not in ("pinhole", "fisheye"):
        raise ConfigError("camera.model must be pinhole or fisheye")
    if c.model == "pinhole" and c.hfov_deg >= 170.0:
        raise ConfigError("camera: a pinhole lens cannot see 170 deg or more; use model fisheye")
    if c.width_px < 16 or c.height_px < 16 or c.fps <= 0:
        raise ConfigError("camera: width_px/height_px >= 16 and fps > 0")
    if len(c.distortion) != 4:
        raise ConfigError("camera.distortion must be 4 numbers (k1..k4)")


def _validate_lane(lane: LaneConfig) -> None:
    if not 0 < lane.half_width_min_m <= lane.half_width_m <= lane.half_width_max_m:
        raise ConfigError("lane: need 0 < half_width_min_m <= half_width_m <= half_width_max_m")
    if not 0 < lane.line_width_m < lane.half_width_m:
        raise ConfigError("lane.line_width_m must be positive and below half_width_m")
    if lane.dash_m <= 0 or lane.gap_m < 0 or lane.edge_margin_m < 0:
        raise ConfigError("lane: dash_m > 0, gap_m >= 0, edge_margin_m >= 0")


def _validate_live(c: LiveConfig) -> None:
    if not 0 <= c.video_delay_s <= c.latency_s <= 2.0:
        raise ConfigError("live: need 0 <= video_delay_s <= latency_s <= 2 s")
    if not 0 < c.speed_min_mps <= c.speed_max_mps <= 1.0:
        raise ConfigError("live: need 0 < speed_min_mps <= speed_max_mps <= 1 m/s")
    for name in ("car_half_width_m", "lat_accel_mps2", "lookahead_m", "lost_slow_s",
                 "lost_stop_s", "line_contrast", "min_reach_m", "birdseye_res_m",
                 "view_far_m", "view_half_m", "middle_gap_max_m"):
        if getattr(c, name) <= 0:
            raise ConfigError(f"live.{name} must be positive")
    if c.line_margin_m < 0 or c.lookahead_s < 0 or c.reach_margin_m < 0:
        raise ConfigError("live: line_margin_m, lookahead_s and reach_margin_m must not be negative")
    if not 0 <= c.corner_turn_m <= 0.4 or not 0 <= c.corner_slow_m <= 0.4:
        raise ConfigError("live: corner_turn_m and corner_slow_m must be 0 to 0.4 m")
    if c.corner_side not in ("right", "left", "both"):
        raise ConfigError("live.corner_side must be right, left or both")
    if c.lost_stop_s < c.lost_slow_s or c.restart_frames < 1:
        raise ConfigError("live: need lost_stop_s >= lost_slow_s and restart_frames >= 1")


def _validate_simcar(c: SimCarConfig) -> None:
    if c.command_delay_s < 0 or c.video_delay_s < 0:
        raise ConfigError("simcar: delays must not be negative")
    for name in ("speed_curve", "steer_right", "steer_left"):
        table = getattr(c, name)
        xs = [p[0] for p in table]
        if len(table) < 2 or any(len(p) != 2 for p in table) or xs != sorted(set(xs)):
            raise ConfigError(f"simcar.{name}: need 2+ [x, y] pairs with rising x")
        if any(p[1] < 0 for p in table):
            raise ConfigError(f"simcar.{name}: values must not be negative")
    if not 0 <= c.keep_rolling_pct <= c.breakaway_pct <= 100:
        raise ConfigError("simcar: need 0 <= keep_rolling_pct <= breakaway_pct <= 100")
    for name in ("speed_tau_s", "coast_decel_mps2", "right_lock_radius_m", "steer_full_s",
                 "pull_ref_mps", "battery"):
        if getattr(c, name) <= 0:
            raise ConfigError(f"simcar.{name} must be positive")
    if not 0 <= c.speed_noise < 0.5 or not 0 <= c.steer_noise < 0.5:
        raise ConfigError("simcar: speed_noise and steer_noise must be 0..0.5")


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
    if not 0 < s.still_stall_timeout_s <= 3.0 or s.still_after_s < 0.3:
        raise ConfigError("safety: still_stall_timeout_s must be 0..3 s and still_after_s >= 0.3 s")
    for name in ("straight_speed", "turn_speed"):
        if not 0 <= getattr(r, name) <= 100:
            raise ConfigError(f"race.{name} must be 0..100 %")
    _validate_camera(cfg.camera)
    _validate_lane(cfg.lane)
    _validate_live(cfg.live)
    _validate_simcar(cfg.simcar)
    if not 0.0 <= cfg.pilot.near_roi[0] < cfg.pilot.near_roi[1] <= 1.0:
        raise ConfigError("pilot.near_roi must be (top, bottom) fractions, top < bottom")
    if cfg.sim.supersample < 1:
        raise ConfigError("sim.supersample must be >= 1")
    if r.turn_speed > r.straight_speed:
        raise ConfigError("race.turn_speed must not exceed straight_speed (SRS FR-23)")


def config_fingerprint(cfg: AppConfig) -> str:
    """Short hash of every setting, saved with each run so runs can be compared."""
    import hashlib
    return hashlib.sha256(repr(cfg).encode("utf-8")).hexdigest()[:12]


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
        "lane": LaneConfig, "simcar": SimCarConfig, "live": LiveConfig,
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
