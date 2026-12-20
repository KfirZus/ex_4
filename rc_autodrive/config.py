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
class StepperConfig:
    """Stop-and-go cycle (center-line redesign): settle, capture, perceive, decide, pulse."""

    latency_s: float = 0.75           # command to visible motion, measured 0.65-0.80 s
    still_frames: int = 2             # frames in a row that must look still before capture
    still_diff: float = 1.0           # mean gray change (0-255) below which a frame is still
    capture_frames: int = 3           # still frames fused per stop
    presteer_s: float = 0.15          # wheel set with throttle 0 before the pulse
    kick_pct: float = 15.0            # extra throttle at the pulse start (stiction)
    kick_s: float = 0.35
    step_max_m: float = 0.12          # move length with full confidence
    step_short_m: float = 0.06        # middle-only or sides-only
    creep_m: float = 0.03             # weak evidence
    max_creeps: int = 2               # weak stops in a row before a safe stop
    max_recaptures: int = 3           # safe-stop retries before the run ends
    offset_max_m: float = 0.04        # sanity: distance from the middle line
    heading_max_deg: float = 45.0     # sanity: angle to the middle line
    min_radius_m: float = 0.10        # tightest bend the car can drive
    frames_agree_m: float = 0.01      # the captured frames must agree this well
    move_agree_m: float = 0.03        # a move must land this close to its plan
    offboard_ahead_m: float = 0.08    # board edge closer than this ahead -> safe stop
    lookahead_extra_m: float = 0.04   # steer at the middle line this far past the step
    memory_agree_m: float = 0.015     # this stop's line and the remembered one must agree this well
    memory_stops: int = 2             # stops in a row that may run on the remembered line
    jump_max_m: float = 0.08          # this stop's line further than this from the remembered one: use memory
    corner_turn_deg: float = 45.0     # line turning more than this just ahead: short steps
    lane_margin_m: float = 0.025      # the driving line keeps this far inside the side lines
    bend_extend_m: float = 0.06       # continue a bend this far past where the line was seen
    corner_inside_m: float = 0.03     # in a bend the driving line may go this far past the inner side line
    bend_kappa: float = 4.0           # middle line curving more than this (1/m) is a bend
    bend_reach_m: float = 0.35        # ... starting at most this far ahead (the inside allowance runs up to it)
    record_step_m: float = 0.10       # longest step on the board-recording lap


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
class FastConfig:
    """Milestone 13: the non-stop run on a recorded board map."""
    speed_straight_mps: float = 0.25
    speed_corner_mps: float = 0.15
    corner_kappa: float = 3.0         # line curvature (1/m) that counts as a corner
    slow_ahead_m: float = 0.25        # slow down this far before a corner
    lookahead_m: float = 0.06         # pure pursuit: this far ahead ...
    lookahead_s: float = 0.25         # ... plus this many seconds of driving
    margin_m: float = 0.045           # the driving line keeps this far inside the lane edge
    edge_margin_m: float = 0.05       # ... or, where the board goes on past the lane, this far
                                      # from the board's edge (map error included)
    unseen_extra_m: float = 0.03      # where no edge was ever seen: lane half width + this
    perceive_every: int = 2           # look at every Nth picture
    fix_len_m: float = 0.15           # match this much middle line to the map
    gate_m: float = 0.02              # line pixels this close to where the map's middle should be
    fix_gain: float = 0.6             # take this share of each fix
    fix_rms_m: float = 0.006          # a match worse than this is ignored
    fix_max_m: float = 0.15           # and so is one that moves the car more than this
    vo_learn: float = 0.1             # share of each picture-to-picture speed reading learned
    steer_learn: float = 0.5          # share of each measured turning error learned
    vo_gain: float = 0.7              # share of each picture-to-picture distance error corrected
    fix_max_deg: float = 12.0         # or turns it more than this
    speed_learn: float = 0.5          # share of each measured speed error taken into the model
    prior_along_m: float = 0.08       # how far the estimate may be off, for the match
    prior_side_m: float = 0.05
    prior_deg: float = 15.0
    along_turn_deg: float = 20.0      # the line in view must turn this much to fix along-track
    lost_s: float = 1.5               # no fix this long: stop and go on stop-and-go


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
    stepper: StepperConfig = field(default_factory=StepperConfig)
    simcar: SimCarConfig = field(default_factory=SimCarConfig)
    fast: FastConfig = field(default_factory=FastConfig)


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


def _validate_stepper(s: StepperConfig) -> None:
    if s.latency_s < 0 or s.presteer_s < 0 or s.kick_s < 0:
        raise ConfigError("stepper: times must not be negative")
    if s.still_frames < 1 or s.capture_frames < 1 or s.still_diff <= 0:
        raise ConfigError("stepper: still_frames and capture_frames >= 1, still_diff > 0")
    if not 0 < s.creep_m <= s.step_short_m <= s.step_max_m <= 0.30:
        raise ConfigError("stepper: need 0 < creep_m <= step_short_m <= step_max_m <= 0.30")
    if not 0 <= s.kick_pct <= 50:
        raise ConfigError("stepper.kick_pct must be 0..50")
    if s.max_creeps < 0 or s.max_recaptures < 0:
        raise ConfigError("stepper: max_creeps and max_recaptures must not be negative")
    for name in ("offset_max_m", "min_radius_m", "frames_agree_m", "move_agree_m",
                 "offboard_ahead_m"):
        if getattr(s, name) <= 0:
            raise ConfigError(f"stepper.{name} must be positive")
    if not 0 < s.heading_max_deg < 90:
        raise ConfigError("stepper.heading_max_deg must be 0..90")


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
    _validate_stepper(cfg.stepper)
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
        "lane": LaneConfig, "stepper": StepperConfig, "simcar": SimCarConfig, "fast": FastConfig,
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
