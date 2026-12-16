"""Load ``config.yaml`` into typed, validated, read-only settings.

All tuning values live in one YAML file (SRS NFR-10) so students change
numbers, not code. The file is parsed into frozen dataclasses: a typo or an
out-of-range value fails loudly at start-up instead of halfway through a race.
"""

from __future__ import annotations

import math

from dataclasses import dataclass, field, fields
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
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
    rtsp_low_delay: bool = False   # FFmpeg: no input buffering or frame reordering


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
    throttle_ramp_pct_per_s: float = 200.0  # max throttle rise; drops are instant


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
    record_camera: bool = False      # real car: save the raw camera video to runs/<time>/camera.mp4


@dataclass(frozen=True)
class CameraConfig:
    """The real car's camera. The sim renders with it; the pilot uses it to
    turn a look-ahead distance into a frame row (SRS FR-48). ASSUMED values
    until measured from the course FPV video (SOW WP-1.2)."""

    height_m: float = 0.09
    pitch_deg: float = 18.0
    hfov_deg: float = 100.0
    # Frames per second the camera sends. The camera's turn measurement times frames by their
    # number (index / fps): WiFi delivers them in bursts (15 ms, then 100 ms apart), so the
    # arrival time made the measured turn rate swing 15-300 deg/s (runs of 2026-12-16 19:40).
    fps: float = 25.0


@dataclass(frozen=True)
class CarConfig:
    """Car motion limits (SRS SIM-6). ASSUMED until measured on the car."""

    wheelbase_m: float = 0.10
    max_steer_deg: float = 28.0
    max_speed_mps: float = 1.6
    accel_mps2: float = 3.0
    steer_rate_dps: float = 400.0
    # Measured floor speed at some throttle %: ((pct, m/s), ...). Empty = speed grows
    # linearly to max_speed_mps. The curve's shape is scaled so 100 % = max_speed_mps.
    speed_curve: tuple[tuple[float, float], ...] = ()

    def speed_mps(self, throttle_pct: float) -> float:
        """Floor speed at this throttle % (pilot model and sim car alike)."""
        pct = max(0.0, min(100.0, throttle_pct))
        if not self.speed_curve:
            return self.max_speed_mps * pct / 100.0
        xs = [0.0] + [float(p) for p, _ in self.speed_curve]
        ys = [0.0] + [float(v) for _, v in self.speed_curve]
        top = float(np.interp(100.0, xs, ys))
        return self.max_speed_mps * float(np.interp(pct, xs, ys)) / max(top, 1e-9)

    # Measured steering: ((command %, wheel angle as a fraction of max_steer_deg), ...)
    # per side, command % = how far from straight (0) to full lock (100). Empty = the
    # angle grows linearly to max_steer_deg. The real car is far from linear
    # (2026-12-16: 34 % of the right lock already gave 0.77 of it).
    steer_curve_left: tuple[tuple[float, float], ...] = ()
    steer_curve_right: tuple[tuple[float, float], ...] = ()

    def _steer_curve(self, left: bool) -> tuple[list[float], list[float]] | None:
        curve = self.steer_curve_left if left else self.steer_curve_right
        if not curve:
            return None
        return [0.0] + [float(c) for c, _ in curve], [0.0] + [float(f) for _, f in curve]

    def wheel_rad(self, steering: float) -> float:
        """Wheel angle (rad, left positive) for a steering command 0..100 (0 = full left)."""
        cmd = max(-100.0, min(100.0, 2.0 * (50.0 - steering)))      # + = left
        curve = self._steer_curve(cmd > 0)
        frac = abs(cmd) / 100.0 if curve is None else float(np.interp(abs(cmd), *curve))
        return math.copysign(math.radians(self.max_steer_deg) * frac, cmd)

    def steering_for(self, wheel_rad: float) -> float:
        """The steering command 0..100 that gives this wheel angle (inverse of wheel_rad)."""
        frac = abs(wheel_rad) / max(math.radians(self.max_steer_deg), 1e-9)
        curve = self._steer_curve(wheel_rad > 0)
        if curve is None:
            cmd = min(frac, 1.0) * 100.0
        else:
            xs, ys = curve
            cmd = float(np.interp(min(frac, ys[-1]), ys, xs))
        return 50.0 - math.copysign(cmd, wheel_rad) / 2.0

    def lock_rad(self) -> float:
        """The tighter of the two full-lock wheel angles (rad)."""
        return min(abs(self.wheel_rad(0.0)), abs(self.wheel_rad(100.0)))


@dataclass(frozen=True)
class PilotConfig:
    """Lane-following tuning (SRS 4.2 to 4.5, 4.9)."""

    # "bright": white lines on a dark floor; "dark": black lines on white paper;
    # "auto": decided every frame from the floor in front of the car.
    line_color: str = "bright"
    line_threshold: int = 160
    bright_line_threshold: int = 140  # auto mode, dark track: gray above this = white line
    max_line_saturation: int = 255    # white-line pixels need saturation <= this (255 = off)
    road_max_saturation: int = 255    # with require_dashes: road beside a white line, saturation <= this
    near_roi: tuple[float, float] = (0.62, 1.0)
    lookahead_min_row: float = 0.30
    max_jump_px: int = 18
    max_line_px: int = 0           # widest dark/bright run that can be a line; 0 = frame width / 4
    require_dashes: bool = False   # only accept a broken (dashed) line, never a solid edge line
    max_dash_m: float = 0.06       # with require_dashes: a blob longer than this on the floor is a solid line
    dash_gap_rows: int = 0         # a long blob whose core has gaps of this many image lines, between dash-long pieces, is dashes (0 = off)
    min_dash_m: float = 0.01       # ...each inner piece at least this long on the floor
    max_dash_px: float = 40.0      # with require_dashes: a blob spanning more pixels than this is a solid line
    min_dash_px: int = 8           # with require_dashes: smaller blobs are specks, not dashes
    max_gap_m: float = 0.05        # floor distance allowed between two dashes of one line (0 = off)
    auto_paper_gray: float = 95.0     # line_color auto: floor median at or above this = paper track
    auto_dark_mat_gray: float = 70.0  # at or below this = dark mat with white lines; between: by contrast
    colored_floor_sat: float = 0.0    # dark lines: on a floor at least this saturated (HSV S), a pixel whose
    low_sat_ratio: float = 0.6        # saturation is < low_sat_ratio x the floor around it is line too (0 = off)
    mat_gap_sat_ratio: float = 0.6   # colored mat: a gap between dashes shows the mat, saturation >= this x the floor's
    sign_sat_ratio: float = 0.0      # colored mat: darker pixels this many x more saturated than the mat are a road sign (0 = off)
    paper_min_gray: int = 140      # with require_dashes: a line needs paper this bright on both sides
    dark_line_ratio: float = 0.0   # dark lines: threshold = min(line_threshold, ratio x floor median); 0 = off
    paper_ratio: float = 0.0       # with dark_line_ratio: paper beside a line >= min(paper_min_gray, ratio x median)
    min_points: int = 8
    kp: float = 55.0
    kd: float = 8.0
    k_slope: float = 22.0
    slope_straight: float = 0.15
    slope_sharp: float = 0.60
    straight_hold_frames: int = 4
    lost_hold_frames: int = 5
    lost_stop_s: float = 1.0
    battery_power_empty: float = 0.6  # battery meter: measured power (turn gain) shown as 0 %...
    battery_power_full: float = 3.0   # ...and as 100 % (just charged, 2026-12-12: ~3-4)
    boost_pct: float = 0.0           # clear straight ahead: up to this many % above straight_speed (0 = off)
    boost_reach_m: float = 0.16      # ...clear = the line seen straight at least this far ahead
    boost_ramp_s: float = 0.8        # ...reached over this long; gone at once when a bend comes into view
    boost_max_offset_m: float = 0.015  # ...and only while the car is this close to the line
    boost_settle_s: float = 0.0      # ...and only once the line has run straight this long since the last bend
    boost_brake_s: float = 0.0       # boost cut by a bend: this long at turn_speed minus the boost (0 = off)
    acquire_near_last_frames: int = 0   # line lost: search near where it was seen, for this many frames (0 = middle)
    lost_outside_m: float = 0.0     # lost in a bend: a line found this far on its outside is a side line (0 = off)
    lost_turn_bend: float = 0.0      # or: the last seen line bent at least this much (1/m) = lost in a turn (0 = off)
    lost_turn_min: float = 0.0       # line lost while steering this far from straight (0-50) = lost in a turn (0 = off)...
    lost_turn_stop_s: float = 1.0    # ...then keep turning, at full lock, this long before stopping
    stall_gap_s: float = 0.0         # frames further apart than this = the camera stalled (0 = off)
    stall_settle_s: float = 1.0      # ...then no throttle until frames have come steadily this long
    latency_s: float = 0.15
    lookahead_margin_m: float = 0.20
    # "image": PD on the image error and slope (tuned for a camera tilted 18 deg down).
    # "pursuit": line points projected to the floor, pure-pursuit steering from the
    # car's wheelbase; works for any camera height and tilt, e.g. the level 6401 lens.
    steering_law: str = "image"
    pursuit_max_fit_m: float = 0.45  # ignore line points farther ahead than this
    # Far bend preview: follow the line on from the tracked near part into the far
    # floor, read at the camera's full resolution (Frame.far). False = off.
    far_preview: bool = False
    far_band: tuple[float, float] = (0.55, 0.70)   # image rows (fractions of the height) it reads
    far_max_m: float = 0.35          # no farther than this ahead
    curv_straight: float = 1.0       # 1/m: path curvature below this = straight
    curv_sharp: float = 4.0          # 1/m: above this = sharp turn (turn speed)
    pursuit_smoothing: float = 0.0   # 0..0.9: share of the previous steering kept each frame
    pursuit_seen_extra_m: float = 0.0  # pursuit target at most this far past the farthest seen line point (0 = off)
    edge_fallback: bool = False      # center line lost: follow the solid side line, edge_offset_m inside it (FR-12)
    edge_offset_m: float = 0.05      # ...center line to a side line, on the floor
    lane_offset_m: float = 0.0       # pursuit: drive this far right of the center line (- = left). SRS 2.2: 0, on it
    live_speed_share: float = 0.5    # how much of the measured turn gain is speed (rest: steering), 0-1
    live_curve: bool = False         # also learn, per steering size and side, how hard it really turns
    live_model: bool = False         # learn the real speed and left/right steering from the camera while driving
    turn_gain_ok: float = 0.0        # slow down when the camera sees the car turn > this x the model's rate (0 = off)
    turn_gain_min_scale: float = 0.35  # never cut the throttle below this fraction
    turn_gain_bend_ok: float = 0.0   # in a bend, cut only above this gain (0 = turn_gain_ok as on straights)
    turn_gain_min_speed: float = 0.0  # ...and never cuts the throttle below this % (0 = no floor)


@dataclass(frozen=True)
class StepConfig:
    """Stop-and-go pilot (control/step_pilot.py): plan on a standing frame, drive a stretch blind."""

    enabled: bool = False            # True = use the stop-and-go pilot instead of the continuous one
    speed: int = 0                   # throttle % while driving a stretch (0 = race.turn_speed)
    settle_s: float = 0.3            # no motion seen since the stop: a frame counts as standing this long + pilot.latency_s after it
    still_frames: int = 2            # ...and once this many frames in a row show the floor not moving
    settle_timeout_s: float = 1.0    # ...or after this long anyway
    presteer_s: float = 0.15         # turn the wheel with throttle 0 up to this long before setting off (big changes)
    start_lag_s: float = 0.15        # from throttle on until the car really rolls
    step_frac: float = 0.6           # drive this share of how far along the line is seen...
    min_step_m: float = 0.03         # ...but at least this far...
    max_step_m: float = 0.20         # ...and at most this far
    lookahead_m: float = 0.06        # pure-pursuit look-ahead of the planned path
    min_visible_m: float = 0.08      # a stretch ends where at least this much of the seen line is still in view
    hard_turn_m: float = 0.08        # ...and after this much turning near full lock
    view_margin: float = 0.8         # ...within this share of the camera's half field of view
    lost_step_m: float = 0.04        # no line seen: creep this far at full lock round the last bend...
    lost_steps: int = 3              # ...this many times, then stand and wait for the line
    learn: bool = True               # at each stop, correct the speed and steering model from where the line is now
    learn_range: tuple[float, float] = (0.4, 2.5)   # ...within these factors
    first_step_m: float = 0.12       # ...and until the speed has been measured once (in a bend), no longer stretches


@dataclass(frozen=True)
class SimConfig:
    """3D simulator (SRS section 8)."""

    track: str = "default"
    far_size: tuple[int, int] = (0, 0)   # full frame size the far band is rendered at for far_preview (0 = none)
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
    # Top speed of a track's spec car (vehicle/*.yaml): "measured" = car.max_speed_mps, as measured
    # on the real car, so speeds tuned in the sim carry over; "spec" = the spec's advertised top speed.
    car_speed: str = "measured"
    real_speed_factor: float = 1.0  # sim car speed / the pilot's speed model: stress test a wrong calibration
    real_steer_factor: float = 1.0  # sim car wheel angle / the pilot's model (same, for the steering lock)
    real_left_steer_factor: float = 1.0  # and the left lock only (real car 2026-12-15: left ~half the right)
    blur_px: float = 0.8
    noise_std: float = 4.0
    jpeg_quality: int = 70
    shake_deg: float = 0.4
    floor_texture_noise: float = 6.0
    mat_bgr: tuple[int, int, int] | None = None  # paper the track is printed on; None = no mat
    mat_margin_m: float = 0.03       # paper sheet edge beyond the outermost line
    texture_m_per_px: float = 0.004  # floor texture resolution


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
    step: StepConfig = field(default_factory=StepConfig)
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
                "line_bgr", "boundary_bgr", "wall_bgr", "mat_bgr", "far_band", "far_size", "learn_range"):
        if key in values:
            values[key] = tuple(values[key])
    for key in ("speed_curve", "steer_curve_left", "steer_curve_right"):
        if key in values:
            values[key] = tuple(tuple(float(v) for v in pair) for pair in values[key])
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
    if cfg.pilot.steering_law not in ("image", "pursuit"):
        raise ConfigError("pilot.steering_law must be 'image' or 'pursuit'")
    if not 0.0 <= cfg.pilot.pursuit_smoothing <= 0.9:
        raise ConfigError("pilot.pursuit_smoothing must be 0..0.9")
    if cfg.pilot.line_color not in ("bright", "dark", "auto"):
        raise ConfigError("pilot.line_color must be 'bright', 'dark' or 'auto'")
    if not 0.0005 <= cfg.sim.texture_m_per_px <= 0.01:
        raise ConfigError("sim.texture_m_per_px must be 0.0005..0.01")
    if s.throttle_ramp_pct_per_s <= 0:
        raise ConfigError("safety.throttle_ramp_pct_per_s must be positive")
    for name in ("straight_speed", "turn_speed"):
        if not 0 <= getattr(r, name) <= 100:
            raise ConfigError(f"race.{name} must be 0..100 %")
    if not -30.0 <= cfg.camera.pitch_deg < 89.0 or cfg.camera.height_m <= 0:  # the 6401 lens looks level
        raise ConfigError("camera: need -30 <= pitch_deg < 89 and height_m > 0")
    if not 0.0 <= cfg.pilot.near_roi[0] < cfg.pilot.near_roi[1] <= 1.0:
        raise ConfigError("pilot.near_roi must be (top, bottom) fractions, top < bottom")
    curve = cfg.car.speed_curve
    if curve and (any(len(c) != 2 or c[1] < 0 for c in curve)
                  or any(b[0] <= a[0] for a, b in zip(curve, curve[1:])) or not 0 < curve[0][0] <= 100):
        raise ConfigError("car.speed_curve must be [[pct, m/s], ...] with pct rising, 0 < pct <= 100")
    for name in ("steer_curve_left", "steer_curve_right"):
        sc = getattr(cfg.car, name)
        if sc and (any(len(c) != 2 for c in sc) or not 0 < sc[0][0] or sc[-1][0] > 100
                   or any(b[0] <= a[0] or b[1] <= a[1] for a, b in zip(sc, sc[1:])) or sc[0][1] <= 0):
            raise ConfigError(f"car.{name} must be [[command %, fraction], ...] with both rising, 0 < % <= 100")
    if cfg.sim.car_speed not in ("measured", "spec"):
        raise ConfigError("sim.car_speed must be 'measured' or 'spec'")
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
        "camera": CameraConfig, "car": CarConfig, "pilot": PilotConfig, "step": StepConfig,
        "sim": SimConfig,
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
