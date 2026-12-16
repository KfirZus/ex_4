"""Paper track profile: black lines on white paper, low level camera (No. 6401)."""

import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from rc_autodrive.config import load_config
from rc_autodrive.perception.lane import CenterLineDetector, ground_row, to_ground
from rc_autodrive.sim.benchmark import run
from rc_autodrive.sim.world import SimWorld

PAPER = Path(__file__).resolve().parents[1] / "config.paper.yaml"


def test_paper_profile_loads_and_renders_16_9() -> None:
    cfg = load_config(str(PAPER))
    assert cfg.pilot.line_color == "auto" and cfg.pilot.steering_law == "pursuit"
    img = SimWorld(replace(cfg, sim=replace(cfg.sim, track="paper_loop"))).render()  # a dash right ahead
    assert img.shape == (180, 320, 3)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert gray[-1].mean() > 150             # white paper under the car
    assert gray[-5:, 150:170].min() < 90     # black dash in the middle


def test_to_ground_inverts_ground_row() -> None:
    cam = load_config(str(PAPER)).camera
    for d in (0.06, 0.12, 0.3):
        row = ground_row(d, cam, 320, 180)
        fwd, left = to_ground(np.array([[160.0, row]]), cam, 320, 180)[0]
        assert abs(fwd - d) < 1e-6 and abs(left) < 1e-9
    assert len(to_ground(np.array([[160.0, 80.0]]), cam, 320, 180)) == 0   # above the horizon


def test_dark_line_found_on_paper() -> None:
    cfg = load_config(str(PAPER))
    geo = CenterLineDetector(cfg.pilot, cfg.camera).detect(SimWorld(cfg).render(), 0.12)
    assert geo.found and geo.near is not None and abs(geo.near[0] - 160) < 15


def test_solid_edge_line_is_not_taken_for_the_center_line() -> None:
    cfg = load_config(str(PAPER))
    img = np.full((180, 320, 3), 210, np.uint8)
    cv2.line(img, (60, 179), (150, 95), (20, 20, 20), 4)          # solid edge, left
    assert not CenterLineDetector(cfg.pilot, cfg.camera).detect(img, 0.12).found
    for y in range(179, 95, -20):                                  # dashed center line: 8 px dash, 12 px gap
        cv2.line(img, (200 - (179 - y) // 4, y), (200 - (179 - y + 8) // 4, y - 8), (20, 20, 20), 4)
    geo = CenterLineDetector(cfg.pilot, cfg.camera).detect(img, 0.12)
    assert geo.found and geo.near is not None and geo.near[0] > 150


def _fast_car(cfg):  # type: ignore[no-untyped-def]
    """The pilot's control law on a quick car with a short WiFi delay (laps in seconds)."""
    return replace(cfg, car=replace(cfg.car, max_speed_mps=0.83, max_steer_deg=28.0, speed_curve=()),
                   pilot=replace(cfg.pilot, latency_s=0.20),
                   sim=replace(cfg.sim, video_delay_s=0.08, command_delay_s=0.04))


def test_pursuit_drives_the_hairpin_track() -> None:
    cfg = _fast_car(load_config(str(PAPER)))
    cfg = replace(cfg, sim=replace(cfg.sim, track="paper_hairpin"))
    result = run(cfg, duration_s=35.0, stop_on_exit=True)    # slower in the bends: a lap takes longer
    assert result.score.time_s >= 34.9           # never left the lane
    assert result.score.laps >= 1
    assert result.score.max_offset_m < 0.5 * cfg.sim.lane_half_width_m


def test_measured_car_and_delay_stay_in_the_lane() -> None:
    """The profile as measured on the real car: 0.33 s delay, ~0.7 m/s top speed (tape, 2026-12-14)."""
    cfg = load_config(str(PAPER))
    assert cfg.pilot.latency_s >= 0.3 and 0.5 < cfg.car.max_speed_mps < 0.9
    cfg = replace(cfg, sim=replace(cfg.sim, track="paper_s"))
    result = run(cfg, duration_s=45.0, stop_on_exit=True)
    assert result.score.time_s >= 44.9
    assert result.score.max_offset_m < 0.5 * cfg.sim.lane_half_width_m


def test_tight_bend_is_not_cut_when_the_steering_model_is_right() -> None:
    """Real run 2026-12-12: in a right bend of ~0.07-0.1 m radius the car drove
    4-5 cm inside. The car's full lock measured 17-22 /m (turn rate / floor
    speed), the old model said 9 /m (22 deg): every command turned it ~2x
    harder than the pilot expected. Same bend in the simulator, car as measured."""
    cfg = load_config(str(PAPER))
    real_deg = 41.0                                       # measured lock, ~19 /m

    def worst(model_deg: float) -> float:
        # At the pace of that run (~0.05 m/s: the tired battery, 35/30 on 0.15 m/s linear).
        # At today's 47/37 on the measured speed curve both models stay in the lane, but
        # 35 deg cuts 2.8 cm and 22 deg 2.0 cm: retune max_steer_deg at race speed.
        c = replace(cfg, car=replace(cfg.car, max_steer_deg=model_deg, max_speed_mps=0.15, speed_curve=()),
                    race=replace(cfg.race, straight_speed=35, turn_speed=30),
                    sim=replace(cfg.sim, track="tight_r09_90", real_steer_factor=real_deg / model_deg))
        result = run(c, duration_s=30.0, stop_on_exit=True)   # 0.5 m straight, the bend, and on
        assert result.score.time_s >= 29.9                     # never left the lane
        return result.score.max_offset_m

    good = worst(cfg.car.max_steer_deg)
    assert good < 0.025                        # 2.04 cm with the steering curves re-fit 2026-12-16
    assert worst(22.0) > good + 0.005          # the old model cuts deeper (with the 12-12 pilot: 3.7 cm)


def test_wrong_car_model_drives_off_like_the_real_run() -> None:
    """Pilot believes the old guesses (0.83 m/s, 28 deg) but the car is the measured one:
    it takes back its own steering and leaves the lane, as the real car did on 2026-12-09."""
    cfg = load_config(str(PAPER))
    cfg = replace(cfg, race=replace(cfg.race, turn_speed=cfg.race.straight_speed))  # as then: no slowing
    real_speed, real_steer = 0.15, 14.0          # the car as measured on that run
    cfg = replace(cfg, car=replace(cfg.car, max_speed_mps=0.83, max_steer_deg=28.0, speed_curve=()),
                  pilot=replace(cfg.pilot, latency_s=0.33, pursuit_seen_extra_m=0.0,    # the pilot of then
                                live_model=False),
                  sim=replace(cfg.sim, track="paper_loop", video_delay_s=0.25, command_delay_s=0.08,
                              real_speed_factor=real_speed / 0.83,
                              real_steer_factor=real_steer / 28.0))
    result = run(cfg, duration_s=60.0, stop_on_exit=True)
    assert result.score.time_s < 59.0


def test_replay_runs_a_video_through_the_pilot(tmp_path: Path) -> None:
    from rc_autodrive.replay import main as replay_main
    cfg = load_config(str(PAPER))
    world = SimWorld(cfg)
    video = tmp_path / "clip.mp4"
    wr = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"mp4v"), 25.0, (1280, 720))
    for _ in range(10):
        wr.write(cv2.resize(world.render(), (1280, 720)))   # like the car's 16:9 stream
    wr.release()
    cfg_file = tmp_path / "cfg.yaml"
    text = PAPER.read_text(encoding="utf-8").replace("record_dir: runs", f"record_dir: {tmp_path.as_posix()}/runs")
    cfg_file.write_text(text, encoding="utf-8")
    assert replay_main([str(video), "--config", str(cfg_file), "--no-window"]) == 0
    logs = list((tmp_path / "runs").glob("replay_clip_*/log.csv"))
    assert len(logs) == 1
    rows = logs[0].read_text(encoding="utf-8").splitlines()
    assert len(rows) == 11 and rows[1].split(",")[2] == "1"   # header + 10 frames, line found


def test_diagonal_edge_line_and_floor_are_not_the_center_line() -> None:
    """Course-video failures: a slanted solid edge (wide per row, so the row
    tracker saw fake gaps) and dark floor beyond the paper were followed."""
    cfg = load_config(str(PAPER))
    img = np.full((180, 320, 3), 200, np.uint8)
    cv2.line(img, (20, 179), (300, 110), (20, 20, 20), 5)        # shallow solid edge line
    img[100:140, 280:] = (90, 90, 90)                               # wood floor beyond the paper
    assert not CenterLineDetector(cfg.pilot, cfg.camera).detect(img, 0.12).found


def test_auto_mode_finds_white_dashes_on_dark_asphalt() -> None:
    """Course video 12: a printed road mat, white lines on dark asphalt, with
    yellow paint and a solid white edge line. Auto mode must follow the dashes."""
    cfg = load_config(str(PAPER))
    img = np.full((180, 320, 3), (70, 55, 45), np.uint8)               # dark blue-gray asphalt (BGR)
    for y in range(179, 95, -20):                                        # white dashed center line
        cv2.line(img, (160 + (179 - y) // 6, y), (160 + (179 - y + 9) // 6, y - 9), (235, 235, 235), 4)
    cv2.line(img, (20, 179), (120, 100), (235, 235, 235), 4)            # solid white edge line
    cv2.rectangle(img, (250, 120), (319, 179), (40, 200, 230), -1)      # yellow paint (BGR)
    det = CenterLineDetector(cfg.pilot, cfg.camera)
    geo = det.detect(img, 0.12)
    assert det.bright_lines                                              # it saw a dark track
    assert geo.found and geo.near is not None and 150 < geo.near[0] < 190


def test_auto_mode_rejects_edge_line_and_paint_without_dashes() -> None:
    cfg = load_config(str(PAPER))
    img = np.full((180, 320, 3), (70, 55, 45), np.uint8)
    cv2.line(img, (20, 179), (300, 110), (235, 235, 235), 5)            # only a solid edge line
    cv2.rectangle(img, (130, 140), (190, 179), (40, 200, 230), -1)      # and yellow paint
    assert not CenterLineDetector(cfg.pilot, cfg.camera).detect(img, 0.12).found


def test_dim_camera_paper_is_still_a_paper_track() -> None:
    """The 6401's own camera shows the white paper at gray ~120, not ~200: auto
    mode must still see dark lines (it decides by contrast, not brightness)."""
    cfg = load_config(str(PAPER))
    img = np.full((180, 320, 3), 120, np.uint8)                        # dim white paper
    for y in range(179, 95, -20):                                        # black dashes
        cv2.line(img, (160, y), (160, y - 9), (25, 25, 25), 5)
    det = CenterLineDetector(cfg.pilot, cfg.camera)
    geo = det.detect(img, 0.12)
    assert not det.bright_lines
    assert geo.found and geo.near is not None and abs(geo.near[0] - 160) < 10


def test_single_false_find_does_not_restart_a_lost_car() -> None:
    """Real run 2026-12-10: after the line was lost, lone false finds kept the car
    going at full lock for 2 s. A lost line must come back for several frames in a row."""
    from rc_autodrive.control.lane_pilot import RECOVER_FRAMES, LanePilot
    from rc_autodrive.control.race import RaceSnapshot
    from rc_autodrive.models import Frame, Mode
    from rc_autodrive.perception.lane import LaneGeometry

    from rc_autodrive.control.lane_pilot import LanePilot
    from rc_autodrive.control.race import RaceSnapshot
    from rc_autodrive.models import Frame, Mode

    cfg = load_config(str(PAPER))
    pilot = LanePilot(cfg.pilot, cfg.camera, cfg.car)
    race = RaceSnapshot(Mode.AUTO, 1e9, 35, 35)
    lost = LaneGeometry(320, 180, np.zeros((0, 2)), None, None, None, 0.0, (100, 170), 110)
    found_geo = LaneGeometry(320, 180, np.array([[160.0, 170.0], [160.0, 110.0]]), np.array([0.0, 160.0]),
                             (160.0, 140.0), None, 0.0, (100, 170), 110)
    img = np.zeros((180, 320, 3), np.uint8)
    seq = [True] * 10 + [False] * 40 + [True] + [False] * 3 + [True] + [False] * 3
    t = 0.0
    pilot._last_seen = 0.0
    speeds = []
    for f in seq:
        pilot._detector.detect = lambda image, look, g=(found_geo if f else lost): g  # type: ignore[method-assign]
        out = pilot.decide(Frame(img, int(t * 25), t), race, now=t)
        speeds.append(out.command.speed)
        t += 0.04
    assert speeds[9] > 0                         # driving on the line
    assert speeds[49] == 0.0                     # lost > lost_stop_s: stopped
    assert all(s == 0.0 for s in speeds[50:])    # lone finds did not restart it
    assert RECOVER_FRAMES >= 2


def _image_points(cfg, floor):  # type: ignore[no-untyped-def]
    """Floor points (forward, left) in m -> image points of the level paper-profile camera."""
    import math
    w, h = cfg.timing.processing_size
    f = (w / 2) / math.tan(math.radians(cfg.camera.hfov_deg) / 2)
    return np.array([[w / 2 - f * left / fwd, h / 2 + f * cfg.camera.height_m / fwd] for fwd, left in floor])


def _pursue(cfg, floor, frames=1):  # type: ignore[no-untyped-def]
    from rc_autodrive.control.lane_pilot import LanePilot
    from rc_autodrive.control.race import RaceSnapshot
    from rc_autodrive.models import Mode
    from rc_autodrive.perception.lane import LaneGeometry

    pilot = LanePilot(cfg.pilot, cfg.camera, cfg.car)
    w, h = cfg.timing.processing_size
    pts = _image_points(cfg, floor)
    geo = LaneGeometry(w, h, pts, np.array([0.0, w / 2]), (float(pts[0, 0]), float(pts[0, 1])),
                       None, 0.0, (111, 179), 110)
    for _ in range(frames):
        out = pilot._pursuit(geo, RaceSnapshot(Mode.AUTO, 1e9, 35, 35))
    assert out is not None
    return out.command.steering


def test_short_angled_line_is_extended_not_chased() -> None:
    """Real run 2026-12-10: in a curve only one dash, 3 cm of line, was seen, at the
    left and heading right. Aiming at its far end, 8 cm away and still to the left,
    turned the wheel hard left; continued, the line crosses straight ahead."""
    cfg = load_config(str(PAPER))
    cfg = replace(cfg, pilot=replace(cfg.pilot, lookahead_margin_m=0.10))   # as on that run
    floor = [(0.045 + 0.0031 * i, 0.034 - 0.002 * i) for i in range(12)]  # 4.5-7.9 cm, 3.4 -> 1.2 cm left
    assert _pursue(cfg, floor) >= 45     # the line crosses ahead: about straight, not a hard left


def test_lane_offset_drives_beside_the_line() -> None:
    cfg = load_config(str(PAPER))
    floor = [(0.05 + 0.01 * i, 0.0) for i in range(12)]                    # straight ahead, centered
    assert abs(_pursue(cfg, floor) - 50) < 1
    right = replace(cfg, pilot=replace(cfg.pilot, lane_offset_m=0.024))
    assert _pursue(right, floor) > 53                                       # steer right, off the line


def test_straight_line_is_not_a_bend() -> None:
    cfg = load_config(str(PAPER))
    floor = [(0.05 + 0.01 * i, 0.002 * (-1) ** i) for i in range(12)]      # straight, with dash noise
    assert abs(_pursue(cfg, floor) - 50) < 3


def _project(cam, fwd, left, w=320, h=180):  # type: ignore[no-untyped-def]
    """Floor point -> image pixel (the inverse of to_ground), checked against it."""
    f = (w / 2) / math.tan(math.radians(cam.hfov_deg) / 2)
    x, y = w / 2 - f * left / fwd, ground_row(fwd, cam, w, h)
    back = to_ground(np.array([[x, y]]), cam, w, h)[0]
    assert abs(back[0] - fwd) < 1e-3 and abs(back[1] - left) < 1e-3
    return x, y


def test_line_seen_nearly_across_the_image_is_followed() -> None:
    """Coming into a bend at a steep angle (camera_6, frame 712) the dashed line
    runs almost across the image: dashes far apart sideways, few rows each, and
    blurred in dim light. It must still be found, and the edge line beside it
    must not be taken instead."""
    cfg = load_config(str(PAPER))
    cam = cfg.camera
    img = np.full((180, 320, 3), 125, np.uint8)                        # dim paper, like the 6401
    ang = math.radians(62)                                              # line at 62 deg to the car
    along = np.array([math.cos(ang), math.sin(ang)])
    normal = np.array([-along[1], along[0]])
    start = np.array([0.05, -0.015])
    for k in range(4):                                                  # 2 cm dash, 2 cm gap
        a, b = start + along * 0.04 * k, start + along * (0.04 * k + 0.02)
        cv2.line(img, tuple(int(v) for v in _project(cam, *a)), tuple(int(v) for v in _project(cam, *b)),
                 (25, 25, 25), 4)
    edge = [start - normal * 0.045 + along * t for t in np.linspace(-0.05, 0.3, 60)]   # solid edge line beside it
    edge_px = [tuple(int(v) for v in _project(cam, *p)) for p in edge if p[0] > 0.035]
    for p, q in zip(edge_px, edge_px[1:]):
        cv2.line(img, p, q, (25, 25, 25), 4)
    img = cv2.GaussianBlur(img, (9, 9), 3)                              # motion blur / soft focus
    geo = CenterLineDetector(cfg.pilot, cfg.camera).detect(img, 0.12)
    assert geo.found
    g = to_ground(geo.points, cam, 320, 180)
    off = (g - start) @ normal                                         # distance from the dashed line
    assert np.abs(off).max() < 0.01


def test_bend_is_read_right_when_the_line_runs_across_the_car() -> None:
    """Run 2026-12-12, frames 850-880: inside a right bend the line ran ~60 deg
    across the car, and the old left = f(forward) fit read it as a LEFT bend of
    10-15 /m. The bend estimate must give the sign and size in any direction."""
    from rc_autodrive.control.line_geometry import line_curvature

    r, h0 = 0.09, math.radians(-60)                      # right bend, line heading 60 deg to the right
    th = np.linspace(0.0, 0.8, 12)
    arc = np.stack([r * np.sin(th), -r * (1 - np.cos(th))], axis=1)
    rot = np.array([[math.cos(h0), -math.sin(h0)], [math.sin(h0), math.cos(h0)]])
    pts = arc @ rot.T + [0.05, 0.03]
    assert abs(line_curvature(pts[:, 0], pts[:, 1]) - (-1 / r)) < 1.5
    left = np.stack([r * np.sin(th), r * (1 - np.cos(th))], axis=1) + [0.045, 0.0]
    assert abs(line_curvature(left[:, 0], left[:, 1]) - 1 / r) < 1.5
    zigzag = 0.002 * (-1.0) ** np.arange(12)              # straight, with dash noise
    assert abs(line_curvature(np.linspace(0.05, 0.2, 12), zigzag)) < 0.5


def test_lamp_glare_does_not_switch_the_paper_track_to_white_lines() -> None:
    """Run 2026-12-13: the car stood on the paper beside a lamp's reflection and
    the gray floor; one frame's contrast said 'white lines on asphalt', the
    detector looked for white lines and never found the dashes again."""
    cfg = load_config(str(PAPER))
    det = CenterLineDetector(cfg.pilot, cfg.camera)
    paper = np.full((180, 320, 3), 150, np.uint8)
    for y in range(179, 115, -16):
        cv2.line(paper, (160, y), (160, y - 7), (25, 25, 25), 5)
    for _ in range(5):
        assert det.detect(paper, 0.10).found and not det.bright_lines
    glare = paper.copy()
    glare[112:, 200:] = 90                                   # gray floor beyond the paper
    cv2.ellipse(glare, (120, 150), (30, 25), 0, 0, 360, (255, 255, 255), -1)   # lamp reflection
    for _ in range(20):
        geo = det.detect(glare, 0.10)
        assert not det.bright_lines and geo.found


def test_dark_mat_is_still_found_in_auto_mode_after_paper() -> None:
    cfg = load_config(str(PAPER))
    det = CenterLineDetector(cfg.pilot, cfg.camera)
    mat = np.full((180, 320, 3), (70, 55, 45), np.uint8)
    for y in range(179, 95, -20):
        cv2.line(mat, (160, y), (160, y - 9), (235, 235, 235), 4)
    det.detect(np.full((180, 320, 3), 150, np.uint8), 0.10)   # one paper frame first
    for _ in range(15):
        det.detect(mat, 0.10)
    assert det.bright_lines and det.detect(mat, 0.10).found


def test_glossy_tape_on_a_colored_mat_is_found_by_its_saturation() -> None:
    """Run 2026-12-13 on a pink mat: shiny black tape looked as bright as the mat
    (a dark outline, a light middle), the line was lost 0.5 s after the start.
    In saturation the tape is gray against the colored mat."""
    cfg = load_config(str(PAPER))
    mat = np.full((180, 320, 3), (150, 95, 165), np.uint8)       # BGR pink, gray ~118, S ~108
    for y in range(179, 100, -18):                               # gray dashes, as bright as the mat
        cv2.line(mat, (160, y), (160, y - 8), (118, 118, 118), 4)
    on = CenterLineDetector(cfg.pilot, cfg.camera)
    off = CenterLineDetector(replace(cfg.pilot, colored_floor_sat=0.0), cfg.camera)
    assert on.detect(mat, 0.10).found
    assert not off.detect(mat, 0.10).found
    paper = np.full((180, 320, 3), (120, 150, 175), np.uint8)    # warm-lit paper, S ~80, below the gate
    hsv = cv2.cvtColor(paper, cv2.COLOR_BGR2HSV)
    assert float(np.median(hsv[:, :, 1])) < cfg.pilot.colored_floor_sat
    assert not on.detect(paper, 0.10).found                     # no line made up from nothing


def test_no_throttle_right_after_the_camera_stalls() -> None:
    """Run 2026-12-13: a ~5 s camera stall just before the start; afterwards the
    picture lagged and the car drove 0.8 s on a frozen image off the mat."""
    from rc_autodrive.control.lane_pilot import LanePilot
    from rc_autodrive.control.race import RaceSnapshot
    from rc_autodrive.models import Frame, Mode

    cfg = load_config(str(PAPER))
    pilot = LanePilot(cfg.pilot, cfg.camera, cfg.car)
    race = RaceSnapshot(Mode.AUTO, 1e9, cfg.race.straight_speed, cfg.race.turn_speed)
    img = np.full((180, 320, 3), 150, np.uint8)
    for y in range(179, 100, -18):
        cv2.line(img, (160, y), (160, y - 8), (25, 25, 25), 4)
    t = 0.0
    for _ in range(30):
        out = pilot.decide(Frame(img, 0, t), race, now=t)
        t += 0.04
    assert out.command.speed > 0
    t += 2.0                                                   # the stream stalls
    held = []
    for _ in range(40):
        held.append(pilot.decide(Frame(img, 0, t), race, now=t).command.speed)
        t += 0.04
    assert all(v == 0 for v in held[:24]) and held[-1] > 0    # ~1 s hold, then drives on


def test_no_race_timer_when_duration_is_zero(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """2026-12-13: test drives need more than a minute of video; duration_s 0 = no limit."""
    from rc_autodrive.config import RaceConfig
    from rc_autodrive.control.race import RaceState

    race = RaceState(RaceConfig(duration_s=0, speeds_file=str(tmp_path / "s.json")))
    race.start_race(now=0.0)
    assert not race.timer_expired(now=3600.0)
    timed = RaceState(RaceConfig(duration_s=60, speeds_file=str(tmp_path / "s.json")))
    timed.start_race(now=0.0)
    assert timed.timer_expired(now=61.0)


def test_line_lost_in_a_turn_keeps_turning_longer() -> None:
    """Real run 2026-12-13: 12 of 14 losses came at full lock, the line leaving the view
    on the inside of the bend. Lost in a turn: full lock that way, and stop only after
    lost_turn_stop_s; lost on a straight: stop after lost_stop_s as before."""
    from rc_autodrive.control.lane_pilot import LanePilot
    from rc_autodrive.control.race import RaceSnapshot
    from rc_autodrive.models import Frame, Mode

    cfg = load_config(str(PAPER))
    p = cfg.pilot
    assert p.lost_turn_min > 0 and p.lost_turn_stop_s > p.lost_stop_s
    w, h = cfg.timing.processing_size
    blank = np.full((h, w, 3), 200, np.uint8)                 # no line anywhere
    race = RaceSnapshot(Mode.AUTO, 1e9, 35, 30)

    def run(steering, t):  # type: ignore[no-untyped-def]
        pilot = LanePilot(cfg.pilot, cfg.camera, cfg.car)
        pilot._steering, pilot._speed, pilot._last_seen = steering, 30.0, 0.0
        out = None
        for i in range(1, int(t / 0.04) + 1):
            out = pilot._decide(Frame(blank, i, i * 0.04), race, i * 0.04)
        assert out is not None and not out.line_found
        return out.command

    mid = (p.lost_stop_s + p.lost_turn_stop_s) / 2
    turning = run(88.0, mid)
    assert turning.steering == 100.0 and turning.speed > 0      # full right lock, still going
    assert run(12.0, mid).steering == 0.0                       # left too
    straight = run(55.0, mid)
    assert straight.speed == 0.0                                 # lost on a straight: stopped
    assert run(88.0, p.lost_turn_stop_s + 0.3).speed == 0.0     # and a turn stops in the end


def test_clear_straight_gets_a_boost_and_a_bend_takes_it_away() -> None:
    """2026-12-13: on long straights it held straight_speed. With the line straight as far
    as the camera sees, the speed builds up to boost_pct more; a bend in view: none."""
    from rc_autodrive.control.lane_pilot import LanePilot
    from rc_autodrive.control.race import RaceSnapshot
    from rc_autodrive.models import Mode
    from rc_autodrive.perception.lane import LaneGeometry

    cfg = load_config(str(PAPER))
    assert cfg.pilot.boost_pct > 0
    w, h = cfg.timing.processing_size
    race = RaceSnapshot(Mode.AUTO, 1e9, 35, 30)

    def geo_of(floor):  # type: ignore[no-untyped-def]
        pts = _image_points(cfg, floor)
        return LaneGeometry(w, h, pts, np.array([0.0, w / 2]), (float(pts[0, 0]), float(pts[0, 1])),
                            None, 0.0, (111, 179), 110)

    def speeds(*parts, pilot=None):  # type: ignore[no-untyped-def]
        pilot = pilot or LanePilot(cfg.pilot, cfg.camera, cfg.car)
        out = []
        for floor, frames in parts:
            geo = geo_of(floor)
            for _ in range(frames):
                pilot._now = len(out) * 0.04
                o = pilot._pursuit(geo, race)
                assert o is not None
                out.append(o.command.speed)
        return out

    line = [(0.05 + 0.01 * i, 0.0) for i in range(14)]                       # 5..18 cm, dead ahead
    r = 0.10
    curve = [(0.05 + 0.006 * i, r - math.sqrt(r * r - (0.006 * i) ** 2)) for i in range(12)]
    straight = speeds((line, 70))
    assert straight[-1] == pytest.approx(35 + cfg.pilot.boost_pct)
    settle = int(cfg.pilot.boost_settle_s / 0.04)
    assert max(straight[:settle - 1]) <= 35.0                                # right after a turn: no boost yet
    assert straight[settle + 5] < straight[-1]                               # built up, not at once
    assert max(speeds((curve, 40))) <= 35.0
    assert max(speeds(([(0.05 + 0.01 * i, 0.0) for i in range(5)], 40))) <= 35.0   # only 9 cm seen

    # 2026-12-13: a boost cut by a corner is paid back under turn_speed for boost_brake_s
    s = speeds((line, 70), (curve, 40))
    brake = int(cfg.pilot.boost_brake_s / 0.04)
    assert max(s[71:70 + brake]) <= 30 - cfg.pilot.boost_pct + 1e-6
    assert s[-1] > 30 - cfg.pilot.boost_pct                                  # and only for a while


def test_battery_text() -> None:
    from rc_autodrive.app import battery_text

    assert "?" in battery_text(None)
    assert "100%" in battery_text(3.5)
    assert "LOW" in battery_text(0.7)
    assert " 50%" in battery_text(1.8)



# --- track #1: the real white board, exact from its overhead photo (2026-12-14) ---

def test_white_1_is_the_real_board() -> None:
    """tracks/white_1: drawn from the rectified photo of the 100 x 70 cm board, so the
    lap, the lane width and the start (blue line, heading down the right straight,
    clockwise) are the board's own."""
    from rc_autodrive.sim.track import Track

    cfg = load_config(str(PAPER))
    t = Track.build(replace(cfg.sim, track="white_1"))
    assert t.mat_rect == pytest.approx((0.0, 0.0, 0.70, 1.00))
    assert 3.0 < t.length_m < 3.4                        # 3.2 m around the dashes
    assert t.half_widths is not None
    width = t.half_widths.sum(axis=1)
    assert 0.08 < float(np.median(width)) < 0.12         # ~10.5 cm between the solid lines
    x, y, yaw = t.start_pose()
    assert (x, y) == pytest.approx((0.64, 0.49), abs=0.01)
    assert math.degrees(yaw) == pytest.approx(-90, abs=5)  # down the right straight
    area = 0.5 * float(np.sum(t.center[:, 0] * np.roll(t.center[:, 1], -1)
                              - np.roll(t.center[:, 0], -1) * t.center[:, 1]))
    assert area < 0                                       # clockwise seen from above
    assert t.texture[..., :].min() < 20                   # the black lines are drawn


def test_white_1_drives_the_sim_car_with_the_real_car_spec() -> None:
    """vehicle/real_car.yaml: with sim.car_speed spec, the spec's 3 km/h is the sim car's
    top speed; by default (measured) it is the real car's measured car.max_speed_mps.
    What the spec leaves out (wheelbase, steering lock) stays as measured in the profile."""
    cfg = load_config(str(PAPER))
    world = SimWorld(replace(cfg, sim=replace(cfg.sim, track="white_1")))
    assert world.car.cfg.max_speed_mps == pytest.approx(cfg.car.max_speed_mps)
    world = SimWorld(replace(cfg, sim=replace(cfg.sim, track="white_1", car_speed="spec")))
    assert world.vehicle is not None
    assert world.car.cfg.max_speed_mps == pytest.approx(3 / 3.6)
    assert world.car.cfg.wheelbase_m == cfg.car.wheelbase_m
    assert world.car.cfg.max_steer_deg == cfg.car.max_steer_deg
    assert world.vehicle.length_m == pytest.approx(0.068) and world.vehicle.width_m == pytest.approx(0.032)


def test_pilot_drives_white_1_at_the_measured_speed() -> None:
    """With the car as fast as measured on the real car (config car.max_speed_mps, not
    the spec's 3 km/h), the pilot follows the board's own dashes through the first
    corner and the S without leaving the lane."""
    cfg = load_config(str(PAPER))
    cfg = replace(cfg, sim=replace(cfg.sim, track="white_1", car_speed="measured"))
    result = run(cfg, duration_s=30.0, stop_on_exit=True)
    assert result.score.out_of_lane_s == 0.0
    assert result.score.max_offset_m < 0.04          # lane: ~5 cm to each side line
    assert result.score.mean_speed_mps > 0.05        # 38/37 with the 0.65 s delay measured 2026-12-15


def test_overhead_video_of_a_sim_run(tmp_path: Path) -> None:
    """benchmark --video also writes top.mp4: the board from above with the car on it."""
    from rc_autodrive.sim.topview import TopView

    cfg = load_config(str(PAPER))
    world = SimWorld(replace(cfg, sim=replace(cfg.sim, track="white_1")))
    top = TopView(world.track, car_length_m=0.068, car_width_m=0.032)
    x, y, yaw = world.track.start_pose()
    img = top.render(x, y, yaw)
    assert img.shape[1::-1] == top.size and top.size[0] % 2 == 0 and top.size[1] % 2 == 0
    px, py = (int(v) for v in top.px(x, y))
    assert tuple(img[py, px]) == (0, 200, 255)            # the car, drawn where it is
    run(replace(cfg, sim=replace(cfg.sim, track="paper_s")), duration_s=0.5, video_dir=tmp_path)
    cap = cv2.VideoCapture(str(tmp_path / "top.mp4"))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > 5


def test_edge_path_is_inside_the_side_line() -> None:
    """FR-12 guardrail: with the center line lost, the path runs edge_offset_m from
    the side line, on the car's side of it (a left line -> path to its right)."""
    from rc_autodrive.control.lane_pilot import LanePilot

    cfg = load_config(str(PAPER))
    pilot = LanePilot(replace(cfg.pilot, edge_fallback=True, edge_offset_m=0.05), cfg.camera, cfg.car)
    fwd = np.linspace(0.03, 0.20, 40)
    for side_line, want in ((0.08, 0.03), (-0.07, -0.02)):
        line = np.stack([fwd, np.full_like(fwd, side_line)], axis=1)
        pilot._detector.edge_lines = lambda _max, line=line: [line]   # noqa: SLF001
        found = pilot._edge_path()                                     # noqa: SLF001
        assert found is not None
        path = found[1]
        assert np.allclose(path[:, 1], want, atol=0.002)


def test_pink_1_is_the_pink_board_with_its_sign_and_silver_tape() -> None:
    """tracks/pink_1: the pink board from the photos of 2026-12-15, with the camel sign
    and the shiny silver tape drawn in their own colors (decor.png)."""
    from rc_autodrive.sim.track import Track

    cfg = load_config(str(PAPER))
    t = Track.build(replace(cfg.sim, track="pink_1"))
    assert 2.9 < t.length_m < 3.2
    assert t.half_widths is not None and 0.04 < float(np.median(t.half_widths)) < 0.08
    board = t.texture[t.texture.shape[0] // 2]                  # a row across the board
    assert (np.abs(board.astype(int) - (150, 95, 165)).sum(axis=1) < 30).any()   # pink


def test_lost_in_a_bend_the_outer_side_line_is_not_the_center_line() -> None:
    """Sim, pink board 2026-12-15: lost in the hairpin, the next line found was the
    outer side line; the pilot does not take a line > lost_outside_m to the bend's outside."""
    from rc_autodrive.control.lane_pilot import LanePilot

    cfg = load_config(str(PAPER))
    assert cfg.pilot.lost_outside_m > 0 and cfg.pilot.acquire_near_last_frames > 0
    pilot = LanePilot(cfg.pilot, cfg.camera, cfg.car)
    pilot._lost_turn = -1.0                                      # lost in a left bend
    w, h = cfg.timing.processing_size
    from rc_autodrive.perception.lane import LaneGeometry, to_image
    for left, outside in ((-0.06, True), (0.03, False)):
        pts = to_image(np.array([[0.06 + 0.01 * i, left] for i in range(6)]), cfg.camera, w, h)
        geo = LaneGeometry(w, h, pts, None, (float(pts[0, 0]), float(pts[0, 1])), None, 0.0, (0, h), 0)
        assert pilot._outside_line(geo) is outside


def test_one_misread_frame_in_a_bend_is_ignored() -> None:
    """Real run 2026-12-16 14:34, 97.77 s: in a right bend one frame saw the line bend
    left and sent full left. That frame alone is held; a bend the other way that
    stays (an S-bend) is taken on the next frame."""
    from rc_autodrive.control.lane_pilot import LanePilot
    from rc_autodrive.control.race import RaceSnapshot
    from rc_autodrive.models import Mode
    from rc_autodrive.perception.lane import LaneGeometry

    cfg = load_config(str(PAPER))
    cfg = replace(cfg, pilot=replace(cfg.pilot, pursuit_smoothing=0.0))
    pilot = LanePilot(cfg.pilot, cfg.camera, cfg.car)
    w, h = cfg.timing.processing_size
    race = RaceSnapshot(Mode.AUTO, 1e9, 35, 35)

    def bend(sign: float, r: float, side: float = 0.0):  # type: ignore[no-untyped-def]
        d = 0.9 * min(r, 0.09) / 11
        floor = [(0.045 + d * i, side + sign * (r - math.sqrt(r * r - (d * i) ** 2))) for i in range(12)]
        pts = _image_points(cfg, floor)
        return LaneGeometry(w, h, pts, np.array([0.0, w / 2]), (float(pts[0, 0]), float(pts[0, 1])),
                            None, 0.0, (111, 179), 110)

    right, left = bend(-1.0, 0.09), bend(+1.0, 0.06, 0.03)   # the misread: a left hook, off to the left
    for _ in range(8):
        out = pilot._pursuit(right, race)                     # noqa: SLF001
    assert out is not None and out.command.steering > 52
    held = pilot._pursuit(left, race)                         # noqa: SLF001
    assert held is not None and held.command.steering > 52   # one frame: still right
    taken = pilot._pursuit(left, race)                        # noqa: SLF001
    assert taken is not None and taken.command.steering < 50  # it stays: now left
