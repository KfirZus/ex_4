"""Race pilot: floor projection, edge lines, LQR / MPC / pursuit, speed planning,
the first-lap track map, the camera speed observer and the robustness tests."""

import math
from dataclasses import replace

import numpy as np
import pytest

from rc_autodrive.config import AppConfig, CameraConfig, ConfigError, PilotConfig, load_config, validate
from rc_autodrive.control.path import LocalPath
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.control.race_pilot import RacePilot
from rc_autodrive.control.speed_observer import SpeedObserver
from rc_autodrive.control.speed_profile import speed_profile
from rc_autodrive.control.steering import lqr_gain, mpc, pure_pursuit, pursuit_lookahead
from rc_autodrive.control.track_map import TrackMap, min_curvature_offsets
from rc_autodrive.models import DriveCommand, Frame, Mode
from rc_autodrive.perception.lane import CenterLineDetector, ground_row, to_ground
from rc_autodrive.sim.benchmark import randomized, run
from rc_autodrive.sim.track import Track
from rc_autodrive.sim.world import SimWorld


def _straight_path(offset_left: float, heading: float = 0.0) -> LocalPath:
    x = np.arange(0.0, 1.5, 0.01)
    y = offset_left + math.tan(heading) * x
    p = LocalPath.from_floor(x, y, 1.5)
    assert p is not None
    return p


def test_to_ground_inverts_ground_row() -> None:
    cam = CameraConfig()
    for d in (0.2, 0.5, 1.0):
        row = ground_row(d, cam, 320, 240)
        fwd, left = to_ground(np.array([[160.0, row]]), cam, 320, 240)[0]
        assert fwd == pytest.approx(d, rel=1e-6) and left == pytest.approx(0.0, abs=1e-9)
    assert len(to_ground(np.array([[160.0, 10.0]]), cam, 320, 240)) == 0   # above the horizon


def test_path_errors_sign() -> None:
    e_y, e_psi, _ = _straight_path(-0.05).errors()      # line 5 cm to the right of the car
    assert e_y == pytest.approx(0.05, abs=1e-3) and abs(e_psi) < 1e-6
    _, e_psi, _ = _straight_path(0.0, heading=-0.1).errors()   # line turns away right
    assert e_psi == pytest.approx(0.1, abs=1e-3)               # = the car points left of it


def test_lqr_gain_stabilises_the_error_model() -> None:
    v, dt = 1.0, 0.04
    k1, k2 = lqr_gain(v, dt, 60.0, 6.0, 0.02)
    assert k1 > 0 and k2 > 0
    a = np.array([[1, v * dt], [0, 1]])
    b = np.array([[0.5 * v * v * dt * dt], [v * dt]])
    closed = a - b @ np.array([[k1, k2]])
    assert max(abs(np.linalg.eigvals(closed))) < 1.0


def test_mpc_turns_toward_the_line_and_keeps_the_limit() -> None:
    cfg = PilotConfig()
    k = mpc(_straight_path(0.10), 1.0, 0.04, cfg, k_lim=2.0, k_prev=0.0)   # line to the left
    assert 0 < k <= 2.0 + 1e-9
    k = mpc(_straight_path(-0.50), 1.0, 0.04, cfg, k_lim=2.0, k_prev=0.0)  # far right: at the lock
    assert k == pytest.approx(-2.0, abs=1e-6)


def test_pursuit_lookahead_grows_with_speed() -> None:
    cfg = PilotConfig()
    assert pursuit_lookahead(0.2, cfg) < pursuit_lookahead(1.0, cfg) <= cfg.pp_max_m
    assert pure_pursuit(_straight_path(0.1), 0.5, cfg) > 0


def test_speed_profile_brakes_before_a_bend_and_respects_the_view() -> None:
    ds = 0.01
    kappa = np.r_[np.zeros(200), np.full(100, 4.0)]      # 2 m straight, then a tight bend
    v = speed_profile(kappa, ds, v_max=2.0, a_lat=2.0, a_acc=2.0, a_dec=2.0)
    assert v[250] == pytest.approx(math.sqrt(2.0 / 4.0))
    assert np.all(np.diff(v[100:200]) <= 1e-12)         # slowing down on the way in
    assert v[0] == pytest.approx(2.0)
    short = speed_profile(np.zeros(30), ds, v_max=2.0, a_lat=2.0, a_acc=2.0, a_dec=2.0, v_end=0.5)
    assert short[0] == pytest.approx(math.sqrt(0.5 ** 2 + 2 * 2.0 * 0.29))  # can slow to 0.5 by the view's end


def test_min_curvature_line_stays_in_the_lane_and_straightens() -> None:
    t = Track.build(AppConfig().sim, step_m=0.05)
    k = np.gradient(np.unwrap(t.heading)) / 0.05
    off = min_curvature_offsets(k, 0.05, 0.05)
    assert np.max(np.abs(off)) <= 0.05 + 1e-9
    k_line = k + (np.roll(off, -1) - 2 * off + np.roll(off, 1)) / 0.0025 + k * k * off
    assert np.max(np.abs(k_line)) < 0.8 * np.max(np.abs(k))


def test_track_map_closes_the_lap_and_localizes() -> None:
    cfg = PilotConfig()
    t = Track.build(AppConfig().sim, step_m=0.02)
    k = np.gradient(np.unwrap(t.heading)) / 0.02
    m = TrackMap(cfg, 0.05, 1.6, 2.0, 2.0, 2.0)
    rng = np.random.default_rng(0)
    for i in range(int(1.6 * len(k))):                    # 1.6 laps, noisy steering
        m.update(0.02, 0.02 * (k[i % len(k)] + rng.normal(0, 0.4)))
    assert m.map is not None
    assert m.map.length_m == pytest.approx(t.length_m, rel=0.02)
    assert m.ready
    # Where the map thinks the car is: what lies ahead on the map is what lies ahead on the track.
    i = int(1.6 * len(k)) % len(k)
    ahead_track = k[(i + np.arange(150)) % len(k)]
    ahead_map = m.ahead("kappa", np.arange(150) * 0.02)
    assert np.corrcoef(ahead_track, ahead_map)[0, 1] > 0.9


def test_speed_observer_measures_a_faster_car() -> None:
    base = AppConfig()
    cfg = replace(base, sim=replace(base.sim, real_speed_factor=1.5, track="oval"))
    w = SimWorld(cfg)
    obs = SpeedObserver(cfg.camera, cfg.timing.processing_size)
    for i in range(50):
        w.send(DriveCommand(50, 40))
        for _ in range(8):
            w.step(0.005)
        model_ds = cfg.car.max_speed_mps * 0.4 * 0.04 if i > 10 else None
        obs.update(w.render(), model_ds)
    assert obs.gain == pytest.approx(1.5, rel=0.12)


def test_edges_are_found_and_used_when_the_center_line_is_gone() -> None:
    base = AppConfig()
    geo = CenterLineDetector(base.pilot, base.camera).detect(SimWorld(base).render(), 0.5)
    assert geo.found and len(geo.left_edge) and len(geo.right_edge)
    assert geo.left_edge[:, 0].mean() < geo.points[:, 0].mean() < geo.right_edge[:, 0].mean()
    # the whole center line rubbed off: the pilot drives on the edges
    cfg = replace(base, sim=replace(base.sim, missing_center=(0.0, 100.0)))
    world = SimWorld(cfg)
    pilot = RacePilot(cfg.pilot, cfg.camera, cfg.car)
    race = RaceSnapshot(Mode.AUTO, 60, 60, 35)
    sources = []
    for i in range(40):
        out = pilot.decide(Frame(world.render(), i, i * 0.04), race, now=i * 0.04)
        world.send(out.command)
        for _ in range(8):
            world.step(0.005)
        sources.append(out.debug["source"])
    assert sources.count(0.0) == 0                        # no center line anywhere
    assert sum(abs(s) == 1.0 for s in sources) > 30       # steered by an edge
    assert world.score.max_offset_m < cfg.sim.lane_half_width_m


def test_race_pilot_beats_the_pd_pilot_and_stays_on_the_track() -> None:
    base = replace(AppConfig(), race=replace(AppConfig().race, straight_speed=100),
                   sim=replace(AppConfig().sim, track="oval"))
    race = run(base, duration_s=20.0)
    lane = run(replace(base, pilot=replace(base.pilot, mode="lane")), duration_s=20.0)
    assert race.score.out_of_lane_s == 0.0
    assert race.score.laps >= 3 and race.score.laps > lane.score.laps


def test_edge_fallback_through_a_rubbed_off_bend() -> None:
    base = AppConfig()
    cfg = replace(base, sim=replace(base.sim, missing_center=(2.5, 1.0)))
    r = run(cfg, duration_s=8.0, stop_on_exit=True)
    assert r.score.time_s >= 8.0 - 0.05 and r.score.out_of_lane_s == 0.0
    assert r.score.mean_speed_mps > 0.5


def test_randomized_cars_smoke() -> None:
    res = randomized(replace(AppConfig(), sim=replace(AppConfig().sim, track="oval")), 2, 3.0)
    assert len(res) == 2 and all(r.score.time_s > 0 for _, r in res)


def test_new_settings_are_checked() -> None:
    with pytest.raises(ConfigError):
        validate(replace(AppConfig(), pilot=replace(PilotConfig(), steering="fast")))
    with pytest.raises(ConfigError):
        validate(replace(AppConfig(), pilot=replace(PilotConfig(), line_polarity="grey")))
    validate(replace(AppConfig(), camera=replace(CameraConfig(), pitch_deg=0.0)))   # level camera is fine
    assert load_config("config.yaml").pilot.mode == "race"


def test_real_car_profile_drives_the_small_track() -> None:
    """config.paper.yaml (6401, black lines on paper, 3 cm level camera) in the sim on a
    track with 8-11 cm bends, and with a car three times faster than the model
    (a charged battery): the speed observer brings the speed back to the target."""
    cfg = load_config("config.paper.yaml")
    assert cfg.pilot.line_polarity == "dark" and cfg.camera.pitch_deg == 0.0
    r = run(cfg, duration_s=20.0, stop_on_exit=True)
    assert r.score.time_s >= 20.0 - 0.05 and r.score.out_of_lane_s == 0.0
    fast = run(replace(cfg, sim=replace(cfg.sim, real_speed_factor=3.0)), duration_s=20.0, stop_on_exit=True)
    assert fast.score.out_of_lane_s == 0.0
