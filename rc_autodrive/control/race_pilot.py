"""Race pilot: path from the camera, a planned speed, a model-based steering law.

Per frame:

1. Perception: the dashed center line, and the solid edge lines beside it.
   The line points go onto the floor (camera model) and become a path. With
   the center line lost but an edge in view, the path is that edge moved a
   half lane width inward, so the car keeps turning through the bend.
2. Delay: the path is seen from where the car will be when this command
   lands (``Predictor``).
3. Racing line: once the first lap has been mapped, the path is shifted
   sideways by the map's minimum-curvature offsets (F1TENTH).
4. Steering: pure pursuit with speed-scaled look-ahead, LQR with curvature
   feedforward, or MPC with curvature preview (``pilot.steering``).
5. Speed: a forward/backward speed profile over the seen path, ending at a
   speed safe for whatever lies past the view; with a map, the map's speed
   profile looks further ahead than the camera can.

The operator's two speeds become speed targets: straight_speed (as % of
car.max_speed_mps) is the top speed, turn_speed is what the car must be able
to slow to at the end of what it sees. The throttle that gives that speed
follows the battery: ``SpeedObserver`` measures how fast the car really goes
per throttle %, and the delay prediction and the map use the real speed too.
"""

from __future__ import annotations

import math

import numpy as np

from rc_autodrive.config import CameraConfig, CarConfig, PilotConfig
from rc_autodrive.control.path import LocalPath
from rc_autodrive.control.pilot import PilotOutput
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.control.speed_observer import SpeedObserver
from rc_autodrive.control.speed_profile import speed_profile
from rc_autodrive.control.steering import (Predictor, kappa_max, lqr, mpc, pure_pursuit,
                                           steering_for)
from rc_autodrive.control.track_map import TrackMap
from rc_autodrive.models import DriveCommand, Frame
from rc_autodrive.perception.lane import CenterLineDetector, LaneGeometry, to_ground

RELOCK_FRAMES = 3   # a path that jumped is trusted after this many frames in the same place


class RacePilot:
    def __init__(self, cfg: PilotConfig, cam: CameraConfig, car: CarConfig) -> None:
        self._cfg = cfg
        self._cam = cam
        self._car = car
        self._detector = CenterLineDetector(cfg, cam)
        self._pred = Predictor(cfg.latency_s)
        self._k_lim = kappa_max(car)
        self._kappa = 0.0                 # last curvature command, 1/m
        self._v = 0.0                     # last speed command, m/s
        self._last_t: float | None = None
        self._dt = 0.04
        self._last_seen: float | None = None
        self._half_width = cfg.lane_half_width_m
        self._gain = 1.0                 # real speed / model speed, per throttle %
        self._now = 0.0
        self._last_ey = 0.0              # the car's offset from the lane center last frame
        self._source = "center"
        self._pending: tuple[str, float, int] | None = None
        room = min(cfg.lane_half_width_m - cfg.raceline_margin_m, cfg.raceline_max_m)
        self.observer: SpeedObserver | None = None   # built on the first frame (needs its size)
        self.map = TrackMap(cfg, room, car.max_speed_mps, cfg.a_lat_mps2, cfg.a_acc_mps2,
                            cfg.a_dec_mps2) if cfg.map_enabled else None

    # -- perception -> path ----------------------------------------------------------
    def _floor(self, pts: np.ndarray, geo: LaneGeometry) -> np.ndarray:
        g = to_ground(pts, self._cam, geo.width, geo.height)
        return g[(g[:, 0] > 0) & (g[:, 0] <= self._cfg.max_view_m)] if len(g) else g

    def _path(self, geo: LaneGeometry) -> tuple[LocalPath | None, str]:
        """The lane center to follow, and where it came from (center / left edge / right edge).

        The dashed line is the first choice. The edges come in when it is lost,
        or when the "center line" just found jumps far from where the car was
        while an edge still continues the lane: past a rubbed-off stretch the
        tracker can pick up a dash of another part of the track.
        """
        cfg = self._cfg
        reach = cfg.pp_max_m + 0.2
        center_pts = self._floor(geo.points, geo) if geo.found else np.zeros((0, 2))
        center = LocalPath.from_floor(center_pts[:, 0], center_pts[:, 1], reach) if len(center_pts) >= 4 else None
        edges: dict[int, LocalPath | None] = {}
        for side, pts in ((1, geo.left_edge), (-1, geo.right_edge)):    # +1 = left of the car
            g = self._floor(pts, geo)
            if len(g) >= 4:
                edges[side] = LocalPath.from_floor(g[:, 0], g[:, 1], reach)
        if center is not None:
            self._learn_width(center, edges)
        px, py, yaw = self._pred.pose(self._now)

        def jump(path: LocalPath, name: str) -> float:
            e_y = path.seen_from(px, py, yaw).errors()[0]
            return abs(e_y - self._last_ey) - (0.02 if name == self._source else 0.0)

        best: tuple[float, LocalPath, str] | None = None
        if cfg.edge_fallback:
            for side, edge in edges.items():
                if edge is None:
                    continue
                # the lane center is a half width inside the edge: right of a left edge
                cand = edge.shifted(-side * self._half_width)
                name = "left edge" if side > 0 else "right edge"
                j = jump(cand, name)
                if best is None or j < best[0]:
                    best = (j, cand, name)
        ok = cfg.edge_max_jump_m
        if center is not None and (best is None or best[0] > ok or jump(center, "center") <= ok):
            return (center, "center") if jump(center, "center") <= ok or best is None else (center, "center?")
        if best is not None:
            # An edge that jumped is a candidate only: it is used once it has held still.
            return best[1], best[2] if best[0] <= ok else best[2] + "?"
        return None, "lost"

    def _learn_width(self, center: LocalPath, edges: dict[int, LocalPath | None]) -> None:
        """Half lane width from frames that show the center and an edge (floor meters)."""
        for edge in edges.values():
            if edge is None:
                continue
            x = 0.5 * (center.x[min(len(center.x) - 1, int(0.3 / center.ds))] + 0.15)
            yc = float(np.interp(x, center.x, center.y))
            ye = float(np.interp(x, edge.x, edge.y))
            w = abs(ye - yc)
            if 0.4 * self._cfg.lane_half_width_m < w < 2.0 * self._cfg.lane_half_width_m:
                self._half_width += 0.05 * (w - self._half_width)

    # -- the decision ------------------------------------------------------------------
    def decide(self, frame: Frame, race: RaceSnapshot, now: float | None = None) -> PilotOutput:
        cfg, car = self._cfg, self._car
        now = frame.arrived_at if now is None else now
        if cfg.speed_observer and self.observer is None:
            h, w = frame.image.shape[:2]
            self.observer = SpeedObserver(self._cam, (w, h), cfg.observer_near_m, cfg.observer_far_m,
                                          cfg.observer_half_m, cfg.observer_m_per_px)
        ds = None
        if self._last_t is not None:
            dt = now - self._last_t
            if 0.005 < dt < 0.5:
                self._dt += 0.2 * (dt - self._dt)
            ds, dpsi = self._pred.travelled(self._last_t, now)   # real meters (gain applied)
            if self.map is not None:
                self.map.update(ds, dpsi)
        if self.observer is not None:
            straight = abs(self._kappa) < cfg.observer_max_kappa
            model_ds = ds / self._gain if ds is not None and straight else None
            self._gain = self.observer.update(frame.image, model_ds)
        self._last_t = now
        self._now = now

        v_top = car.max_speed_mps * race.straight_speed / 100.0
        v_safe = car.max_speed_mps * race.turn_speed / 100.0
        geo = self._detector.detect(frame.image, cfg.pp_max_m)
        path, source = self._path(geo)
        debug: dict[str, float] = {"slope": 0.0, "error": 0.0}

        if path is None:
            return self._lost(now, race, debug, geo)

        px, py, yaw = self._pred.pose(now)
        if source.endswith("?"):
            # a path that jumped from where the car was: trusted only after it holds still
            self._trust(source, path.seen_from(px, py, yaw).errors()[0])
            if self._source != source.rstrip("?"):
                return self._lost(now, race, debug, geo)
            source = source.rstrip("?")
        if self.map is not None and self.map.ready and cfg.raceline and source == "center":
            i0 = path.seen_from(px, py, yaw).nearest_index()
            rel = (np.arange(len(path.x)) - i0) * path.ds
            path = path.shifted(self.map.ahead("offset", rel))
        seen = path.seen_from(px, py, yaw)
        e_y, e_psi, i0 = seen.errors()
        self._trust(source, e_y)
        self._last_seen = now

        if cfg.steering == "lqr":
            kappa = lqr(seen, max(self._v, 0.05), self._dt, cfg)
        elif cfg.steering == "mpc":
            kappa = mpc(seen, max(self._v, 0.05), self._dt, cfg, self._k_lim, self._kappa)
        else:
            kappa = pure_pursuit(seen, max(self._v, 0.05), cfg)
        kappa = float(np.clip(kappa, -self._k_lim, self._k_lim))

        v = self._plan_speed(seen.ahead(i0), v_top, v_safe)
        debug.update(slope=kappa, error=e_y, speed_gain=self._gain, heading_err=e_psi, half_width=self._half_width,
                     map_s=self.map.s if self.map and self.map.map else -1.0,
                     map_conf=self.map.confidence if self.map else 0.0)
        return self._out(now, kappa, v, True, debug, geo, source)

    def _lost(self, now: float, race: RaceSnapshot, debug: dict[str, float],
              geo: LaneGeometry) -> PilotOutput:
        """No path to trust: keep the last turn, slowly (the lane did not vanish, it is
        still round the bend), and stop after ``lost_stop_s`` (FR-13)."""
        v_safe = self._car.max_speed_mps * race.turn_speed / 100.0
        if self._last_seen is None or now - self._last_seen > self._cfg.lost_stop_s:
            kappa, v = 0.0, 0.0
        else:
            kappa, v = self._kappa, min(self._v, v_safe)
        return self._out(now, kappa, v, False, debug, geo, "lost")

    def _trust(self, source: str, e_y: float) -> None:
        """Where the car is in the lane (``_last_ey``), from paths that agree with it.

        A path that jumps away is not trusted at once; if it stays put for
        ``RELOCK_FRAMES`` frames it is the real lane after all (the car did
        move, or the old reference was wrong) and becomes the reference.
        """
        name = source.rstrip("?")
        if abs(e_y - self._last_ey) < self._cfg.edge_max_jump_m and not source.endswith("?"):
            self._last_ey, self._source, self._pending = e_y, name, None
            return
        if self._pending is not None and self._pending[0] == name and abs(self._pending[1] - e_y) < 0.03:
            self._pending = (name, e_y, self._pending[2] + 1)
        else:
            self._pending = (name, e_y, 1)
        if self._pending[2] >= RELOCK_FRAMES:
            self._last_ey, self._source, self._pending = e_y, name, None

    def _plan_speed(self, ahead: LocalPath, v_top: float, v_safe: float) -> float:
        cfg = self._cfg
        kap = ahead.kappa
        n_seen = max(2, min(len(kap), int(ahead.seen_m / ahead.ds)))
        kap = kap[:n_seen]
        v_end = v_safe
        if self.map is not None and self.map.ready:
            # The map knows what comes after the view: plan over it too.
            horizon = np.arange(n_seen, n_seen + int(cfg.map_horizon_m / ahead.ds)) * ahead.ds
            kap = np.concatenate([kap, self.map.ahead("kappa_line", horizon)])
            v_end = None
        prof = speed_profile(kap, ahead.ds, v_top, cfg.a_lat_mps2, cfg.a_acc_mps2, cfg.a_dec_mps2,
                             v_end=v_end)
        v = float(prof[0])
        v = min(v, self._v + cfg.a_acc_mps2 * self._dt) if self._v > 0 else min(v, v_safe)
        return max(0.0, v)

    def _out(self, now: float, kappa: float, v: float, found: bool, debug: dict[str, float],
             geo: LaneGeometry, source: str) -> PilotOutput:
        self._kappa, self._v = kappa, v
        self._pred.record(now, kappa, v)                 # v is the real speed the car is asked for
        steering = steering_for(kappa, self._car)
        speed = min(100.0, 100.0 * v / (self._gain * self._car.max_speed_mps))
        debug = dict(debug, source={"center": 0.0, "center?": 0.5, "left edge": 1.0,
                                    "right edge": -1.0}.get(source, 9.0),
                     v_mps=v)
        return PilotOutput(DriveCommand(steering, speed), found, debug, geo)
