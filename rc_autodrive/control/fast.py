"""Milestone 13: a fast non-stop lap on the recorded board map.

The stop-and-go pilot looks, then moves; here the car keeps rolling. The camera's
picture is ~0.37 s old when it arrives and a command needs ~0.27 s to reach the wheels,
so the pilot never steers by what it sees now. It keeps its own estimate of where the
car is on the map:

* between pictures it drives the car model forward with the commands it has sent
  (each one acting a command delay after it was sent),
* every few pictures it finds the middle line in view and lays it onto the map's middle
  line, which says where the car was when that picture was taken; the estimate is moved
  by the difference (the moves made since then stay as they were),
* it steers for where the car will be when the command lands: pure pursuit, from that
  predicted pose, to a point ahead on a driving line that cuts the board's corners.

When the picture and the map stop agreeing (no middle line for a while, or a fix far
larger than the model can drift) it stops and hands over to the stop-and-go pilot for
the rest of the run.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from rc_autodrive.config import AppConfig
from rc_autodrive.control.pilot import PilotOutput
from rc_autodrive.control.primitives import CarModel
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.control.stepper import Phase, StopAndGoPilot, ViewState
from rc_autodrive.models import DriveCommand, Frame, Mode
from rc_autodrive.perception.birdseye import view_for
from rc_autodrive.perception.candidates import find_candidates
from rc_autodrive.perception.classify import LaneFinder, Level
from rc_autodrive.world.mapping import (BoardMap, _turn_of, apply, compose, make_view, match,
                                        relative)

FloatArray = np.ndarray


# -- the driving line on the whole map --------------------------------------------------
def _resample_closed(p: FloatArray, n: int) -> FloatArray:
    loop = np.vstack([p, p[:1]])
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(loop, axis=0).T))]
    q = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.stack([np.interp(q, s, loop[:, i]) for i in range(2)], 1)


def racing_line(middle: FloatArray, half_width: FloatArray, margin: float,
                room: FloatArray | None = None, edge_margin: float = 0.05,
                passes: tuple[tuple[float, int], ...] = ((0.05, 6000), (0.02, 4000))) -> FloatArray:
    """A closed line through the lane that bends as gently as it can: it cuts every
    corner like a driver would, and keeps its turns as wide as the room allows, which the
    car's turning limit needs.

    The room: the lane (``half_width - margin`` either side of the middle), and where
    ``room`` says the board goes on past the lane (left, right of the middle), up to
    ``edge_margin`` from the board's edge. Some corners of the board are tighter than the
    car can turn inside the lane.

    How: the line is smoothed (each point pulled toward a fourth-order average of its
    neighbours, which straightens bends without shrinking the loop), kept evenly spaced,
    and pushed back inside the room after every step; first coarse, then finer."""
    t = np.roll(middle, -2, 0) - np.roll(middle, 2, 0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    lane = np.maximum(half_width - margin, 0.003)
    if room is None:
        room = np.stack([half_width, half_width], 1)
    hi = np.maximum(lane, room[:, 0] - edge_margin)          # to the left
    lo = -np.maximum(lane, room[:, 1] - edge_margin)         # to the right
    sub = max(1, len(middle) // 400)                         # nearest-point search grid
    ref = middle[::sub]
    total = float(np.hypot(*np.diff(np.vstack([middle, middle[:1]]), axis=0).T).sum())
    p = middle.copy()
    for ds, iters in passes:
        n = max(int(total / ds), 12)
        p = _resample_closed(p, n)
        for it in range(iters):
            four = (np.roll(p, 2, 0) - 4 * np.roll(p, 1, 0) + 6 * p
                    - 4 * np.roll(p, -1, 0) + np.roll(p, -2, 0))
            p = p - 0.05 * four
            if it % 10 == 0:
                p = _resample_closed(p, n)
            d2 = (p[:, None, 0] - ref[None, :, 0]) ** 2 + (p[:, None, 1] - ref[None, :, 1]) ** 2
            i = np.argmin(d2, 1) * sub
            off = ((p - middle[i]) * nrm[i]).sum(1)
            p = p + (np.clip(off, lo[i], hi[i]) - off)[:, None] * nrm[i]
    # back to the map's spacing, starting where the middle starts
    seg = np.hypot(*np.diff(np.vstack([middle, middle[:1]]), axis=0).T)
    out = _resample_closed(p, len(middle))
    j = int(np.argmin(np.hypot(*(out - middle[0]).T)))
    return np.roll(out, -j, 0)


def curvature(line: FloatArray, span: int = 6) -> FloatArray:
    """Curvature of a closed line, from points ``span`` apart (smooths out small wiggles)."""
    a, b, c = np.roll(line, span, 0), line, np.roll(line, -span, 0)
    ab, bc, ca = b - a, c - b, a - c
    cross = ab[:, 0] * bc[:, 1] - ab[:, 1] * bc[:, 0]
    den = np.linalg.norm(ab, axis=1) * np.linalg.norm(bc, axis=1) * np.linalg.norm(ca, axis=1)
    return 2.0 * cross / np.maximum(den, 1e-12)


# -- localization against the map ---------------------------------------------------------
def fit_to_map(obs: FloatArray, line: FloatArray, prior_sig: tuple[float, float, float],
               iters: int = 8) -> tuple[FloatArray, float]:
    """Small rigid correction (a pose acting on start-frame points) that lays the observed
    middle points ``obs`` onto the map's middle ``line`` (point-to-line), held near zero
    by ``prior_sig`` where the line says little (along a straight). Returns (pose, rms)."""
    from rc_autodrive.perception.classify import _dist_to_polyline
    seg_a, seg_b = line[:-1], line[1:]
    sv = seg_b - seg_a
    sl2 = np.maximum((sv ** 2).sum(1), 1e-12)
    pose = np.zeros(3)
    for _ in range(iters):
        p = apply(pose, obs)
        tt = np.clip(((p[:, None, :] - seg_a[None]) * sv[None]).sum(-1) / sl2[None], 0.0, 1.0)
        foot = seg_a[None] + tt[..., None] * sv[None]
        dd = np.hypot(*(p[:, None, :] - foot).transpose(2, 0, 1))
        j = np.argmin(dd, 1)
        f = foot[np.arange(len(p)), j]
        nrm = np.stack([-sv[j, 1], sv[j, 0]], 1) / np.sqrt(sl2[j])[:, None]
        pm = p.mean(0)
        q = p - pm
        jac = np.stack([nrm[:, 0], nrm[:, 1], nrm[:, 0] * -q[:, 1] + nrm[:, 1] * q[:, 0]], 1)
        res = (nrm * (p - f)).sum(1)
        sig_pt = 0.003
        # the prior on the total correction, in the same (centroid) parameters
        cur = np.array([pose[0], pose[1], pose[2]])
        a = np.vstack([jac / sig_pt, np.diag(1.0 / np.array(prior_sig))])
        b = np.concatenate([-res / sig_pt, -cur / np.array(prior_sig)])
        dx = np.linalg.lstsq(a, b, rcond=None)[0]
        c, s = math.cos(dx[2]), math.sin(dx[2])
        step = np.array([pm[0] + dx[0] - (c * pm[0] - s * pm[1]), pm[1] + dx[1] - (s * pm[0] + c * pm[1]), dx[2]])
        pose = compose(step, pose)
        if np.abs(dx).max() < 1e-6:
            break
    rms = float(np.sqrt(np.mean(_dist_to_polyline(apply(pose, obs), line) ** 2)))
    return pose, rms


@dataclass
class FastStats:
    fixes: int = 0
    rejected: int = 0
    vo: int = 0
    last_fix_cm: float = 0.0
    fallback: str = ""
    history: list[tuple[float, float, float, float]] = field(default_factory=list)


class FastPilot:
    def __init__(self, cfg: AppConfig, board_map: BoardMap,
                 clock: Callable[[], float] = time.monotonic,
                 start_pose: FloatArray | None = None) -> None:
        self.cfg = cfg
        self.fc = cfg.fast
        self.map = board_map
        self._clock = clock
        self.car = CarModel(cfg.simcar)
        self.line = racing_line(board_map.middle, board_map.half_width, self.fc.margin_m,
                                room=board_map.room_or_lane(self.fc.unseen_extra_m), edge_margin=self.fc.edge_margin_m)
        self.kappa = curvature(self.line)
        mid = board_map.middle
        t = np.roll(mid, -3, 0) - np.roll(mid, 3, 0)
        self._mid_t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        self._s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(self.line, axis=0).T))]
        self.pose = np.zeros(3) if start_pose is None else np.asarray(start_pose, float)
        self.v = 0.0
        self.rolling = False
        self._t: float | None = None
        self._hist: list[tuple[float, FloatArray]] = []
        self._cmds: list[tuple[float, DriveCommand]] = []
        self._n = 0
        self._last_fix_t: float | None = None
        self.stats = FastStats()
        self.steer_gain = 1.0               # learned: how much harder the car turns than the model
        self._turn_meas = 0.0
        self._turn_model = 0.0
        self.speed_gain = 1.0               # learned: how much faster the car is than the model
        self._odo = 0.0                     # model distance driven (for the gain)
        self._odo_fix: float | None = None
        self._vo_prev = None
        self._rej_run = 0
        self._gate_miss = 0
        self.view = ViewState(phase=Phase.GO)
        self.fallback: StopAndGoPilot | None = None
        self.finished = False
        self.stop_reason = ""
        self.banner = ""

    # -- the car model ------------------------------------------------------------------
    def _cmd_at(self, t: float) -> DriveCommand:
        cmd = DriveCommand.neutral()
        for tc, c in self._cmds:
            if tc <= t:
                cmd = c
            else:
                break
        return cmd

    def _advance(self, pose: FloatArray, v: float, rolling: bool, t0: float, t1: float,
                 extra: list[tuple[float, DriveCommand]] | None = None
                 ) -> tuple[FloatArray, float, bool]:
        """Drive the model from t0 to t1 (each command acts a command delay after sending)."""
        sc = self.cfg.simcar
        delay = sc.command_delay_s
        cmds = self._cmds + (extra or [])
        t = t0
        pose = pose.copy()
        while t < t1 - 1e-9:
            dt = min(0.01, t1 - t)
            cmd = DriveCommand.neutral()
            for tc, c in cmds:
                if tc + delay <= t:
                    cmd = c
            thr = cmd.speed
            drive = thr >= sc.keep_rolling_pct and (rolling or thr >= sc.breakaway_pct)
            if drive:
                rolling = True
                v += (self.car.speed(thr) * self.speed_gain - v) * min(1.0, dt / sc.speed_tau_s)
            else:
                v = max(0.0, v - sc.coast_decel_mps2 * dt)
                if v == 0.0:
                    rolling = False
            pull = self.car.pull_curvature
            k = (self.car.curvature_of(cmd.steering) - pull) * self.steer_gain + pull
            h = pose[2] + 0.5 * v * k * dt
            pose = np.array([pose[0] + v * math.cos(h) * dt, pose[1] + v * math.sin(h) * dt,
                             pose[2] + v * k * dt])
            t += dt
        return pose, v, rolling

    def _pose_at(self, t: float) -> FloatArray | None:
        h = self._hist
        if not h or t < h[0][0]:
            return None
        for (ta, pa), (tb, pb) in zip(h, h[1:]):
            if ta <= t <= tb:
                f = (t - ta) / max(tb - ta, 1e-9)
                d = relative(pa, pb)
                return compose(pa, d * f)
        return h[-1][1]

    def _nearest_mid(self, xy: FloatArray) -> int:
        mid = self.map.middle
        return int(np.argmin(np.hypot(mid[:, 0] - xy[0], mid[:, 1] - xy[1])))

    # -- the map ------------------------------------------------------------------------
    def _nearest(self, xy: FloatArray) -> int:
        return int(np.argmin(np.hypot(self.line[:, 0] - xy[0], self.line[:, 1] - xy[1])))

    def _local_map(self, xy: FloatArray, back: float = 0.15, ahead: float = 0.45) -> FloatArray:
        mid = self.map.middle
        i = int(np.argmin(np.hypot(mid[:, 0] - xy[0], mid[:, 1] - xy[1])))
        step = max(float(np.median(np.hypot(*np.diff(mid, axis=0).T))), 1e-4)
        idx = (i + np.arange(-int(back / step), int(ahead / step))) % len(mid)
        return mid[idx]

    # -- one frame ------------------------------------------------------------------------
    def decide(self, frame: Frame, race: RaceSnapshot) -> PilotOutput:
        if self.fallback is not None:
            out = self.fallback.decide(frame, race)
            self.view = self.fallback.view
            self.view.banner = "fast run stopped: " + self.stats.fallback
            self.finished = self.fallback.finished
            return out
        now = self._clock()
        if race.mode is not Mode.AUTO:
            self._t = now
            self._hist = [(now, self.pose.copy())]
            return PilotOutput(DriveCommand.neutral(), line_found=False)
        if self._t is None:
            self._t = now
            self._hist = [(now, self.pose.copy())]
        before = self.pose.copy()
        self.pose, self.v, self.rolling = self._advance(self.pose, self.v, self.rolling, self._t, now)
        self._odo += float(np.hypot(*(self.pose[:2] - before[:2])))
        self._t = now
        self._hist.append((now, self.pose.copy()))
        self._hist = [h for h in self._hist if h[0] >= now - 2.0]
        self._n += 1
        if self._n % self.fc.perceive_every == 0:
            self._localize(frame, now)
        if self._last_fix_t is None:
            self._last_fix_t = now
        if now - self._last_fix_t > self.fc.lost_s:
            return self._fall_back(frame, race, f"no middle line for {now - self._last_fix_t:.1f} s")
        cmd = self._control(now)
        self._cmds.append((now, cmd))
        self._cmds = [c for c in self._cmds if c[0] >= now - 3.0]
        self.view.command = cmd
        self.view.banner = f"fast run  {self.v:.2f} m/s  fixes {self.stats.fixes}  last fix {self.stats.last_fix_cm:.1f} cm"
        return PilotOutput(cmd, line_found=True,
                           debug={"v": self.v, "fixes": float(self.stats.fixes)})

    def _localize(self, frame: Frame, now: float) -> None:
        img = frame.full_image
        eye = view_for(self.cfg.camera, img)
        cand = find_candidates(eye, img)
        t_c = now - self.cfg.simcar.video_delay_s
        pose_c = self._pose_at(t_c)
        if pose_c is not None:
            self._odometry(eye, cand, t_c, pose_c)
            pose_c = self._pose_at(t_c)
        self.view.cand = cand
        if pose_c is None:
            return
        local = self._local_map(pose_c[:2])
        # quick way: the line pixels lying where the map says the middle is
        got = self._gated(eye, cand, pose_c, local) if self._rej_run < 3 and self._gate_miss < 3 else None
        if got is None:
            # the full search for the middle line (slower)
            self._gate_miss = 0
            est = LaneFinder(eye, self.cfg.lane).find(cand)
            self.view.est = est
            if est is None or est.level < Level.MIDDLE_ONLY:
                return
            sl = np.r_[0.0, np.cumsum(np.hypot(*np.diff(est.middle, axis=0).T))]
            near = est.middle[sl <= self.fc.fix_len_m]
            if len(near) < 5:
                return
            obs = apply(pose_c, near)
            turn_obs = _turn_of(obs)
        else:
            obs, turn_obs = got
            self.view.est = None
        fix, rms = fit_to_map(obs, local, (self.fc.prior_along_m, self.fc.prior_side_m,
                                           math.radians(self.fc.prior_deg)))
        true_c = compose(fix, pose_c)
        along_seen = turn_obs >= math.radians(self.fc.along_turn_deg)
        jump = float(np.hypot(*(true_c[:2] - pose_c[:2])))
        turn = abs(math.degrees(fix[2]))
        # one wild fix is ignored; when good matches keep asking for the same big
        # correction, the estimate is what is off: allow more, step by step
        widen = 1.0 + min(self._rej_run, 6) / 3.0
        if rms > self.fc.fix_rms_m or jump > self.fc.fix_max_m * widen or turn > self.fc.fix_max_deg * widen:
            self.stats.rejected += 1
            self._rej_run += 1 if rms <= self.fc.fix_rms_m else 0
            return
        self._rej_run = 0
        if along_seen:
            # learn the speed: the along-track part of this fix over the distance driven
            # since the last such fix
            i = self._nearest_mid(pose_c[:2])
            a = float((true_c[:2] - pose_c[:2]) @ self._mid_t[i])
            if self._odo_fix is not None:
                dist = self._odo - self._odo_fix
                if dist > 0.15:
                    ratio = float(np.clip(1.0 + a / dist, 0.7, 1.4))
                    self.speed_gain = float(np.clip(self.speed_gain * ratio ** self.fc.speed_learn,
                                                    0.6, 1.6))
            self._odo_fix = self._odo
        else:
            # a straight piece of line says nothing about how far along it the car is
            # (small wiggles of the map would pretend it does): keep the sideways and
            # heading part of the fix only
            i = self._nearest_mid(pose_c[:2])
            t = self._mid_t[i]
            d = true_c[:2] - pose_c[:2]
            true_c = true_c.copy()
            true_c[:2] -= t * float(d @ t)
            fix = compose(true_c, relative(pose_c, np.zeros(3)))
        jump = float(np.hypot(*(true_c[:2] - pose_c[:2])))
        if rms > self.fc.fix_rms_m or jump > self.fc.fix_max_m * widen:
            self.stats.rejected += 1
            return
        # move the estimate by the fix found for the picture's moment, at a gain
        moved = compose(true_c, relative(pose_c, self.pose))
        g = self.fc.fix_gain
        d = relative(self.pose, moved)
        self.pose = compose(self.pose, d * g)
        self._hist = [(t, compose(p, relative(p, compose(fix, p)) * g)) for t, p in self._hist]
        self._last_fix_t = now
        self.stats.fixes += 1
        self.stats.last_fix_cm = jump * 100

    def _gated(self, eye, cand, pose_c: FloatArray, local: FloatArray
               ) -> tuple[FloatArray, float] | None:
        """Line pixels (start frame) within a gate of the map's middle as the estimate
        places it, and how much the map's middle turns over them. None if too few."""
        fc = self.fc
        rr, cc = np.nonzero(cand.lines & cand.board)
        if len(rr) < 30:
            self._gate_miss += 1
            return None
        xy = eye.to_car(np.stack([rr, cc], 1).astype(np.float64))
        xy = xy[xy[:, 0] <= eye.x_near + fc.fix_len_m + 0.05]
        if len(xy) > 600:
            xy = xy[np.random.default_rng(self._n).choice(len(xy), 600, replace=False)]
        world = apply(pose_c, xy)
        d2 = (world[:, None, 0] - local[None, :, 0]) ** 2 + (world[:, None, 1] - local[None, :, 1]) ** 2
        j = np.argmin(d2, 1)
        keep = np.sqrt(d2[np.arange(len(world)), j]) < fc.gate_m
        if keep.sum() < 30:
            self._gate_miss += 1
            return None
        jj = j[keep]
        lo, hi = int(jj.min()), int(jj.max())
        span = float(np.hypot(*(local[hi] - local[lo])))
        if span < 0.05:
            self._gate_miss += 1
            return None
        tl = local[lo + 1:hi + 1] - local[lo:hi]
        h = np.unwrap(np.arctan2(tl[:, 1], tl[:, 0]))
        self._gate_miss = 0
        return world[keep], float(np.ptp(h)) if len(h) > 1 else 0.0

    def _odometry(self, eye, cand, t_c: float, pose_c: FloatArray) -> None:
        """How far the car moved since the last picture, from the dashes: the line pixels
        of the two pictures laid over each other. Corrects the distance driven, and
        teaches the model the car's real speed."""
        view = make_view(eye, cand, keep=600)
        prev, self._vo_prev = self._vo_prev, (view, t_c)
        if prev is None or len(view.cloud) < 50:
            return
        pview, pt = prev
        p_prev = self._pose_at(pt)
        if p_prev is None:
            return
        model = relative(p_prev, pose_c)
        if model[0] < 0.004:
            return
        rel, rms, ov, seen_x = match(eye, pview, view, model,
                                     span=(0.015, 0.004, math.radians(2.0)),
                                     prior=(0.03, 0.01, math.radians(5.0)), coarse=(11, 3, 5))
        if rms > 0.0025 or ov < 0.4:
            return
        # the steering: heading change seen against the model's, summed over turns
        if abs(model[2]) > math.radians(0.5):
            self._turn_meas += float(rel[2]) * math.copysign(1.0, model[2])
            self._turn_model += abs(float(model[2]))
            if self._turn_model > math.radians(20):
                ratio = float(np.clip(self._turn_meas / self._turn_model, 0.6, 1.6))
                self.steer_gain = float(np.clip(self.steer_gain * ratio ** self.fc.steer_learn, 0.5, 1.8))
                self._turn_meas = self._turn_model = 0.0
        if not seen_x:
            return
        diff = float(np.clip(rel[0] - model[0], -0.02, 0.02))
        ratio = float(np.clip(rel[0] / model[0], 0.5, 2.0))
        self.speed_gain = float(np.clip(self.speed_gain * ratio ** self.fc.vo_learn, 0.5, 2.0))
        self.stats.vo += 1
        # shift the estimate along the car's heading by what the model missed
        g = self.fc.vo_gain
        step = np.array([diff * g, 0.0, 0.0])
        self.pose = compose(self.pose, step)
        self._hist = [(t, compose(p, step) if t >= t_c else p) for t, p in self._hist]

    def _control(self, now: float) -> DriveCommand:
        fc = self.fc
        # where the car will be when this command lands
        lead = self.cfg.simcar.command_delay_s
        pred, v_pred, _ = self._advance(self.pose, self.v, self.rolling, now, now + lead)
        i = self._nearest(pred[:2])
        look = fc.lookahead_m + fc.lookahead_s * v_pred
        n = len(self.line)
        s_i = self._s[i]
        total = self._s[-1] + float(np.hypot(*(self.line[0] - self.line[-1])))
        j = i
        while True:
            j = (j + 1) % n
            ds = (self._s[j] - s_i) % total
            if ds >= look or j == i:
                break
        tgt = apply(np.array([0.0, 0.0, 0.0]), self.line[j:j + 1])[0]
        loc = relative(pred, np.array([tgt[0], tgt[1], 0.0]))[:2]
        d2 = max(loc[0] ** 2 + loc[1] ** 2, 1e-6)
        g = self.steer_gain
        pull = self.car.pull_curvature
        k = float(np.clip(2.0 * loc[1] / d2, pull - (self.car.max_right + pull) * g,
                          pull + (self.car.max_left - pull) * g))
        self.view.target = (float(loc[0]), float(loc[1]))
        # slower where the line ahead bends hard
        # (from a little behind: the estimate may run ahead of the car)
        per = max(total / n, 1e-4)
        ahead = (i + np.arange(-int(0.10 / per), int(fc.slow_ahead_m / per))) % n
        bend = float(np.abs(self.kappa[ahead]).max()) if len(ahead) else 0.0
        turning = abs(k) > fc.corner_kappa
        v_target = fc.speed_corner_mps if bend > fc.corner_kappa or turning else fc.speed_straight_mps
        thr = self.car.throttle_for_speed(v_target / self.speed_gain)
        if not self.rolling and thr < self.cfg.simcar.breakaway_pct:
            thr = self.car.go_throttle
        pull = self.car.pull_curvature
        return DriveCommand(self.car.steering_for((k - pull) / self.steer_gain + pull), thr)

    def _fall_back(self, frame: Frame, race: RaceSnapshot, why: str) -> PilotOutput:
        self.stats.fallback = why
        self.fallback = StopAndGoPilot(self.cfg, clock=self._clock)
        return PilotOutput(DriveCommand.neutral(), line_found=False)
