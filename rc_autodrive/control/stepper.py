"""Stop-and-go pilot (milestone 10): the one pilot of the center-line redesign.

One cycle per stop::

    SETTLE   throttle 0; wait out the delay, then until the picture is still
    CAPTURE  a few still frames -> lane per frame -> fused lane and confidence
    PLAN     a short move toward the middle line (length by confidence)
    STEER    wheel set with throttle 0, so the servo is there before the car rolls
    GO       throttle on for the move's hold time, then 0 (coasting is planned in)

The car never moves on a frame taken while it was moving, and with no clear lane
the cycle ends in a safe stop instead of a guess.

Steering target: a point on the middle line about one step plus a bit ahead; the
arc through it (pure pursuit) cuts the board's tight corners (middle-line radius
3-8 cm, the car's own 15-19 cm) inside the lane, the way a driver would.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Callable

import numpy as np

from rc_autodrive.config import AppConfig
from rc_autodrive.control.pilot import PilotOutput
from rc_autodrive.control.primitives import CarModel, Move
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.models import DriveCommand, Frame, Mode, STEERING_STRAIGHT
from rc_autodrive.perception.birdseye import view_for
from rc_autodrive.perception.candidates import Candidates, find_candidates
from rc_autodrive.perception.classify import LaneEstimate, LaneFinder, Level
from rc_autodrive.perception.fuse import Fused, fuse, stillness


class Phase(str, Enum):
    SETTLE = "settle"
    CAPTURE = "capture"
    PLAN = "plan"
    STEER = "steer"
    GO = "go"
    STOPPED = "safe stop"


PHASES = (Phase.SETTLE, Phase.CAPTURE, Phase.PLAN, Phase.STEER, Phase.GO)


@dataclass
class StopRecord:
    index: int
    t: float
    level: Level
    reasons: list[str]
    offset_m: float | None
    heading_deg: float | None
    w: float | None
    move: Move | None
    target: tuple[float, float] | None
    cycle_s: float = 0.0


@dataclass
class ViewState:
    """What the driver view draws (copied out each frame, read by the UI thread)."""
    phase: Phase = Phase.SETTLE
    phase_t: float = 0.0
    cand: Candidates | None = None
    est: LaneEstimate | None = None
    fused: Fused | None = None
    target: tuple[float, float] | None = None
    move: Move | None = None
    path: np.ndarray | None = None
    line: np.ndarray | None = None
    stops: list[StopRecord] = field(default_factory=list)
    command: DriveCommand = DriveCommand.neutral()
    banner: str = ""


class StopAndGoPilot:
    def __init__(self, cfg: AppConfig, clock: Callable[[], float] = time.monotonic,
                 on_stop: Callable[[StopRecord, Fused, Frame], None] | None = None) -> None:
        self.cfg = cfg
        self.st = cfg.stepper
        self.car = CarModel(cfg.simcar)
        self._clock = clock
        self.on_stop = on_stop
        self.phase = Phase.SETTLE
        self._t_phase = clock()
        self._prev_img = None
        self._t_last: float | None = None
        self._frame_dt = 0.04                    # time between frames, learned
        self.last_driven: Move | None = None     # the last move as driven (its real hold)
        self._still = 0
        self._ests: list[LaneEstimate | None] = []
        self._cands: list[Candidates] = []
        self._move: Move | None = None
        self._recaptures = 0
        self._weak = 0
        self._mem: np.ndarray | None = None      # middle line used at the last stop (its car frame)
        self._mem_move: Move | None = None
        self._mem_age = 0
        self._pred: np.ndarray | None = None     # that line moved into this stop's car frame
        self._eye = None                         # the bird's-eye grid of the captured frames
        self.stops: list[StopRecord] = []
        self.view = ViewState()
        self.stop_reason = ""
        self.finished = False
        self._t_cycle = clock()

    # ------------------------------------------------------------------------------
    def _enter(self, phase: Phase) -> None:
        self.phase = phase
        self._t_phase = self._clock()

    def reset(self) -> None:
        self._enter(Phase.SETTLE)
        self._still = 0
        self._ests, self._cands = [], []

    @property
    def settle_s(self) -> float:
        """Wait after throttle 0 before trusting a frame: the command delay, the coasting,
        and the video delay."""
        c = self.cfg.simcar
        v = self.car.speed(self.car.go_throttle)
        return c.command_delay_s + v / c.coast_decel_mps2 + c.video_delay_s + 0.05

    def decide(self, frame: Frame, race: RaceSnapshot) -> PilotOutput:
        if race.mode is not Mode.AUTO:
            if self.phase is not Phase.SETTLE:
                self.reset()
            self._prev_img = frame.image
            return self._out(DriveCommand.neutral(), frame)
        now = self._clock()
        if self._t_last is not None and 0.0 < now - self._t_last < 0.5:
            self._frame_dt += 0.1 * (now - self._t_last - self._frame_dt)
        self._t_last = now
        dt = now - self._t_phase
        img = frame.full_image
        cmd = DriveCommand.neutral()
        if self.phase is Phase.STOPPED:
            cmd = DriveCommand.neutral()
        elif self.phase is Phase.SETTLE:
            moved = stillness(self._prev_img, frame.image) if self._prev_img is not None else 99.0
            self._still = self._still + 1 if moved < self.st.still_diff else 0
            steer = self._move.steering if self._move is not None and dt < 0.5 else STEERING_STRAIGHT
            cmd = DriveCommand(steer, 0.0)
            if dt >= self.settle_s and self._still >= self.st.still_frames:
                self._ests, self._cands = [], []
                self._pred = self._predicted()
                self._enter(Phase.CAPTURE)
        if self.phase is Phase.CAPTURE:
            eye = view_for(self.cfg.camera, img)
            self._eye = eye
            cand = find_candidates(eye, img)
            est = LaneFinder(eye, self.cfg.lane).find(cand, self._pred)
            self._cands.append(cand)
            self._ests.append(est)
            self.view.cand, self.view.est = cand, est
            if len(self._ests) >= self.st.capture_frames:
                # plan on the next frame: one frame doing both the last look and the
                # plan took 400-600 ms on the real car (runs 2026-12-19)
                self._enter(Phase.PLAN)
        elif self.phase is Phase.PLAN:
            cmd = self._plan(frame)
        elif self.phase is Phase.STEER:
            assert self._move is not None
            cmd = DriveCommand(self._move.steering, 0.0)
            if dt >= self.st.presteer_s:
                self._enter(Phase.GO)
                cmd = DriveCommand(self._move.steering, self._move.throttle)
        elif self.phase is Phase.GO:
            assert self._move is not None
            # frames come every 40 ms: stop on the frame nearest the planned time
            if dt + 0.5 * self._frame_dt < self._move.hold_s:
                cmd = DriveCommand(self._move.steering, self._move.throttle)
            else:
                cmd = DriveCommand(self._move.steering, 0.0)
                self.last_driven = replace(self._move, hold_s=dt, distance_m=self.car.distance_for(
                    dt, self._move.throttle))
                self._still = 0
                self._enter(Phase.SETTLE)
        self._prev_img = frame.image
        return self._out(cmd, frame)

    # ------------------------------------------------------------------------------
    def _plan(self, frame: Frame) -> DriveCommand:
        f = fuse(self._ests, self._cands, self.cfg.lane, self.st)
        now = self._clock()
        rec = StopRecord(len(self.stops), now, f.level, list(f.reasons),
                         f.est.offset_m if f.est else None,
                         math.degrees(f.est.heading_err_rad) if f.est else None,
                         f.est.w if f.est else None, None, None, now - self._t_cycle)
        self._t_cycle = now
        self.view.fused = f
        move, target = None, None
        path, level = self._choose_path(f, rec)
        rec.level = level
        if path is not None and level >= Level.MEMORY:
            step = self.st.step_max_m if level == Level.FULL else self.st.step_short_m
            if level == Level.MEMORY:
                step = min(step, self.st.creep_m * 2)
            step = self._corner_step(path, step)
            if f.est is not None and f.est.end_in_view and _length(path) < step + 0.20:
                # the line stops in plain view: a corner may hide in the gap
                step = min(step, self.st.creep_m)
                rec.reasons.append("line ends ahead: short step")
            w = f.est.w if f.est is not None else self.cfg.lane.half_width_m
            mid = _continue_bend(path, self.st.bend_extend_m)
            line = driving_line(mid, w, self.st.lane_margin_m, inside=self.st.corner_inside_m,
                                bend_kappa=self.st.bend_kappa, bend_reach=self.st.bend_reach_m)
            if self.st.corner_inside_m > 0 and not self._on_board(line):
                # past the inner line is only allowed where the board goes on (the inside
                # of an S-bend's left turn is the board edge)
                line = driving_line(mid, w, self.st.lane_margin_m)
                rec.reasons.append("inside of the bend is off the board")
            self.view.line = line
            move, target = self._move_toward(line, step)
            self._recaptures = self._weak = 0
        elif level == Level.WEAK and path is not None and self._weak < self.st.max_creeps:
            self._weak += 1
            move, target = self._move_toward(path, self.st.creep_m)
            rec.reasons.append(f"weak: creep {self._weak}/{self.st.max_creeps}")
        else:
            self._recaptures += 1
            if self._recaptures > self.st.max_recaptures:
                self.stop_reason = "; ".join(f.reasons) or "no lane"
                rec.reasons.append("SAFE STOP: " + self.stop_reason)
                self.finished = True
                self._enter(Phase.STOPPED)
                self.stops.append(rec)
                self.view.stops = self.stops[-30:]
                if self.on_stop:
                    self.on_stop(rec, f, frame)
                return DriveCommand.neutral()
            rec.reasons.append(f"re-capture {self._recaptures}/{self.st.max_recaptures}")
        if move is not None and path is not None:
            self._mem, self._mem_move = path, move
            self._mem_age = self._mem_age + 1 if level == Level.MEMORY else 0
        self.view.path = path
        rec.move, rec.target = move, target
        self.stops.append(rec)
        self.view.stops = self.stops[-30:]
        self.view.target, self.view.move = target, move
        if self.on_stop:
            self.on_stop(rec, f, frame)
        if move is None:
            self._ests, self._cands = [], []
            self._enter(Phase.CAPTURE)
            return DriveCommand.neutral()
        self._move = move
        self._enter(Phase.STEER)
        return DriveCommand(move.steering, 0.0)

    def _on_board(self, line: np.ndarray) -> bool:
        """No point of ``line`` lies where the captured frames see floor, not board."""
        eye = self._eye
        if eye is None or not self._cands:
            return True
        board = self._cands[-1].board
        rows, cols = board.shape
        r = np.rint((eye.x_far - line[:, 0]) / eye.res).astype(int)
        c = np.rint((eye.y_half - line[:, 1]) / eye.res).astype(int)
        ok = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
        r, c = r[ok], c[ok]
        seen = eye.valid[r, c].astype(bool)
        return not bool(np.any(seen & ~board[r, c].astype(bool)))

    @property
    def stop_cands(self) -> list:
        """The candidates of this stop's captured frames (valid in ``on_stop``)."""
        return self._cands

    def _predicted(self) -> np.ndarray | None:
        """The last stop's middle line, moved by the planned move into the car frame now."""
        if self._mem is None or self._mem_move is None:
            return None
        m = self.last_driven or self._mem_move
        k, d = m.curvature, m.distance_m
        if abs(k) < 1e-6:
            x, y, th = d, 0.0, 0.0
        else:
            th = k * d
            x, y = math.sin(th) / k, (1 - math.cos(th)) / k
        c, s_ = math.cos(th), math.sin(th)
        p = self._mem - np.array([x, y])
        return np.stack([c * p[:, 0] + s_ * p[:, 1], -s_ * p[:, 0] + c * p[:, 1]], 1)

    def _choose_path(self, f: Fused, rec: StopRecord) -> tuple[np.ndarray | None, Level]:
        """This stop's middle line, checked against (and extended by) the remembered one."""
        pred = self._pred
        ahead = None
        if pred is not None:
            keep = np.hypot(pred[:, 0], pred[:, 1]) >= 0.02
            ahead = pred[np.argmax(keep):] if keep.any() else None
            if ahead is not None and _length(ahead) < 0.04:
                ahead = None
        est = f.est
        if est is not None and f.level >= Level.SIDES_ONLY:
            if ahead is None:
                return est.middle, f.level
            near = est.middle[est.middle[:, 0] <= 0.20]
            gap = float(np.median(_dist(near, ahead))) if len(near) else 0.0
            if gap <= self.st.memory_agree_m:
                return _extend(est.middle, ahead), f.level
            if gap > self.st.jump_max_m and self._mem_age == 0:
                # a jump no 6-10 cm step can make (real run 2026-12-20, S-bend exit: from
                # +0.6 to +16 cm in one step, then a full-lock turn the wrong way)
                rec.reasons.append(f"line jumped {gap * 100:.1f} cm: following the remembered line")
                return ahead, Level.MEMORY
            # what is seen now wins over what was remembered: the move itself is only
            # known to 10-20 %
            rec.reasons.append(f"line moved {gap * 100:.1f} cm against the last stop")
            return est.middle, f.level
        if ahead is not None and self._mem_age < self.st.memory_stops:
            rec.reasons.append("lane out of sight: following the remembered line")
            return ahead, Level.MEMORY
        if est is not None:
            return est.middle, f.level
        return None, Level.NONE

    def _corner_step(self, path: np.ndarray, step: float) -> float:
        """Shorter steps where the line turns hard just ahead."""
        seg = np.diff(path, axis=0)
        ang = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
        s = np.concatenate([[0.0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])[:-1]
        near = s <= step + 0.10
        if near.sum() > 2 and np.ptp(ang[near]) > math.radians(self.st.corner_turn_deg):
            return min(step, self.st.step_short_m)
        return step

    def _move_toward(self, path: np.ndarray, step: float) -> tuple[Move, tuple[float, float]]:
        """Pure pursuit: the arc from the car through a middle-line point ahead."""
        look = step + self.st.lookahead_extra_m
        d = np.hypot(path[:, 0], path[:, 1])
        i = int(np.argmax(d >= look)) if (d >= look).any() else len(path) - 1
        tx, ty = float(path[i, 0]), float(path[i, 1])
        dist2 = max(tx * tx + ty * ty, 1e-6)
        kappa = 2.0 * ty / dist2
        kappa = float(np.clip(kappa, -self.car.max_right, self.car.max_left))
        return self.car.plan(step, kappa), (tx, ty)

    def _out(self, cmd: DriveCommand, frame: Frame) -> PilotOutput:
        v = self.view
        v.phase, v.phase_t, v.command = self.phase, self._clock() - self._t_phase, cmd
        f = v.fused
        dbg = {"phase": float(PHASES.index(self.phase)) if self.phase in PHASES else -1.0,
               "stops": float(len(self.stops))}
        if f is not None and f.est is not None:
            dbg.update(offset_cm=f.est.offset_m * 100, heading_deg=math.degrees(f.est.heading_err_rad),
                       level=float(f.level))
        return PilotOutput(cmd, line_found=bool(f and f.level > Level.NONE), debug=dbg)


def _continue_bend(path: np.ndarray, extra: float, max_k: float = 25.0) -> np.ndarray:
    """The line continued past where it was seen, bending as it bent at its end: a
    corner whose end is out of sight is most likely still turning. Without this the
    driving line cuts in early and enters the corner too tight for the car."""
    if extra <= 0 or len(path) < 4 or _length(path) < 0.06:
        return path
    seg = np.diff(path, axis=0)
    ln = np.hypot(seg[:, 0], seg[:, 1])
    s = np.concatenate([[0.0], np.cumsum(ln)])
    tail = s >= s[-1] - 0.03
    h = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
    ht = h[tail[1:]]
    st_ = s[1:][tail[1:]]
    if len(ht) < 2 or st_[-1] - st_[0] < 0.01:
        return path
    k = float(np.clip((ht[-1] - ht[0]) / (st_[-1] - st_[0]), -max_k, max_k))
    t = np.arange(0.005, extra + 1e-9, 0.005)
    h0 = float(h[-1])
    if abs(k) < 1e-6:
        ext = path[-1] + np.stack([t * math.cos(h0), t * math.sin(h0)], 1)
    else:
        ext = path[-1] + np.stack([(np.sin(h0 + k * t) - math.sin(h0)) / k,
                                   -(np.cos(h0 + k * t) - math.cos(h0)) / k], 1)
    return np.vstack([path, ext])


def _length(p: np.ndarray) -> float:
    return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def _dist(p: np.ndarray, line: np.ndarray) -> np.ndarray:
    from rc_autodrive.perception.classify import _dist_to_polyline
    return _dist_to_polyline(p, line) if len(line) > 1 else np.full(len(p), np.inf)


def _extend(path: np.ndarray, more: np.ndarray, max_len: float = 0.40) -> np.ndarray:
    """``path`` continued by the part of ``more`` beyond its end, at most ``max_len`` long
    in all (what was seen long ago is not worth much)."""
    end = path[-1]
    j = int(np.argmin(np.hypot(*(more - end).T)))
    rest = more[j + 1:]
    out = np.vstack([path, rest]) if len(rest) else path
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(out, axis=0).T))])
    return out[s <= max(max_len, s[min(len(path), len(s)) - 1])]


def driving_line(middle: np.ndarray, w: float, margin: float, iters: int = 400,
                 inside: float | None = None, bend_kappa: float = 4.0,
                 bend_reach: float = 0.15) -> np.ndarray:
    """The line the car should drive: as straight as the lane allows.

    The board's middle line turns with a 3-8 cm radius in its corners; the car's
    tightest circle is 15-19 cm. Like a driver, the car moves to the inside of the lane
    before a corner and cuts it: an elastic band starts at the car (heading straight
    ahead), follows the middle line, is pulled straight, and is held inside the lane
    (``w - margin`` either side of the middle).

    ``inside``: when the car is already on the inner side of the main bend ahead (the
    middle curving more than ``bend_kappa``, starting at most ``bend_reach`` ahead), the line may
    stay where the car is, up to ``w + inside`` from the middle, until that bend is done.
    Real run 2026-12-19: the car came into the first right corner on its inside and was
    steered back out to the middle, then needed seven full-lock steps and ended at the
    outer board edge. A car on the inside of a bend tighter than it can turn should stay
    there; running a little over the inner line is far better than off the board."""
    middle = _untangle(middle)
    if len(middle) < 3:
        return middle
    # resample the middle every 1 cm
    seg = np.hypot(*np.diff(middle, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    ss = np.arange(0.0, s[-1] + 1e-9, 0.01)
    m = np.stack([np.interp(ss, s, middle[:, 0]), np.interp(ss, s, middle[:, 1])], 1)
    if len(m) < 3:
        return middle
    t = np.gradient(m, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    lim = max(w - margin, 0.005)
    lo, hi = np.full(len(m), -lim), np.full(len(m), lim)
    if inside is not None and len(m) >= 5:
        # the car where it is now, across the middle line's start (+ = left of it)
        d0 = float((-m[0]) @ n[0])
        k = np.convolve(_signed_curvature(m), np.ones(5) / 5.0, mode="same")
        reach = int(round(bend_reach / 0.01))
        best = _main_bend(k, bend_kappa, reach)
        if best is not None:
            a, e, turn = best
            if abs(d0) > lim and np.sign(turn) == np.sign(d0):
                # the car is already on the inside of the main bend ahead: let it stay
                # there (up to ``inside`` past the inner line) until that bend is done
                room = min(abs(d0), w + inside)
                if d0 < 0:
                    lo[:e + 1] = np.minimum(lo[:e + 1], -room)
                else:
                    hi[:e + 1] = np.maximum(hi[:e + 1], room)
    d = np.zeros(len(m))
    prev0 = np.array([0.0, 0.0])                     # the car (the first point's neighbour)
    for _ in range(iters):
        p = m + d[:, None] * n
        left = np.vstack([prev0[None], p[:-1]])
        right = np.vstack([p[1:], p[-1:]])
        target = 0.5 * (left + right)
        step = ((target - p) * n).sum(1)
        step[-1] = 0.0                               # the far end stays on the middle line
        d = np.clip(d + 0.8 * step, lo, hi)
    return m + d[:, None] * n


def _untangle(path: np.ndarray, min_step: float = 0.004) -> np.ndarray:
    """Drop points that go back along the line (a joined corner can zigzag:
    x 20 -> 18.5 -> 18.9 cm on the real car, 2026-12-19, frame 3176), so that its
    normals, and the inside of the bend, are those of the line itself."""
    if len(path) < 3:
        return path
    keep = [path[0]]
    for q in path[1:]:
        v = q - keep[-1]
        n = float(np.hypot(*v))
        if n < min_step:
            continue
        if len(keep) >= 2:
            u = keep[-1] - keep[-2]
            cos = float(v @ u) / max(n * float(np.hypot(*u)), 1e-12)
            if cos < -0.5:                   # goes back by more than 120 deg in one step
                continue
        keep.append(q)
    return np.array(keep)


def _main_bend(k: np.ndarray, kappa: float, reach: int) -> tuple[int, int, float] | None:
    """The bend that turns most (start, end, turn in rad per cm step) among those starting
    within ``reach`` points. Not just the first one: on the real car (2026-12-20, after
    the S-bend) a small wiggle of the traced line hid the 90 deg corner behind it."""
    runs, i, n = [], 0, len(k)
    while i < n:
        if abs(k[i]) > kappa:
            j = i
            while j + 1 < n and np.sign(k[j + 1]) == np.sign(k[i]) and abs(k[j + 1]) > 0.5 * kappa:
                j += 1
            runs.append((i, j, float(k[i:j + 1].sum() * 0.01)))
            i = j + 1
        else:
            i += 1
    runs = [r for r in runs if r[0] <= reach]
    return max(runs, key=lambda r: abs(r[2])) if runs else None


def _signed_curvature(m: np.ndarray) -> np.ndarray:
    """Curvature (1/m, + = turning left) at each point of an evenly spaced polyline."""
    d1 = np.gradient(m, axis=0)
    d2 = np.gradient(d1, axis=0)
    num = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    return num / np.maximum(np.hypot(d1[:, 0], d1[:, 1]) ** 3, 1e-12)
