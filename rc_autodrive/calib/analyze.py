"""Turn a calibration drive into the sim car's numbers (milestone 4).

Input: the camera's frames (for visual odometry), when each frame reached the
PC, and the commands the PC sent. Output: ``CalibResult`` with the delay,
stiction, speed curve, coasting, turn tables, right pull and spread between
moves, plus a ``simcar:`` block for config.center.yaml.

Clocks: a frame's place in the stream (index / fps) is when the camera took
it. Frames reach the PC in bursts, so the earliest-ever arrival (smallest
arrival - index/fps) maps the stream clock onto the PC clock.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from rc_autodrive.calib.plan import Move
from rc_autodrive.calib.vo import BirdsEye, Odometer
from rc_autodrive.config import CameraConfig, SimCarConfig

MOVED_M = 0.01           # a start counts as moving past this distance
ONSET_M = 0.002          # first visible motion
ROLLING_MPS = 0.02
MAX_STEP_M = 0.03        # per frame
STILL_S = 0.45           # no command reaches the car and the camera sooner (measured 0.65-0.80 s)


@dataclass
class OdoTrack:
    """The car's path from visual odometry, one entry per stream frame."""

    index: npt.NDArray[np.int64]
    x: npt.NDArray[np.float64]
    y: npt.NDArray[np.float64]
    yaw: npt.NDArray[np.float64]
    score: npt.NDArray[np.float64]

    @classmethod
    def build(cls, frames: Iterable[tuple[int, npt.NDArray[np.uint8]]], camera: CameraConfig,
              image_size: tuple[int, int]) -> "OdoTrack":
        odo = Odometer(BirdsEye(camera, image_size))
        rows = []
        for index, image in frames:
            m = odo.update(image)
            rows.append((index, *odo.pose, m.score))
        a = np.array(rows, dtype=np.float64).reshape(-1, 5)
        return cls(a[:, 0].astype(np.int64), a[:, 1], a[:, 2], a[:, 3], a[:, 4])

    def path_s(self) -> npt.NDArray[np.float64]:
        """Distance driven up to each frame."""
        step = np.hypot(np.diff(self.x), np.diff(self.y))
        # a jump the car cannot make in one frame (> 3 cm = 75 cm/s) is the odometry
        # losing the floor or a hand lifting the car, not driving (18:18 run: "98.9 cm")
        step = np.where(step > MAX_STEP_M, 0.0, step)
        return np.concatenate([[0.0], np.cumsum(step)])


@dataclass
class Recording:
    fps: float
    track: OdoTrack
    arrivals: dict[int, float]                     # frame index -> PC time it arrived
    commands: list[tuple[float, float, float]]     # (PC time, steering, throttle) at each change
    moves: list[Move]


@dataclass
class MoveResult:
    move: Move
    go_s: float                      # PC time of the go command
    moved_m: float
    onset_delay_s: float | None = None    # command -> first visible motion (2 mm)
    delay_s: float | None = None          # command -> wheels moving, seen on camera (lag removed)
    tau_s: float | None = None
    speed_mps: float | None = None        # steady speed
    kappa: float | None = None            # path curvature in the steady part (1/m, + left)
    coast_m: float | None = None
    rolled_on: bool | None = None         # roll test: kept rolling at the lower throttle
    decel: float | None = None            # coasting deceleration (m/s^2)


@dataclass
class CalibResult:
    moves: list[MoveResult]
    delay_s: float | None
    onset_delay_s: float | None
    tau_s: float | None
    breakaway_pct: float | None
    keep_rolling_pct: float | None
    speed_curve: list[tuple[float, float]]
    coast_decel_mps2: float | None
    pull_kappa: float | None
    right_lock_radius_m: float | None
    steer_right: list[tuple[float, float]]
    steer_left: list[tuple[float, float]]
    speed_noise: float | None
    steer_noise: float | None
    notes: list[str] = field(default_factory=list)

    def pull_dps(self, ref_mps: float) -> float | None:
        return None if self.pull_kappa is None else math.degrees(self.pull_kappa * ref_mps)

    def simcar_yaml(self, base: SimCarConfig) -> str:
        """The ``simcar:`` block to paste into config.center.yaml (unmeasured values kept)."""
        def pairs(p: list[tuple[float, float]]) -> str:
            return "[" + ", ".join(f"[{a:g}, {b:.3f}]" for a, b in p) + "]"
        def val(v: float | None, old: float, fmt: str = ".3f") -> str:
            return format(old if v is None else v, fmt) + ("" if v is not None else "   # not measured")
        video = None if self.delay_s is None else max(0.0, self.delay_s - base.command_delay_s)
        lines = [
            "simcar:",
            f"  command_delay_s: {base.command_delay_s:.3f}   # split not measurable; total below",
            f"  video_delay_s: {val(video, base.video_delay_s)}",
            f"  speed_curve: {pairs(self.speed_curve) if self.speed_curve else pairs(list(base.speed_curve))}",
            f"  breakaway_pct: {val(self.breakaway_pct, base.breakaway_pct, '.1f')}",
            f"  keep_rolling_pct: {val(self.keep_rolling_pct, base.keep_rolling_pct, '.1f')}",
            f"  speed_tau_s: {val(self.tau_s, base.speed_tau_s)}",
            f"  coast_decel_mps2: {val(self.coast_decel_mps2, base.coast_decel_mps2, '.2f')}",
            f"  right_lock_radius_m: {val(self.right_lock_radius_m, base.right_lock_radius_m)}",
            f"  steer_right: {pairs(self.steer_right) if self.steer_right else pairs(list(base.steer_right))}",
            f"  steer_left: {pairs(self.steer_left) if self.steer_left else pairs(list(base.steer_left))}",
            f"  pull_dps: {val(self.pull_dps(base.pull_ref_mps), base.pull_dps, '.1f')}",
            f"  pull_ref_mps: {base.pull_ref_mps}",
            f"  steer_full_s: {base.steer_full_s}   # not measured",
            f"  speed_noise: {val(self.speed_noise, base.speed_noise)}",
            f"  steer_noise: {val(self.steer_noise, base.steer_noise)}",
            f"  battery: {base.battery}",
            f"  seed: {base.seed}",
        ]
        return "\n".join(lines) + "\n"

    def report(self) -> str:
        out = ["move                      moved   delay  speed    curv",
               "                            cm       s    cm/s     1/m"]
        for r in self.moves:
            def f(v: float | None, k: float = 1.0, fmt: str = "6.2f") -> str:
                return " " * 6 if v is None else format(v * k, fmt)
            out.append(f"{r.move.name:24s} {r.moved_m * 100:6.1f}  {f(r.delay_s)}  "
                       f"{f(r.speed_mps, 100, '6.1f')}  {f(r.kappa, 1, '6.2f')}"
                       + ("" if r.rolled_on is None else f"  rolled on: {r.rolled_on}"))
        out.append("")
        out.append(f"command -> first visible motion: {_fmt(self.onset_delay_s)} s")
        out.append(f"command -> wheels moving, as the camera shows it: {_fmt(self.delay_s)} s "
                   f"(speed lag tau {_fmt(self.tau_s)} s)")
        out.append(f"starts from a stop at: {self.breakaway_pct} %, "
                   f"keeps rolling down to: {self.keep_rolling_pct} %")
        out.append(f"coasting: {_fmt(self.coast_decel_mps2)} m/s^2; "
                   f"right lock radius {_fmt(self.right_lock_radius_m)} m")
        out.append(f"pull with the wheel centered: {_fmt(self.pull_kappa)} 1/m; spread speed "
                   f"{_fmt(self.speed_noise)}, steering {_fmt(self.steer_noise)}")
        out += self.notes
        return "\n".join(out)


def _fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.3f}"


# -- loading a real run ------------------------------------------------------------------
def load_run(run_dir: str | Path, camera: CameraConfig) -> Recording:
    import cv2
    run_dir = Path(run_dir)
    moves = [Move(**m) for m in json.loads((run_dir / "calib_plan.json").read_text())["moves"]]
    arrivals: dict[int, float] = {}
    commands: list[tuple[float, float, float]] = []
    with (run_dir / "log.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["mode"] != "auto":
                continue
            t = float(row["time_s"])
            idx = int(row["frame"])
            arrivals[idx] = t - float(row["frame_age_ms"]) / 1000.0
            cmd = (t, float(row["wheel"]), float(row["speed"]))
            if not commands or commands[-1][1:] != cmd[1:]:
                commands.append(cmd)
    cap = cv2.VideoCapture(str(run_dir / "camera.mp4"))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def frames() -> Iterable[tuple[int, npt.NDArray[np.uint8]]]:
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                return
            yield i, img
            i += 1
    track = OdoTrack.build(frames(), camera, size)
    cap.release()
    if arrivals and len(track.index) <= max(arrivals):
        # frame n of the video must be stream frame n; a dropped frame shifts every time after it
        raise ValueError(f"{run_dir}: camera.mp4 has {len(track.index)} frames but the log "
                         f"reaches frame {max(arrivals)}: the recording dropped frames, drive "
                         "this part again")
    return Recording(camera.fps, track, arrivals, commands, moves)


# -- analysis -----------------------------------------------------------------------------
def _clock_offset(arrivals: dict[int, float], fps: float,
                  index: npt.NDArray[np.int64], window: int = 60) -> npt.NDArray[np.float64]:
    """PC time minus stream time, per frame: the fastest arrival near each frame.

    Not one number for the whole run: when the stream loses frames (2026-12-18 18:18
    run: 25 frames, exactly 1 s, gone at frame ~1080), every later frame index is a
    second behind its real time, and a single offset put every later move's motion
    0.6 s before its command. The running minimum over ``window`` frames follows
    such a step and still ignores the arrival bursts."""
    it = sorted(arrivals.items())
    idx = np.array([i for i, _ in it], dtype=np.int64)
    off = np.array([t - i / fps for i, t in it])
    lo = np.empty_like(off)
    for k in range(len(off)):
        lo[k] = off[max(0, k - window // 2): k + window // 2 + 1].min()
    # a jump makes the window straddle it: keep the later frames on their own side
    return np.interp(index, idx, lo)


def _segments(commands: list[tuple[float, float, float]]) -> list[list[tuple[float, float, float]]]:
    """Group commands into moves: from a throttle > 0 command to the next throttle 0."""
    segs: list[list[tuple[float, float, float]]] = []
    cur: list[tuple[float, float, float]] | None = None
    for c in commands:
        if c[2] > 0:
            if cur is None:
                cur = []
                segs.append(cur)
            cur.append(c)
        elif cur is not None:
            cur.append(c)
            cur = None
    return segs


def _match(moves: list[Move], segs: list[list[tuple[float, float, float]]]
           ) -> tuple[list[tuple[Move, list[tuple[float, float, float]]]], int]:
    """Pair each driven move in the log with its planned move by its commands, not by
    order: after a stop (X) the operator restarts the part, so moves repeat (18:29 run:
    30 moves logged for 27 planned, and matching in order mislabeled every later move).
    Moves cut short by the stop are dropped."""
    def sig_seg(seg: list[tuple[float, float, float]]) -> tuple[float, float, float]:
        go = [c for c in seg if c[2] > 0]
        return (go[0][1], go[0][2], go[1][2] if len(go) > 1 else 0.0)

    def sig_move(m: Move) -> tuple[float, float, float]:
        return (m.steering, m.throttle, m.then_throttle if m.then_s > 0 else 0.0)

    pairs, dropped, ptr = [], 0, 0
    for seg in segs:
        sig = sig_seg(seg)
        cand = [i for i, m in enumerate(moves) if all(
            abs(a - b) < 0.6 for a, b in zip(sig_move(m), sig))]
        if not cand:
            dropped += 1
            continue
        later = [i for i in cand if i >= ptr]
        k = later[0] if later else cand[-1]
        m = moves[k]
        if seg[-1][0] - seg[0][0] < 0.8 * (m.hold_s + m.then_s):
            dropped += 1                       # stopped before the move was over
            ptr = k                            # the part restarts: expect this move again
            continue
        pairs.append((m, seg))
        ptr = k + 1
    return pairs, dropped


def analyze(recs: Recording | list[Recording], base: SimCarConfig) -> CalibResult:
    """Analyze one calibration run, or several (one per part), together."""
    if isinstance(recs, Recording):
        recs = [recs]
    results: list[MoveResult] = []
    notes: list[str] = []
    lost = frames = 0
    for rec in recs:
        results += _measure(rec, notes)
        lost += int((rec.track.score < 0.6).sum())
        frames += len(rec.track.score)
    if lost:
        notes.append(f"odometry lost the floor on {lost} of {frames} frames")
    return _summarize(results, notes)


def _measure(rec: Recording, notes: list[str]) -> list[MoveResult]:
    tr = rec.track
    stream_t = tr.index / rec.fps
    pc_t = stream_t + _clock_offset(rec.arrivals, rec.fps, tr.index)
    s_all = tr.path_s()
    pairs, dropped = _match(rec.moves, _segments(rec.commands))
    if dropped:
        notes.append(f"{dropped} move(s) cut short by a stop (X or safety) were left out")
    results: list[MoveResult] = []

    def at(t: float, arr: npt.NDArray[np.float64]) -> float:
        return float(np.interp(t, pc_t, arr))

    for move, seg in pairs:
        go = seg[0][0]
        stop = seg[-1][0]
        nxt = stop + move.rest_s
        base_s = at(go, s_all)
        moved = at(nxt, s_all) - base_s
        r = MoveResult(move, go, moved)
        results.append(r)
        if moved < MOVED_M:
            continue
        # first visible motion
        win = (pc_t >= go - 0.1) & (pc_t <= nxt)
        ts, ss = pc_t[win], s_all[win] - base_s
        # the odometry creeps a little while the car stands (~2 mm/s in the sim): take
        # the creep before the command could have reached the car out of the curve
        still = (ts >= go - 0.1) & (ts <= go + STILL_S)
        if still.sum() >= 4:
            creep = float(np.polyfit(ts[still], ss[still], 1)[0])
            ss = ss - creep * (ts - go) - float(np.median(ss[still] - creep * (ts[still] - go)))
        k = int(np.argmax(ss > ONSET_M))
        if k == 0:
            continue
        t2 = ts[k - 1] + (ONSET_M - ss[k - 1]) / max(ss[k] - ss[k - 1], 1e-9) * (ts[k] - ts[k - 1])
        r.onset_delay_s = t2 - go
        first_end = seg[1][0] if len(seg) > 1 else stop
        if move.then_s == 0:
            fit = fit_move(ts, ss, first_end - go, t2)
            if fit is not None:
                t_on, tau, v, decel = fit
                r.delay_s, r.tau_s, r.speed_mps = t_on - go, tau, v
                r.coast_m = v * v / (2 * decel) if decel > 0 else None
                r.decel = decel
        # turn: curvature while driving at steady speed (the second half of the hold)
        if r.onset_delay_s is not None:
            a0 = t2 + 0.5 * (first_end - go)
            a1 = first_end + r.onset_delay_s
            st = (pc_t >= a0) & (pc_t <= a1)
            if st.sum() >= 3:
                sv, yv = s_all[st], tr.yaw[st]
                if r.speed_mps is None:
                    r.speed_mps = float(np.polyfit(pc_t[st], sv, 1)[0])
                if sv[-1] - sv[0] > 0.01:
                    r.kappa = float((yv[-1] - yv[0]) / (sv[-1] - sv[0]))
        # roll test: speed while the lower throttle was visible
        if move.then_s > 0 and len(seg) > 2 and r.onset_delay_s is not None:
            a2 = seg[1][0] + r.onset_delay_s + 0.5 * move.then_s
            b2 = seg[2][0] + r.onset_delay_s
            st2 = (pc_t >= a2) & (pc_t <= b2)
            if st2.sum() >= 2:
                v2 = float(np.polyfit(pc_t[st2], s_all[st2], 1)[0])
                r.rolled_on = v2 > ROLLING_MPS
    return results


def _summarize(results: list[MoveResult], notes: list[str]) -> CalibResult:
    def med(vals: list[float]) -> float | None:
        return float(np.median(vals)) if vals else None

    delay = med([r.delay_s for r in results if r.delay_s is not None])
    onset = med([r.onset_delay_s for r in results if r.onset_delay_s is not None])
    tau = med([r.tau_s for r in results if r.tau_s is not None])
    # stiction
    starts = sorted((r.move.throttle, r.moved_m >= MOVED_M) for r in results if r.move.part == "start")
    breakaway = None
    for p, ok in starts:
        if ok and all(o for q, o in starts if q >= p):
            breakaway = p
            break
    if starts and breakaway is None:
        notes.append(f"the car never started in the start test (up to {starts[-1][0]:.0f} %)")
    rolls = sorted((r.move.then_throttle, r.rolled_on) for r in results
                   if r.move.part == "roll" and r.rolled_on is not None)
    keep = None
    for p, ok in rolls:
        if ok and all(o for q, o in rolls if q >= p):
            keep = p
            break
    # speed curve: straight moves only
    by_pct: dict[float, list[float]] = {}
    for r in results:
        if r.speed_mps and r.move.steering == 50 and r.move.part in ("start", "speed", "repeat"):
            by_pct.setdefault(r.move.throttle, []).append(r.speed_mps)
    curve = [(p, float(np.mean(v))) for p, v in sorted(by_pct.items())]
    # coasting: d = v^2 / (2 a), the speed when the stop reached the wheels
    decel = med([r.decel for r in results if r.decel is not None])
    # steering
    straight = [r.kappa for r in results if r.kappa is not None and r.move.steering == 50]
    pull = med(straight)
    turns: dict[float, list[float]] = {}
    for r in results:
        if r.kappa is not None and r.move.part in ("turns", "sharp", "repeat") and r.move.steering != 50:
            pct = round((r.move.steering - 50) * 2)
            turns.setdefault(pct, []).append(r.kappa - (pull or 0.0))
    right_lock = None
    steer_r: list[tuple[float, float]] = []
    steer_l: list[tuple[float, float]] = []
    full_right = turns.get(100)
    if full_right and np.mean(full_right) < 0:
        k_lock = -float(np.mean(full_right))
        right_lock = 1.0 / k_lock
        for pct, ks in sorted(turns.items()):
            share = float(np.mean(ks)) / k_lock
            if pct > 0:
                steer_r.append((pct, max(0.0, -share)))
            else:
                steer_l.append((-pct, max(0.0, share)))
        steer_l.sort()
        steer_r = [(0.0, 0.0)] + _rising(steer_r)
        steer_l = [(0.0, 0.0)] + _rising(steer_l)
    elif turns:
        notes.append("no full-right turn measured: the turn tables need the 100 % right move")
    # spread between moves of the same command
    sp_gain = _spread([r.speed_mps for r in results if r.move.part == "repeat"
                       and r.move.steering == 50 and r.speed_mps])
    st_gain = None
    groups: dict[float, list[float]] = {}
    for r in results:
        if r.move.part == "repeat" and r.move.steering != 50 and r.kappa is not None:
            groups.setdefault(r.move.steering, []).append(r.kappa - (pull or 0.0))
    spreads = [s for s in (_spread(v) for v in groups.values()) if s is not None]
    if spreads:
        st_gain = float(np.mean(spreads))
    return CalibResult(results, delay, onset, tau, breakaway, keep, curve, decel, pull,
                       right_lock, steer_r, steer_l, sp_gain, st_gain, notes)


def _model_s(t: npt.NDArray[np.float64], t_on: float, tau: float, v: float, decel: float,
             hold: float) -> npt.NDArray[np.float64]:
    """Distance of a move: first-order speed rise from ``t_on``, throttle off ``hold`` later
    (same delay), then a constant coasting deceleration (the sim car's model)."""
    tau = max(tau, 1e-3)
    decel = max(decel, 1e-3)
    u = np.clip(t - t_on, 0.0, None)
    uh = min(hold, 1e9)
    rise = v * (np.minimum(u, uh) - tau * (1 - np.exp(-np.minimum(u, uh) / tau)))
    v_off = v * (1 - math.exp(-uh / tau))
    w = np.clip(u - uh, 0.0, v_off / decel)
    return rise + v_off * w - 0.5 * decel * w * w


def fit_move(ts: npt.NDArray[np.float64], ss: npt.NDArray[np.float64], hold: float,
             t2: float) -> tuple[float, float, float, float] | None:
    """Fit (wheels start, speed lag, steady speed, coasting deceleration) to one move's
    distance curve. Fitting the whole curve keeps the delay and the coasting apart:
    reading them one by one mixed a 50 ms delay error into 1 cm of coasting."""
    span = ts[-1] - ts[0]
    if len(ts) < 8 or span <= 0:
        return None
    v0 = max(0.02, float(ss[-1]) / max(hold, 0.1))
    p = np.array([t2 - 0.08, 0.15, v0, 1.5])
    lam = 1e-2

    def resid(q: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return _model_s(ts, q[0], q[1], q[2], q[3], hold) - ss

    r = resid(p)
    cost = float(r @ r)
    steps = np.array([1e-3, 1e-3, 1e-4, 1e-2])
    for _ in range(100):
        jac = np.stack([(resid(p + np.eye(4)[i] * steps[i]) - r) / steps[i] for i in range(4)], 1)
        jtj, jtr = jac.T @ jac, jac.T @ r
        q = p - np.linalg.solve(jtj + lam * np.diag(np.diag(jtj) + 1e-12), jtr)
        q[1] = min(max(q[1], 0.01), 0.8)
        q[2] = max(q[2], 0.005)
        q[3] = min(max(q[3], 0.05), 20.0)
        rq = resid(q)
        cq = float(rq @ rq)
        if cq < cost:
            done = cost - cq < 1e-12
            p, r, cost, lam = q, rq, cq, lam * 0.3
            if done:
                break
        else:
            lam *= 10
            if lam > 1e8:
                break
    rms = math.sqrt(cost / len(ts))
    if rms > 0.004 or not ts[0] < p[0] < ts[-1]:
        return None
    return float(p[0]), float(p[1]), float(p[2]), float(p[3])


def _rising(pairs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """A stronger wheel never turns less: a measured dip is noise."""
    out, best = [], 0.0
    for p, v in pairs:
        best = max(best, v)
        out.append((float(p), round(best, 3)))
    return out


def _spread(vals: list[float]) -> float | None:
    if len(vals) < 2:
        return None
    a = np.asarray(vals, dtype=np.float64)
    return float(np.std(a, ddof=1) / abs(np.mean(a))) if np.mean(a) != 0 else None
