"""Milestone 12: record the board's middle line on one slow stop-and-go lap.

At every stop the car sees the lines ahead of it from a still camera. Two stops in a
row see much of the same lines (the dashes of the middle line too), so laying this
stop's line pixels over the last stop's tells how far the car really moved and turned:
much better than the planned move, which the motor only follows to 10-20 %. Chaining
those steps gives every stop's place on the board, and with it the middle line.

Small errors still add up over a lap. When the car is back near where it started and
its view matches the very first one, the leftover error is known and spread back along
the lap (loop closure). The result, ``maps/<name>.json``:

* ``middle``: the middle line as a closed polyline, 5 mm apart, in the frame of the car
  at its starting stop (x forward, y left, metres),
* ``half_width``: the lane's half width at each point,
* ``lap_m``, ``stops`` and ``closure_m`` (how far off the chain was before closing).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.control.primitives import Move
from rc_autodrive.perception.birdseye import BirdsEyeView
from rc_autodrive.perception.candidates import Candidates
from rc_autodrive.perception.classify import Level, LaneEstimate, _dist_to_polyline

FloatArray = npt.NDArray[np.float64]
MAPS = Path("maps")


# -- poses as (x, y, heading) ---------------------------------------------------------
def compose(a: FloatArray, b: FloatArray) -> FloatArray:
    """Pose ``b`` (given in the frame of pose ``a``) in ``a``'s parent frame."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]])


def relative(a: FloatArray, b: FloatArray) -> FloatArray:
    """Pose ``b`` in the frame of pose ``a`` (both in the same parent frame)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, _wrap(b[2] - a[2])])


def apply(pose: FloatArray, pts: FloatArray) -> FloatArray:
    """Points given in the frame of ``pose``, in its parent frame."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.stack([pose[0] + c * pts[:, 0] - s * pts[:, 1], pose[1] + s * pts[:, 0] + c * pts[:, 1]], 1)


def arc_motion(move: Move) -> FloatArray:
    """Where a planned move takes the car, in the car's frame before it."""
    k, d = move.curvature, move.distance_m
    if abs(k) < 1e-6:
        return np.array([d, 0.0, 0.0])
    th = k * d
    return np.array([math.sin(th) / k, (1 - math.cos(th)) / k, th])


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# -- matching two stops' views ----------------------------------------------------------
@dataclass
class View:
    """What one stop saw, kept for matching."""
    cloud: FloatArray                    # line pixels on the board, car frame (subsampled)
    dist: npt.NDArray[np.float32]        # distance (m) from every grid cell to a line pixel
    seen: npt.NDArray[np.bool_]          # cells where a line would have been seen


def make_view(eye: BirdsEyeView, cand: Candidates, max_x: float = 0.16, keep: int = 1500,
              seed: int = 0) -> View:
    lines = cand.lines & cand.board
    rr, cc = np.nonzero(lines)
    xy = eye.to_car(np.stack([rr, cc], 1).astype(np.float64))
    xy = xy[xy[:, 0] <= max_x]
    if len(xy) > keep:
        xy = xy[np.random.default_rng(seed).choice(len(xy), keep, replace=False)]
    dist = cv2.distanceTransform((~lines).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32) * eye.res
    seen = eye.valid & cv2.erode(cand.board.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return View(xy, dist, seen)


def match(eye: BirdsEyeView, prev: View, cur: View, guess: FloatArray,
          span: tuple[float, float, float] = (0.03, 0.025, math.radians(15)),
          prior: tuple[float, float, float] = (0.04, 0.03, math.radians(20)),
          coarse: tuple[int, int, int] = (13, 11, 13),
          ) -> tuple[FloatArray, float, float, bool]:
    """The motion (pose of ``cur`` in ``prev``'s frame) that lays ``cur``'s line pixels
    onto ``prev``'s best, searched around ``guess``. Returns (motion, rms m, overlap,
    whether the forward distance could be seen)."""

    def score(cands: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        c, s = np.cos(cands[:, 2]), np.sin(cands[:, 2])
        px = cands[:, 0, None] + c[:, None] * cur.cloud[None, :, 0] - s[:, None] * cur.cloud[None, :, 1]
        py = cands[:, 1, None] + s[:, None] * cur.cloud[None, :, 0] + c[:, None] * cur.cloud[None, :, 1]
        r = np.rint((eye.x_far - px) / eye.res).astype(np.int64)
        q = np.rint((eye.y_half - py) / eye.res).astype(np.int64)
        h, w = prev.dist.shape
        ins = (r >= 0) & (r < h) & (q >= 0) & (q < w)
        r, q = np.clip(r, 0, h - 1), np.clip(q, 0, w - 1)
        ok = ins & prev.seen[r, q]
        d = np.minimum(prev.dist[r, q], 0.01)
        n = ok.sum(1)
        mse = np.where(n > 0, (np.where(ok, d * d, 0.0)).sum(1) / np.maximum(n, 1), 1e-4)
        overlap = n / max(len(cur.cloud), 1)
        pen = sum(((cands[:, i] - guess[i]) / prior[i]) ** 2 for i in range(3))
        cost = mse / (0.0007 ** 2) + 0.5 * pen + 30.0 * np.maximum(0.3 - overlap, 0.0)
        return cost, np.sqrt(mse), overlap

    best = guess
    mid_span = (span[0] / max(coarse[0] - 1, 1) * 2, span[1] / max(coarse[1] - 1, 1) * 2,
                span[2] / max(coarse[2] - 1, 1) * 2)
    for steps, half in ((coarse, span), ((7, 7, 7), mid_span),
                        ((9, 5, 7), (0.004, 0.003, math.radians(1.5)))):
        axes = [best[i] + np.linspace(-half[i], half[i], steps[i]) for i in range(3)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        cost, rms, ov = score(grid)
        i = int(np.argmin(cost))
        best = grid[i]
    # along a straight solid line a forward shift changes nothing: then the plan's
    # distance is the better guess (the motor's spread averages out over a lap)
    probe = np.array([best, best + [0.006, 0, 0], best - [0.006, 0, 0]])
    _, rms3, _ = score(probe)
    seen_x = bool(min(rms3[1], rms3[2]) > 1.8 * rms3[0] + 0.0002)
    if not seen_x:
        best = best.copy()
        best[0] = guess[0]
    _, rms, ov = score(best[None])
    return best, float(rms[0]), float(ov[0]), bool(seen_x)


def recording_config(cfg):
    """The recording lap drives in shorter steps: two stops then share more of what they
    see near the car, where the dashes are sharp enough to tell how far it moved."""
    from dataclasses import replace
    st = cfg.stepper
    return replace(cfg, stepper=replace(st, step_max_m=min(st.step_max_m, st.record_step_m)))


# -- the recorder -------------------------------------------------------------------------
@dataclass
class StopObs:
    pose: FloatArray                     # where the stop was (start frame)
    view: View
    middle: FloatArray | None            # middle line, car frame
    w: float | None
    rms: float = 0.0
    overlap: float = 1.0
    travel: float = 0.0                  # distance driven before this stop
    turn: float = 0.0                    # how much the middle line in view turns (rad)
    room: FloatArray | None = None       # the board's edge as seen here (car frame points)


@dataclass
class BoardMap:
    name: str
    middle: FloatArray
    half_width: FloatArray
    lap_m: float
    stops: int
    closure_m: float
    poses: FloatArray = field(default_factory=lambda: np.zeros((0, 3)))
    room: FloatArray | None = None       # per point: board to the left / right of the middle (m)

    def room_or_lane(self, unseen_extra: float = 0.0) -> FloatArray:
        """Board room left / right of each middle point. Where the recording never saw
        the board's edge, the lane's half width plus ``unseen_extra``."""
        lane = np.stack([self.half_width, self.half_width], 1)
        if self.room is None:
            return lane
        return np.where(np.isnan(self.room), lane + unseen_extra, self.room)

    def save(self, folder: Path = MAPS) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.name}.json"
        path.write_text(json.dumps({
            "name": self.name, "lap_m": round(self.lap_m, 4), "stops": self.stops,
            "closure_m": round(self.closure_m, 4),
            "frame": "the car at its starting stop: x forward, y left, metres",
            "middle": np.round(self.middle, 4).tolist(),
            "half_width": np.round(self.half_width, 4).tolist(),
            "poses": np.round(self.poses, 4).tolist(),
            "room": None if self.room is None else
            [[None if np.isnan(v) else round(float(v), 4) for v in r] for r in self.room],
        }, indent=1))
        return path

    @classmethod
    def load(cls, name_or_path: str | Path, folder: Path = MAPS) -> "BoardMap":
        p = Path(name_or_path)
        if not p.suffix:
            p = folder / f"{name_or_path}.json"
        d = json.loads(p.read_text())
        return cls(d["name"], np.array(d["middle"], float), np.array(d["half_width"], float),
                   float(d["lap_m"]), int(d["stops"]), float(d["closure_m"]),
                   np.array(d.get("poses", []), float).reshape(-1, 3),
                   None if d.get("room") is None else
                   np.array([[np.nan if v is None else v for v in r] for r in d["room"]], float))


class BoardRecorder:
    """Hook it to a stop-and-go pilot (``attach``); it builds the map stop by stop and
    reports ``done`` once the lap has closed."""

    def __init__(self, eye_for, name: str = "board", min_lap_m: float = 1.0,
                 close_radius_m: float = 0.25) -> None:
        self.eye_for = eye_for              # image -> BirdsEyeView
        self.name = name
        self.min_lap_m = min_lap_m
        self.close_radius_m = close_radius_m
        self.window_m = 0.40                # the stretch of line the loop closes on
        self.stops: list[StopObs] = []
        self.travel_m = 0.0
        self._last_move: Move | None = None
        self.map: BoardMap | None = None
        self.done = False
        self.log: list[str] = []
        self.edges: list[tuple[int, int, FloatArray, FloatArray]] = []

    def attach(self, pilot, stop_when_done: bool = True, save: bool = True) -> None:
        """Record from ``pilot``'s stops; once the lap closes, save the map and (by
        default) stop the car."""
        prev = pilot.on_stop

        def hook(rec, fused, frame):
            if prev:
                prev(rec, fused, frame)
            was = self.done
            self._last_move = getattr(pilot, "last_driven", None) or self._last_move
            self.on_stop(pilot.stop_cands[-1] if pilot.stop_cands else None, fused.est, None,
                         frame.image)
            if self.done and not was:
                if save and self.map is not None:
                    self.log.append(f"saved {self.map.save()}")
                if stop_when_done:
                    pilot.finished = True
                    pilot.stop_reason = "board recorded"
        pilot.on_stop = hook

    def on_stop(self, cand: Candidates | None, est: LaneEstimate | None, move: Move | None,
                image) -> None:
        if self.done or cand is None:
            self._last_move = move or self._last_move
            return
        eye = self.eye_for(image)
        view = make_view(eye, cand, seed=len(self.stops))
        good = est is not None and est.level >= Level.SIDES_ONLY
        mid = est.middle if good else None
        w = est.w if good else None
        room = edge_points(eye, cand)
        if not self.stops:
            self.stops.append(StopObs(np.zeros(3), view, mid, w, room=room))
            self._last_move = move or self._last_move
            return
        k = len(self.stops)
        last = self.stops[-1]
        guess = arc_motion(self._last_move) if self._last_move is not None else np.zeros(3)
        rel, rms, ov, seen_x = match(eye, last.view, view, guess)
        if ov < 0.2 or rms > 0.006:       # the views do not overlap: trust the plan
            rel, rms = guess, -1.0
            d = float(np.hypot(guess[0], guess[1]))
            self.edges.append((k - 1, k, rel, np.array([0.2 * d + 0.005, 0.01,
                                                        max(math.radians(5), 0.3 * abs(guess[2]))])))
        else:
            self.edges.append((k - 1, k, rel, self._sigma(rel, seen_x)))
        pose = compose(last.pose, rel)
        if k >= 2:                         # the stop before that too: less drift
            two = self.stops[-2]
            g2 = relative(two.pose, pose)
            rel2, rms2, ov2, seen2 = match(eye, two.view, view, g2)
            dev = rel2 - g2
            if (ov2 >= 0.3 and rms2 <= 0.004 and abs(_wrap(dev[2])) < math.radians(5)
                    and abs(dev[1]) < 0.015):
                self.edges.append((k - 2, k, rel2, self._sigma(rel2, seen2)))
        self.travel_m += float(np.hypot(rel[0], rel[1]))
        self.stops.append(StopObs(pose, view, mid, w, rms, ov, self.travel_m, _turn(mid), room))
        self._last_move = move or self._last_move
        if self.travel_m >= self.min_lap_m:
            self._try_close(eye)

    @staticmethod
    def _sigma(rel: FloatArray, seen_x: bool) -> FloatArray:
        d = float(np.hypot(rel[0], rel[1]))
        return np.array([0.003 if seen_x else 0.15 * d + 0.004, 0.003, math.radians(1.5)])

    def _try_close(self, eye: BirdsEyeView) -> None:
        """Close the loop once the car is back where it started.

        Single views fool the matching on the start straight (the dashes repeat every
        ~10 cm), so the loop closes on a whole stretch of middle line instead: the last
        ~40 cm the car saw, with a corner in it, laid over the same stretch from the
        start of the lap. A corner has one shape only, so the fit is unique. The car
        drives on past its start to the first corner for this."""
        k = len(self.stops) - 1
        cur = self.stops[-1]
        recent = [i for i in range(k, -1, -1)
                  if cur.travel - self.stops[i].travel <= self.window_m and self.stops[i].middle is not None]
        if not recent:
            return
        late = _middle_points(self.stops, recent)
        if late is None or _turn_of(late) < math.radians(40):
            return
        early_idx = [i for i in range(k) if cur.travel - self.stops[i].travel >= self.min_lap_m
                     and self.stops[i].travel <= self.window_m * 3 and self.stops[i].middle is not None]
        if not early_idx:
            return
        early = _middle_points(self.stops, early_idx)
        if early is None:
            return
        if _dist_to_polyline(late[:1], early)[0] > self.close_radius_m:
            return
        fix, rms = fit_curve(late, early)
        if fix is None or rms > 0.004:
            return
        # the closing step: stop k as it really lies against the start of the lap
        j = min(early_idx, key=lambda i: np.hypot(*(self.stops[i].pose[:2] - compose(fix, cur.pose)[:2])))
        true_k = compose(fix, cur.pose)
        z = relative(self.stops[j].pose, true_k)
        err = np.hypot(true_k[0] - cur.pose[0], true_k[1] - cur.pose[1])
        self.edges.append((j, k, z, np.array([0.004, 0.004, math.radians(1.0)])))
        self._optimize()
        self.map = self._build(float(err), j, k)
        self.done = True
        self.log.append(f"lap closed between stops {j} and {k} ({len(self.stops)} stops); "
                        f"chain was off by {err * 100:.1f} cm, {math.degrees(_wrap(fix[2])):.1f} deg; "
                        f"curve fit {rms * 1000:.1f} mm")

    def _optimize(self, iters: int = 15) -> None:
        """Pose graph: move every stop (but the first) so that all the measured steps,
        the closing one included, fit best (Gauss-Newton, weighted by each step's
        uncertainty)."""
        x = np.array([s.pose for s in self.stops], float)
        n = len(x)
        edges = self.edges

        wts = np.ones(len(edges))

        def resid(xf: FloatArray) -> FloatArray:
            xx = np.vstack([x[:1], xf.reshape(-1, 3)])
            out = []
            for (i, j, z, sig), wt in zip(edges, wts):
                r = relative(xx[i], xx[j]) - z
                r[2] = _wrap(r[2])
                out.append(wt * r / sig)
            return np.concatenate(out)

        xf = x[1:].ravel().copy()
        eps = 1e-6
        for _ in range(iters):
            # a step that does not fit the others (a false match) counts less (Huber)
            wts[:] = 1.0
            norms = np.linalg.norm(resid(xf).reshape(-1, 3), axis=1)
            wts[:] = np.sqrt(np.minimum(1.0, 3.0 / np.maximum(norms, 1e-9)))
            r0 = resid(xf)
            jac = np.empty((len(r0), len(xf)))
            for c in range(len(xf)):
                xp = xf.copy()
                xp[c] += eps
                jac[:, c] = (resid(xp) - r0) / eps
            step = np.linalg.lstsq(jac, -r0, rcond=None)[0]
            xf = xf + step
            if np.abs(step).max() < 1e-6:
                break
        x[1:] = xf.reshape(-1, 3)
        for s, p in zip(self.stops, x):
            s.pose = p

    def _build(self, closure: float, j: int = 0, k: int | None = None) -> BoardMap:
        """Chain each stop's near middle line into one closed line (stops j..k-1: stop k
        is stop j again)."""
        k = len(self.stops) - 1 if k is None else k
        lap = self.stops[j:k]
        pieces, widths = [], []
        for i, s in enumerate(lap, start=j):
            if s.middle is None:
                continue
            world = apply(s.pose, s.middle)
            sl = np.r_[0.0, np.cumsum(np.hypot(*np.diff(world, axis=0).T))]
            # up to where the next stop with a line starts its own
            nxt = next((t for t in self.stops[i + 1:k + 1] if t.middle is not None), None)
            if nxt is not None:
                start = apply(nxt.pose, nxt.middle[:1])[0]
                cut = sl[int(np.argmin(np.hypot(*(world - start).T)))]
                cut = max(cut, 0.01)
            else:
                cut = 0.15
            keep = world[sl <= min(cut, 0.20)]
            pieces.append(keep)
            widths.append(np.full(len(keep), s.w))
        pts = np.vstack(pieces)
        wid = np.concatenate(widths)
        mid, hw = _smooth_closed(pts, wid)
        edges = [apply(s.pose, s.room) for s in self.stops[j:k + 1] if s.room is not None and len(s.room)]
        room = board_room(mid, np.vstack(edges) if edges else np.zeros((0, 2)))
        lap_m = float(np.hypot(*np.diff(np.vstack([mid, mid[:1]]), axis=0).T).sum())
        return BoardMap(self.name, mid, hw, lap_m, len(lap), closure,
                        np.array([s.pose for s in self.stops]), room)


def _middle_points(stops: list[StopObs], idx: list[int], upto: float = 0.12) -> FloatArray | None:
    """The near middle line of the given stops, in the start frame, ordered by stop."""
    out = []
    for i in sorted(idx):
        m = stops[i].middle
        sl = np.r_[0.0, np.cumsum(np.hypot(*np.diff(m, axis=0).T))]
        out.append(apply(stops[i].pose, m[sl <= upto]))
    return np.vstack(out) if out else None


def _turn_of(pts: FloatArray) -> float:
    """How much an ordered point chain turns overall (rad), from its smoothed ends."""
    if len(pts) < 10:
        return 0.0
    n = max(3, len(pts) // 8)
    a = pts[n] - pts[0]
    b = pts[-1] - pts[-1 - n]
    return abs(_wrap(math.atan2(b[1], b[0]) - math.atan2(a[1], a[0])))


def fit_curve(late: FloatArray, early: FloatArray, span_m: float = 0.15,
              span_rad: float = math.radians(25)) -> tuple[FloatArray | None, float]:
    """The rigid move (pose) that lays point chain ``late`` best onto ``early``:
    a coarse search over moves, then iterative closest points. Returns (move, rms)."""
    c0 = late.mean(0)

    def moved(p, x):
        c, s = math.cos(x[2]), math.sin(x[2])
        q = p - c0
        return np.stack([c0[0] + x[0] + c * q[:, 0] - s * q[:, 1], c0[1] + x[1] + s * q[:, 0] + c * q[:, 1]], 1)

    sub = late[:: max(1, len(late) // 150)]
    # distance to the early chain on a 2 mm raster, for the coarse search
    res = 0.002
    lo = early.min(0) - span_m - 0.05
    hi = early.max(0) + span_m + 0.05
    shape = (int((hi[1] - lo[1]) / res) + 1, int((hi[0] - lo[0]) / res) + 1)
    img = np.full(shape, 255, np.uint8)
    pix = np.rint((early - lo) / res).astype(np.int32)
    cv2.polylines(img, [pix.reshape(-1, 1, 2)], False, 0, 1)
    dist = cv2.distanceTransform(img, cv2.DIST_L2, 5) * res
    ths = np.linspace(-span_rad, span_rad, 21)
    dxs = np.arange(-span_m, span_m + 1e-9, 0.005)
    best, best_c = None, np.inf
    q = sub - c0
    for th in ths:
        c, s_ = math.cos(th), math.sin(th)
        r = np.stack([c0[0] + c * q[:, 0] - s_ * q[:, 1], c0[1] + s_ * q[:, 0] + c * q[:, 1]], 1)
        X = r[None, None, :, 0] + dxs[:, None, None]
        Y = r[None, None, :, 1] + dxs[None, :, None]
        ci = np.clip(np.rint((X - lo[0]) / res).astype(np.int64), 0, shape[1] - 1)
        ri = np.clip(np.rint((Y - lo[1]) / res).astype(np.int64), 0, shape[0] - 1)
        cost = np.minimum(dist[ri, ci], 0.03) ** 2
        cost = cost.mean(-1)
        i = np.unravel_index(int(np.argmin(cost)), cost.shape)
        if cost[i] < best_c:
            best_c = float(cost[i])
            best = np.array([dxs[i[0]], dxs[i[1]], th])
    c, s_ = math.cos(best[2]), math.sin(best[2])
    pose = np.array([c0[0] + best[0] - (c * c0[0] - s_ * c0[1]),
                     c0[1] + best[1] - (s_ * c0[0] + c * c0[1]), best[2]])
    seg_a, seg_b = early[:-1], early[1:]
    sv = seg_b - seg_a
    sl2 = np.maximum((sv ** 2).sum(1), 1e-12)
    for _ in range(30):                     # point-to-line ICP refine on the full chain
        p = apply(pose, late)
        tt = np.clip(((p[:, None, :] - seg_a[None]) * sv[None]).sum(-1) / sl2[None], 0.0, 1.0)
        foot = seg_a[None] + tt[..., None] * sv[None]
        dd = np.hypot(*(p[:, None, :] - foot).transpose(2, 0, 1))
        j = np.argmin(dd, 1)
        f = foot[np.arange(len(p)), j]
        ok = dd[np.arange(len(p)), j] < 0.02
        if ok.sum() < 10:
            return None, np.inf
        nrm = np.stack([-sv[j, 1], sv[j, 0]], 1) / np.sqrt(sl2[j])[:, None]
        pm = p[ok].mean(0)
        q = p[ok] - pm
        jac = np.stack([nrm[ok, 0], nrm[ok, 1], nrm[ok, 0] * -q[:, 1] + nrm[ok, 1] * q[:, 0]], 1)
        res = (nrm[ok] * (p[ok] - f[ok])).sum(1)
        dx = np.linalg.lstsq(jac, -res, rcond=None)[0]
        c, s_ = math.cos(dx[2]), math.sin(dx[2])
        step = np.array([pm[0] + dx[0] - (c * pm[0] - s_ * pm[1]),
                         pm[1] + dx[1] - (s_ * pm[0] + c * pm[1]), dx[2]])
        pose = compose(step, pose)
        if np.abs(dx).max() < 1e-7:
            break
    rms = float(np.sqrt(np.mean(np.minimum(_dist_to_polyline(apply(pose, late), early), 0.03) ** 2)))
    return pose, rms


def _turn(mid: FloatArray | None, upto: float = 0.20) -> float:
    if mid is None or len(mid) < 3:
        return 0.0
    seg = np.diff(mid, axis=0)
    s = np.r_[0.0, np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))][1:]
    h = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))[s <= upto]
    return float(np.ptp(h)) if len(h) > 1 else 0.0


def _smooth_closed(pts: FloatArray, wid: FloatArray, ds: float = 0.005,
                   window_m: float = 0.02) -> tuple[FloatArray, FloatArray]:
    """Resample an ordered, closed point chain every ``ds`` and smooth it, with values
    carried along (``wid``: one per point, or one row per point; nan = not seen)."""
    loop = np.vstack([pts, pts[:1]])
    seg = np.hypot(*np.diff(loop, axis=0).T)
    s = np.r_[0.0, np.cumsum(seg)]
    ss = np.arange(0.0, s[-1], ds)
    x = np.interp(ss, s, loop[:, 0])
    y = np.interp(ss, s, loop[:, 1])
    n = max(1, int(round(window_m / ds)))
    k = np.ones(2 * n + 1) / (2 * n + 1)

    def circ(v):
        return np.convolve(np.r_[v[-n:], v, v[:n]], k, "valid")

    def carry(v):
        v = np.r_[v, v[:1]]
        ok = ~np.isnan(v)
        if not ok.any():
            return np.full(len(ss), np.nan)
        out = circ(np.interp(ss, s[ok], v[ok]))
        seen = np.interp(ss, s, ok.astype(float)) > 0.5      # keep nan where nothing was seen
        return np.where(seen, out, np.nan)
    cols = wid[:, None] if wid.ndim == 1 else wid
    vals = np.stack([carry(cols[:, j]) for j in range(cols.shape[1])], 1)
    return np.stack([circ(x), circ(y)], 1), (vals[:, 0] if wid.ndim == 1 else vals)


def edge_points(eye: BirdsEyeView, cand: Candidates, max_x: float = 0.30,
                keep: int = 800) -> FloatArray:
    """The board's edge as the camera sees it (car frame): board pixels next to seen
    floor that is not board."""
    board = cand.board.astype(np.uint8)
    off = (eye.valid & ~cand.board).astype(np.uint8)
    near_off = cv2.dilate(off, np.ones((3, 3), np.uint8)).astype(bool)
    edge = cand.board & near_off & eye.valid
    rr, cc = np.nonzero(edge)
    if not len(rr):
        return np.zeros((0, 2))
    xy = eye.to_car(np.stack([rr, cc], 1).astype(np.float64))
    xy = xy[xy[:, 0] <= max_x]
    if len(xy) > keep:
        xy = xy[np.random.default_rng(0).choice(len(xy), keep, replace=False)]
    return xy


def board_room(middle: FloatArray, edges: FloatArray, band: float = 0.01,
               reach: float = 0.25) -> FloatArray:
    """For each point of a closed middle line: the board's room to its left and right
    along the normal, from seen edge points (nan where no edge was seen)."""
    t = np.roll(middle, -2, 0) - np.roll(middle, 2, 0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    out = np.full((len(middle), 2), np.nan)
    if not len(edges):
        return out
    for i in range(len(middle)):
        d = edges - middle[i]
        along = d @ t[i]
        side = d @ nrm[i]
        sel = (np.abs(along) < band) & (np.abs(side) < reach)
        if not sel.any():
            continue
        sd = side[sel]
        if (sd > 0).any():
            out[i, 0] = sd[sd > 0].min()
        if (sd < 0).any():
            out[i, 1] = -sd[sd < 0].max()
    return out


def compare(m: BoardMap, truth_middle: FloatArray, start_pose) -> dict[str, float]:
    """How far the map's middle line is from the true one (sim): the map is drawn in
    the frame of the car's starting pose."""
    world = start_pose.to_board(m.middle) if hasattr(start_pose, "to_board") else m.middle
    d = _dist_to_polyline(world, truth_middle)
    back = _dist_to_polyline(truth_middle, world)
    return {"median_m": float(np.median(d)), "p95_m": float(np.percentile(d, 95)),
            "max_m": float(d.max()), "coverage_max_m": float(back.max()), "lap_m": m.lap_m}
