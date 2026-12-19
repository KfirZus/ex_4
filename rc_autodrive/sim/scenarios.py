"""Scenario runner (milestone 11): drive a pilot in the simulator, offline and as fast
as the computer allows, and score it.

    python -m rc_autodrive.sim.scenarios [--board board_1217] [--seconds 120] [--video]

Each run starts the car somewhere on the board, lets the pilot drive, and records the
truth every frame: where the car was along the middle line, how far from it, and
whether it was still on the board. A driver-view video can be written alongside.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np

from rc_autodrive.config import AppConfig, SimCarConfig, load_config
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.models import DriveCommand, Mode
from rc_autodrive.sim.render import Effects, Renderer
from rc_autodrive.sim.session import SimSession
from rc_autodrive.world.board import Board
from rc_autodrive.world.pose import Pose


@dataclass
class Scenario:
    name: str
    start_s: float = 0.05
    start_left_m: float = 0.0
    start_yaw_deg: float = 0.0
    seconds: float = 60.0
    car: dict[str, Any] = field(default_factory=dict)     # SimCarConfig changes
    effects: str = "real"                                  # real | clean | glare | dim
    seed: int = 0


@dataclass
class RunResult:
    scenario: Scenario
    seconds: float
    progress_m: float
    laps: float
    off_board_at: float | None
    max_offset_m: float
    stop_offsets: list[float]             # true offset from the middle line at each stop
    stops: int
    stop_reason: str
    wall_s: float
    trace: np.ndarray                     # (N, 4): t, s progress, offset, on board
    stop_truth: list[tuple[float, float, float]] = field(default_factory=list)  # s, offset, heading err

    @property
    def ok(self) -> bool:
        return self.off_board_at is None

    def line(self) -> str:
        so = np.abs(np.array(self.stop_offsets)) if self.stop_offsets else np.zeros(1)
        return (f"{self.scenario.name:28s} {'OK ' if self.ok else 'OFF'} {self.progress_m:5.2f} m "
                f"{self.laps:4.2f} laps in {self.seconds:5.1f} s, {self.stops:3d} stops, "
                f"offset p95 {np.percentile(so, 95) * 100:4.1f} max {self.max_offset_m * 100:4.1f} cm"
                + (f", off board at {self.off_board_at:.1f} s" if self.off_board_at else "")
                + (f", stopped: {self.stop_reason}" if self.stop_reason else ""))


def _effects(name: str, seed: int) -> Effects:
    from dataclasses import replace as _r

    from rc_autodrive.sim.render import Glare
    real = Effects.real_like(seed)
    if name == "clean":
        return Effects()
    if name == "glare":          # window light on the board, ahead and to the right
        return _r(real, glare=(Glare((0.62, 0.78), (0.18, 0.10), 0.9),))
    if name == "dim":            # an evening room: darker, noisier, yellower
        return _r(real, gain=0.55, noise_std=6.0, white_balance=(0.8, 1.0, 1.1))
    return real


def run(cfg: AppConfig, board: Board, scenario: Scenario,
        make_pilot: Callable[[AppConfig, Callable[[], float]], Any],
        size: tuple[int, int] = (640, 360), video: Path | None = None,
        until_laps: float | None = None) -> RunResult:
    car = replace(cfg.simcar, seed=scenario.seed, **scenario.car)
    cfg = replace(cfg, simcar=replace(cfg.simcar, seed=scenario.seed))   # the pilot's car model
    start = board.pose_at(scenario.start_s, scenario.start_left_m, math.radians(scenario.start_yaw_deg))
    fx = _effects(scenario.effects, scenario.seed)
    session = SimSession(board, car, Renderer(board, cfg.camera, size), start, cfg.camera.fps, fx)
    now = [0.0]
    pilot = make_pilot(cfg, lambda: now[0])
    race = RaceSnapshot(Mode.AUTO, 0.0, 45, 45)
    writer = None
    if video is not None:
        import cv2
        from rc_autodrive.ui.driver_view import render_view
    rows = []
    stop_truth: list[tuple[float, float, float]] = []
    s_prev, prog = None, 0.0
    max_off = 0.0
    t0 = time.perf_counter()
    while session.time_s < scenario.seconds:
        sf = session.next_frame()
        now[0] = sf.frame.arrived_at
        tr = sf.truth
        if s_prev is not None:
            ds = tr.s_m - s_prev
            if board.closed:
                ds = (ds + board.length_m / 2) % board.length_m - board.length_m / 2
            prog += ds
        s_prev = tr.s_m
        max_off = max(max_off, abs(tr.offset_m))
        rows.append((tr.taken_s, prog, tr.offset_m, float(tr.on_board)))
        n_before = len(getattr(pilot, "stops", []))
        out = pilot.decide(sf.frame, race)
        session.send(out.command)
        if len(getattr(pilot, "stops", [])) > n_before:
            i = int(board.nearest(np.array([[tr.pose.x, tr.pose.y]]))[0][0])
            tang = math.atan2(board.tangent[i, 1], board.tangent[i, 0])
            herr = (tr.pose.yaw - tang + math.pi) % (2 * math.pi) - math.pi
            stop_truth.append((prog, tr.offset_m, herr))
        if video is not None:
            img = render_view(sf.frame.image, pilot.view, cfg)
            if writer is None:
                writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), cfg.camera.fps,
                                         (img.shape[1], img.shape[0]))
            writer.write(img)
        if session.off_board_at is not None or getattr(pilot, "finished", False):
            break
        if until_laps is not None and prog >= until_laps * board.length_m:
            break
    if writer is not None:
        writer.release()
    stops = getattr(pilot, "stops", [])
    return RunResult(scenario, session.time_s, prog, prog / board.length_m, session.off_board_at,
                     max_off, [off for _, off, _ in stop_truth], len(stops),
                     getattr(pilot, "stop_reason", ""), time.perf_counter() - t0,
                     np.array(rows), stop_truth)


def stop_and_go(cfg: AppConfig, clock: Callable[[], float]):
    from rc_autodrive.control.stepper import StopAndGoPilot
    return StopAndGoPilot(cfg, clock=clock)


STANDARD = [
    Scenario("straight, centered", 0.05, seconds=40),
    Scenario("start 2 cm left", 0.05, 0.02, seconds=30),
    Scenario("start 3.5 cm right", 0.05, -0.035, seconds=30),
    Scenario("start turned 15 deg", 0.05, 0.0, 15.0, seconds=30),
    Scenario("start turned -30 deg", 0.05, 0.0, -30.0, seconds=30),
    Scenario("first corner", 0.50, seconds=40),
    Scenario("S-bend", 1.40, seconds=40),
    Scenario("glare", 0.05, effects="glare", seconds=40),
    Scenario("dim light", 0.05, effects="dim", seconds=40),
    Scenario("delay 0.6 s", 0.05, car={"command_delay_s": 0.23}, seconds=40),
    Scenario("delay 0.9 s", 0.05, car={"command_delay_s": 0.53}, seconds=40),
    Scenario("motor 30 % weaker", 0.05, car={"battery": 0.7}, seconds=40),
    Scenario("motor 30 % stronger", 0.05, car={"battery": 1.3}, seconds=40),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rc_autodrive.sim.scenarios", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.center.yaml")
    ap.add_argument("--board", default=None)
    ap.add_argument("--only", default="", help="run scenarios whose name contains this")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--lap", action="store_true", help="one full lap from the start")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--video", default="", help="folder for driver-view videos")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    board = Board.load(args.board or cfg.sim.board or "board_1217", cfg.lane)
    scen = [Scenario("full lap", 0.05, seconds=400)] if args.lap else STANDARD
    scen = [s for s in scen if args.only in s.name]
    ok = True
    for sc in scen:
        for seed in range(args.seeds):
            sc2 = replace(sc, seed=seed, seconds=args.seconds or sc.seconds)
            vid = None
            if args.video:
                Path(args.video).mkdir(parents=True, exist_ok=True)
                vid = Path(args.video) / f"{sc.name.replace(' ', '_')}_{seed}.mp4"
            r = run(cfg, board, sc2, stop_and_go, video=vid, until_laps=1.0 if args.lap else None)
            ok &= r.ok
            print(r.line() + f"  [{r.wall_s:.0f} s]", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
