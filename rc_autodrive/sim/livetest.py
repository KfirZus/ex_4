"""Test the live fast run in the simulator, on the white and the pink board.

    python -m rc_autodrive.sim.livetest                       # both boards, standard set
    python -m rc_autodrive.sim.livetest --board pink_1 --laps 3 --seeds 3
    python -m rc_autodrive.sim.livetest --only delay --video runs/sim_videos

Each run puts the sim car on the board, lets the live pilot drive from the rendered
camera (with the real car's delays, stiction, steering tables and pull), and scores:

* laps and lap time,
* **clearance**: how much paper stayed between the car's body and the nearer side
  line (negative = the body touched or crossed a side line),
* whether the car left the board, and how often the pilot had to stop.

Exits 1 if any run touched a side line or left the board.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from rc_autodrive.config import AppConfig, load_config
from rc_autodrive.control.live_pilot import LivePilot
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.models import Mode
from rc_autodrive.sim.render import Effects, Glare, Renderer
from rc_autodrive.sim.session import SimSession
from rc_autodrive.world.board import Board


@dataclass
class LiveScenario:
    name: str
    start_s: float = 0.0
    start_left_m: float = 0.0
    start_yaw_deg: float = 0.0
    car: dict[str, Any] = field(default_factory=dict)       # SimCarConfig changes (the real car differs)
    effects: str = "real"                                    # real | glare | dim
    seed: int = 0


@dataclass
class LiveResult:
    scenario: LiveScenario
    board: str
    seconds: float
    laps: float
    lap_times: list[float]
    min_clear_m: float
    touch_s: float               # time with the body on or over a side line
    off_board_at: float | None
    stops: int
    mean_speed: float
    perceive_ms: float
    wall_s: float
    trace: list[tuple[float, ...]] = field(default_factory=list)   # per frame, for debugging

    laps_wanted: float = 2.0

    @property
    def ok(self) -> bool:
        return (self.off_board_at is None and self.touch_s == 0.0
                and self.laps >= self.laps_wanted - 1e-6)

    def line(self) -> str:
        laps = ", ".join(f"{t:.1f}" for t in self.lap_times) or "-"
        return (f"{self.board:9s} {self.scenario.name:24s} {'OK  ' if self.ok else 'FAIL'} "
                f"{self.laps:4.2f} laps in {self.seconds:5.1f} s (laps {laps} s), "
                f"{self.mean_speed * 100:4.1f} cm/s, min clearance {self.min_clear_m * 100:+5.1f} cm"
                + (f", on a line {self.touch_s:.1f} s" if self.touch_s else "")
                + (f", OFF BOARD at {self.off_board_at:.1f} s" if self.off_board_at else "")
                + f", stops {self.stops}, perception {self.perceive_ms:.0f} ms")


def _effects(name: str, seed: int) -> Effects:
    real = Effects.real_like(seed)
    if name == "glare":
        return replace(real, glare=(Glare((0.62, 0.78), (0.18, 0.10), 0.9),))
    if name == "dim":
        return replace(real, gain=0.55, noise_std=6.0, white_balance=(0.8, 1.0, 1.1))
    return real


NARROWEST = {"board_1217": 0.050}   # lane: half_width_min_m per board (config.live.yaml)


def narrowest(board: Board) -> float:
    """The ``lane: half_width_min_m`` to set for a board. 0.050 on the 12-17 board stops the
    middle dashes being read as a side line (2026-12-21); the older boards keep 0.040,
    which their hairpins need (tuned in the simulator only)."""
    return NARROWEST.get(board.name, 0.040)


# live: corner_turn_m per board (config.live.yaml). Boards not named: 0 = off. white_1's
# hairpins at the board's edge turned the car back on itself with it (2026-12-22)
EDGE_CORNERS = {"board_1217"}


def run_live(cfg: AppConfig, board: Board, sc: LiveScenario, laps: float = 2.0,
             max_s: float = 240.0, size: tuple[int, int] = (640, 360), video: Path | None = None,
             pilot_ms: float = 30.0) -> LiveResult:
    """Drive until ``laps`` are done, the car leaves the board, or ``max_s`` of sim time.

    ``pilot_ms``: how long the pilot takes per frame on the laptop; its command goes out
    that much after the frame arrived (on top of the car's own delays)."""
    car = replace(cfg.simcar, seed=sc.seed, **sc.car)
    start = board.pose_at(sc.start_s + START_S.get(board.name, 0.0), sc.start_left_m, math.radians(sc.start_yaw_deg))
    session = SimSession(board, car, Renderer(board, cfg.camera, size), start, cfg.camera.fps,
                         _effects(sc.effects, sc.seed))
    now = [0.0]
    # the pilot is told the board's longest middle-line gap and its narrowest lane, as
    # Kfir sets them per board
    if board.name not in EDGE_CORNERS:
        cfg = replace(cfg, live=replace(cfg.live, corner_turn_m=0.0))
    cfg = replace(cfg, live=replace(cfg.live, middle_gap_max_m=board.lane.gap_m + 0.005),
                  lane=replace(cfg.lane, half_width_min_m=narrowest(board)))
    pilot = LivePilot(cfg, clock=lambda: now[0])
    race = RaceSnapshot(Mode.AUTO, 0.0, 45, 45)
    lw = board.lane.line_width_m / 2.0
    half = cfg.live.car_half_width_m
    writer = None
    s_prev, prog = None, 0.0
    lap_marks: list[float] = []
    min_clear, touch, dist = 1.0, 0.0, 0.0
    t_prev = 0.0
    trace: list[tuple[float, ...]] = []
    still, t_prev_frame = 0.0, 0.0
    t_wall = time.perf_counter()
    while session.time_s < max_s:
        sf = session.next_frame()
        tr = sf.truth
        if s_prev is not None:
            ds = tr.s_m - s_prev
            if board.closed:
                ds = (ds + board.length_m / 2) % board.length_m - board.length_m / 2
            prog += ds
        s_prev = tr.s_m
        while prog >= (len(lap_marks) + 1) * board.length_m:
            lap_marks.append(tr.taken_s)
        i = int(np.searchsorted(board.s, tr.s_m) % len(board.s))
        clear = float(board.half_width[i] - abs(tr.offset_m) - half - lw)
        min_clear = min(min_clear, clear)
        if clear < 0:
            touch += tr.taken_s - t_prev
        dist += tr.speed_mps * (tr.taken_s - t_prev)
        t_prev = tr.taken_s
        # the pilot sees the frame on arrival and answers pilot_ms later
        now[0] = sf.frame.arrived_at + pilot_ms / 1000.0
        session.advance(now[0])
        out = pilot.decide(sf.frame, race)
        session.send(out.command)
        trace.append((tr.taken_s, tr.s_m, tr.offset_m, clear, tr.speed_mps,
                      math.degrees(tr.pose.yaw), out.debug.get("phase", -1), out.command.steering,
                      out.command.speed, out.debug.get("level", 0.0), out.debug.get("offset_cm", 0.0),
                      out.debug.get("heading_deg", 0.0)))
        if video is not None:
            import cv2
            img = pilot.draw(sf.frame.image)
            if writer is None:
                writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), cfg.camera.fps,
                                         (img.shape[1], img.shape[0]))
            writer.write(img)
        still = still + (tr.taken_s - t_prev_frame) if tr.speed_mps < 1e-3 else 0.0
        t_prev_frame = tr.taken_s
        if session.off_board_at is not None or prog >= laps * board.length_m or still > STUCK_S:
            break
    if writer is not None:
        writer.release()
    times = [b - a for a, b in zip([0.0] + lap_marks[:-1], lap_marks)]
    pm = pilot.stats.perceive_ms
    return LiveResult(sc, board.name, session.time_s, prog / board.length_m, times, min_clear, touch,
                      session.off_board_at, pilot.stats.stops, dist / max(session.time_s, 1e-9),
                      float(np.median(pm)) if pm else 0.0, time.perf_counter() - t_wall, trace, laps)


STUCK_S = 8.0     # standing still this long (after the start) ends a run

# where each board's test starts: on a straight, facing along it
START_S = {"white_1": 0.02, "pink_1": 0.20, "board_1217": 0.05}

STANDARD = [
    LiveScenario("start centered"),
    LiveScenario("start 1.5 cm left", start_left_m=0.015),
    LiveScenario("start turned 15 deg", start_yaw_deg=-15.0),
    LiveScenario("glare", effects="glare"),
    LiveScenario("dim light", effects="dim"),
    LiveScenario("delay 0.62 s", car={"command_delay_s": 0.17}),
    LiveScenario("delay 0.85 s", car={"command_delay_s": 0.40}),
    LiveScenario("motor 25 % weaker", car={"battery": 0.75}),
    LiveScenario("motor 25 % stronger", car={"battery": 1.25}),
    LiveScenario("steering 20 % weaker", car={"right_lock_radius_m": 0.12}),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rc_autodrive.sim.livetest", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.live.yaml")
    ap.add_argument("--board", action="append", help="white_1, pink_1, board_1217 (default: white_1 and pink_1)")
    ap.add_argument("--only", default="", help="run scenarios whose name contains this")
    ap.add_argument("--laps", type=float, default=2.0)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--video", default="", help="folder for driver-view videos")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    ok = True
    for name in args.board or ["white_1", "pink_1"]:
        board = Board.load(name, cfg.lane)
        bcfg = cfg          # the pilot knows only the config's lane range, not this board's
        for sc in STANDARD:
            if args.only not in sc.name:
                continue
            for seed in range(args.seeds):
                sc2 = replace(sc, seed=seed)
                vid = None
                if args.video:
                    Path(args.video).mkdir(parents=True, exist_ok=True)
                    vid = Path(args.video) / f"{name}_{sc.name.replace(' ', '_')}_{seed}.mp4"
                r = run_live(bcfg, board, sc2, args.laps, video=vid)
                ok &= r.ok
                print(r.line() + f"  [{r.wall_s:.0f} s]", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
