"""Record the board in the simulator and check the map against the truth (milestone 12).

    python -m rc_autodrive.sim.record [--seconds 150] [--seed 0] [--name board_1217_sim]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rc_autodrive.config import load_config
from rc_autodrive.perception.birdseye import view_for
from rc_autodrive.sim.scenarios import Scenario, run, stop_and_go
from rc_autodrive.world.board import Board
from rc_autodrive.world.mapping import BoardRecorder, compare, recording_config


def record(cfg, board: Board, seconds: float = 150.0, seed: int = 0, name: str = "board_sim",
           save: bool = True, start_s: float = 0.05):
    cfg = recording_config(cfg)
    rec = BoardRecorder(lambda img: view_for(cfg.camera, img), name=name)

    def make(c, clock):
        p = stop_and_go(c, clock)
        rec.attach(p, save=save)
        return p

    sc = Scenario("record", start_s, seconds=seconds, seed=seed)
    res = run(cfg, board, sc, make)
    return rec, res, board.pose_at(start_s)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rc_autodrive.sim.record", description=__doc__)
    ap.add_argument("--config", default="config.center.yaml")
    ap.add_argument("--seconds", type=float, default=150.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="board_1217_sim")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    board = Board.load(cfg.sim.board or "board_1217", cfg.lane)
    rec, res, start = record(cfg, board, args.seconds, args.seed, args.name)
    print(res.line())
    for line in rec.log:
        print(line)
    if rec.map is None:
        print("the lap did not close")
        return 1
    c = compare(rec.map, board.middle, start)
    print(f"map vs truth: median {c['median_m'] * 100:.2f} cm, p95 {c['p95_m'] * 100:.2f} cm, "
          f"max {c['max_m'] * 100:.2f} cm; lap {c['lap_m']:.3f} m (true {board.length_m:.3f} m)")
    return 0 if c["max_m"] <= 0.02 else 1


if __name__ == "__main__":
    sys.exit(main())
