"""Run the fast non-stop pilot in the simulator on a recorded map.

    python -m rc_autodrive.sim.fastrun [--map board_1217_sim] [--laps 2] [--seed 0]

Records the board first if the map file is missing. Prints lap times and how far the
car strayed from the middle line; exits 1 if it left the board.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rc_autodrive.config import load_config
from rc_autodrive.control.fast import FastPilot
from rc_autodrive.sim.scenarios import Scenario, run
from rc_autodrive.world.board import Board
from rc_autodrive.world.mapping import BoardMap

MAPS = Path(__file__).resolve().parents[2] / "maps"


def fast_run(cfg, board: Board, board_map: BoardMap, laps: float = 2.0, seed: int = 0,
             start_s: float = 0.05, video: Path | None = None, **car):
    pilots = []

    def make(c, clock):
        p = FastPilot(c, board_map, clock)
        pilots.append(p)
        return p

    sc = Scenario("fast", start_s, seconds=60.0 * laps, seed=seed, car=car)
    res = run(cfg, board, sc, make, video=video, until_laps=laps)
    return res, pilots[0]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rc_autodrive.sim.fastrun", description=__doc__)
    ap.add_argument("--config", default="config.center.yaml")
    ap.add_argument("--map", default="board_1217_sim")
    ap.add_argument("--laps", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", type=Path, default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    board = Board.load(cfg.sim.board or "board_1217", cfg.lane)
    path = MAPS / f"{args.map}.json"
    if not path.exists():
        from rc_autodrive.sim.record import record
        rec, _, _ = record(cfg, board, 200, args.seed, args.map)
        if rec.map is None:
            print("recording the board failed")
            return 1
    board_map = BoardMap.load(path)
    res, pilot = fast_run(cfg, board, board_map, args.laps, args.seed, video=args.video)
    print(res.line())
    st = pilot.stats
    print(f"fixes {st.fixes}, rejected {st.rejected}" + (f"; fell back: {st.fallback}" if st.fallback else ""))
    return 0 if res.off_board_at is None else 1


if __name__ == "__main__":
    sys.exit(main())
