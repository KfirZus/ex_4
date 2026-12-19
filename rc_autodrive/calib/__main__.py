"""Calibration drive (milestone 4).

Drive all six parts in one go (start, roll, speed, turns, sharp, repeat):

    python -m rc_autodrive.calib run

The window tells you what to do: put the car at the bottom of the board's long
left straight, on the middle line, pointing up the lane, and press G. The car
drives one part and stops; put it back at the start and press G for the next.
X stops the car at any time. After the last part the numbers are worked out
and saved as runs/<time>/calib_result.txt (with camera.mp4, log.csv and
calib_plan.json in the same folder).

One part only: ``run --part speed``. Analyze again later:

    python -m rc_autodrive.calib analyze runs/<time> [runs/<time2> ...]
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

from rc_autodrive.config import Backend, ConfigError, load_config
from rc_autodrive.logging_setup import setup_logging

log = logging.getLogger("rc_autodrive.calib")


def main(argv: list[str] | None = None) -> int:
    from rc_autodrive.calib.plan import PARTS, CalibrationPilot, default_plan, plan_length_s

    ap = argparse.ArgumentParser(prog="python -m rc_autodrive.calib", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="drive the calibration (all parts, or one with --part)")
    run.add_argument("--part", choices=PARTS, help="only this part (default: all six)")
    run.add_argument("--config", default="config.center.yaml")
    run.add_argument("--backend", choices=[b.value for b in Backend])
    run.add_argument("--headless", action="store_true",
                     help="sim tests: start at once, go on to the next part by itself")
    run.add_argument("--base", type=float, default=None,
                     help="throttle %% that just starts the car (default: what the start part found)")
    an = sub.add_parser("analyze", help="work out the car's numbers from part runs")
    an.add_argument("runs", nargs="+")
    an.add_argument("--config", default="config.center.yaml")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    if args.cmd == "analyze":
        from rc_autodrive.calib.analyze import analyze, load_run
        recs = []
        for d in args.runs:
            print(f"reading {d} ...", flush=True)
            recs.append(load_run(d, cfg.camera))
        res = analyze(recs, cfg.simcar)
        text = res.report() + "\n\n" + res.simcar_yaml(cfg.simcar)
        print(text)
        out = Path(args.runs[0]) / "calib_result.txt"
        out.write_text(text, encoding="utf-8")
        print(f"saved {out}")
        return 0

    if args.backend:
        cfg = replace(cfg, backend=Backend(args.backend))
    cfg = replace(cfg, race=replace(cfg.race, duration_s=0.0),
                  logging=replace(cfg.logging, record_camera=True))
    setup_logging(cfg.logging.level, cfg.logging.json)
    from rc_autodrive.app import App
    import json
    from rc_autodrive.calib.plan import STATE_FILE, CalibrationRun
    state_dir = Path(cfg.logging.record_dir)
    parts = (args.part,) if args.part else PARTS
    base = args.base
    if base is None and "start" not in parts:
        state = state_dir / STATE_FILE
        if not state.exists():
            print("run the start part first (it finds the throttle that starts the car), "
                  "or give --base", file=sys.stderr)
            return 2
        base = float(json.loads(state.read_text(encoding="utf-8"))["start_pct"])
    pilot = CalibrationRun(parts, base, state_dir=state_dir, auto_next=args.headless)
    app = App(cfg, pilot=pilot, cfg_path=args.config)
    pilot.run_dir = app.recorder.run_dir
    print(f"calibration: {', '.join(parts)}. "
          + ("" if args.headless else "Follow the yellow text in the window: put the car at the "
             "start, press G; X stops the car at any time; Q quits."))
    try:
        if args.headless:
            summary = app.run_headless(sum(plan_length_s(default_plan((p,), base or 38.0))
                                           for p in parts) + 15.0)
        else:
            summary = app.run_window()
    except ConnectionError as exc:
        print(f"could not connect to the car: {exc}", file=sys.stderr)
        return 1
    run_dir = app.recorder.run_dir
    if not pilot.driven:
        print(f"no part was driven ({run_dir})")
        return 1
    done = pilot.parts[: pilot.index + 1]
    print(f"saved {run_dir}: parts driven: {', '.join(done)}"
          + ("" if pilot.finished else "  (stopped before the end)"))
    if pilot.base is not None:
        print(f"the car starts rolling at {pilot.base:.0f} %")
    from rc_autodrive.calib.analyze import analyze, load_run
    print("working out the numbers ...", flush=True)
    res = analyze(load_run(run_dir, cfg.camera), cfg.simcar)
    text = res.report() + "\n\n" + res.simcar_yaml(cfg.simcar)
    print(text)
    (run_dir / "calib_result.txt").write_text(text, encoding="utf-8")
    print(f"saved {run_dir / 'calib_result.txt'}")
    return 0 if summary else 1

if __name__ == "__main__":
    sys.exit(main())
