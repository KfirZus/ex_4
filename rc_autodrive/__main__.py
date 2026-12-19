"""Command line entry point: ``python -m rc_autodrive``."""

from __future__ import annotations

import argparse
import logging
import sys

from rc_autodrive.config import Backend, ConfigError, load_config
from rc_autodrive.logging_setup import setup_logging

log = logging.getLogger("rc_autodrive")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RC Auto-Driver (Ex4)")
    parser.add_argument("--config", default="config.yaml", help="path to config.yaml")
    parser.add_argument("--backend", choices=[b.value for b in Backend],
                        help="override the backend in config.yaml")
    parser.add_argument("--headless", action="store_true",
                        help="no window; start the race at once and run for --duration s")
    parser.add_argument("--duration", type=float, default=5.0, help="headless run time, s")
    parser.add_argument("--driver", choices=["lane", "stop-and-go", "record", "fast"], default="lane",
                        help="lane: the old continuous lane pilot; stop-and-go: drive in short "
                             "measured steps along the middle line, looking at still frames; "
                             "record: a stop-and-go lap that maps the board into maps/<--map>.json; "
                             "fast: a non-stop run on that map (start where the recording started)")
    parser.add_argument("--map", default="board", help="map name for --driver record / fast")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if args.backend:
        from dataclasses import replace
        cfg = replace(cfg, backend=Backend(args.backend))
    setup_logging(cfg.logging.level, cfg.logging.json)

    from rc_autodrive.app import App
    try:
        pilot = recorder = None
        if args.driver == "stop-and-go":
            from rc_autodrive.control.stepper import StopAndGoPilot
            pilot = StopAndGoPilot(cfg)
        elif args.driver == "record":
            from rc_autodrive.control.stepper import StopAndGoPilot
            from rc_autodrive.perception.birdseye import view_for
            from rc_autodrive.world.mapping import BoardRecorder, recording_config
            cfg = recording_config(cfg)
            pilot = StopAndGoPilot(cfg)
            recorder = BoardRecorder(lambda img: view_for(cfg.camera, img), name=args.map)
            recorder.attach(pilot)
        elif args.driver == "fast":
            from rc_autodrive.control.fast import FastPilot
            from rc_autodrive.world.mapping import BoardMap
            try:
                board_map = BoardMap.load(args.map)
            except FileNotFoundError:
                print(f"no map maps/{args.map}.json: record one first with --driver record "
                      f"--map {args.map}", file=sys.stderr)
                return 2
            pilot = FastPilot(cfg, board_map)
        app = App(cfg, pilot=pilot, cfg_path=args.config)
    except NotImplementedError as exc:
        log.error(str(exc))
        return 2
    try:
        summary = app.run_headless(args.duration) if args.headless else app.run_window()
    except ConnectionError as exc:
        log.error("could not connect to the car")
        print(exc, file=sys.stderr)
        return 1
    if recorder is not None:
        for line in recorder.log or ["the lap did not close: no map saved"]:
            print(line)
    stats = getattr(pilot, "stats", None)
    if stats is not None and hasattr(stats, "fixes"):
        print(f"fast run: {stats.fixes} map fixes, {stats.rejected} rejected"
              + (f"; went on stop-and-go: {stats.fallback}" if stats.fallback else ""))
    log.info("run finished", extra={
        "frames": summary.processed, "stale_skipped": summary.skipped_stale,
        "stop_reason": summary.trip.value if summary.trip else None, "csv": summary.log_path,
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
