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
    parser.add_argument("--driver", choices=["lane", "live"], default="lane",
                        help="lane: the first continuous lane pilot from main; live: the fast "
                             "non-stop run that steers from the camera only (middle and side lines, "
                             "delay compensated; use config.live.yaml)")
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
        pilot = None
        if args.driver == "live":
            from rc_autodrive.control.live_pilot import LivePilot
            pilot = LivePilot(cfg)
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
    stats = getattr(pilot, "stats", None)
    if stats is not None and hasattr(stats, "seen"):
        print(f"live run: lane seen in {stats.seen} of {stats.frames} frames, "
              f"{stats.memory} on the remembered lane, {stats.stops} stops, "
              f"{stats.jumps_rejected} jumping lanes not believed")
    log.info("run finished", extra={
        "frames": summary.processed, "stale_skipped": summary.skipped_stale,
        "stop_reason": summary.trip.value if summary.trip else None, "csv": summary.log_path,
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
