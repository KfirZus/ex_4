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
    parser.add_argument("--config", default="config.paper.yaml",
                        help="profile (default config.paper.yaml, the real course tracks; "
                             "config.yaml is the dark-road simulator profile)")
    parser.add_argument("--backend", choices=[b.value for b in Backend],
                        help="override the backend in config.yaml")
    parser.add_argument("--headless", action="store_true",
                        help="no window; start the race at once and run for --duration s")
    parser.add_argument("--duration", type=float, default=5.0, help="headless run time, s")
    parser.add_argument("--step", action="store_true",
                        help="stop-and-go pilot: look while standing, drive a stretch, stop (same as step.enabled)")
    parser.add_argument("--track", help="simulator track, overrides sim.track (e.g. white_1, paper_hairpin)")
    parser.add_argument("--web", nargs="?", type=int, const=8000, metavar="PORT",
                        help="run the one-page web console instead of the OpenCV window "
                             "(default port 8000, opens the browser)")
    parser.add_argument("--web-host", default="127.0.0.1",
                        help="address the web console listens on; 0.0.0.0 lets a phone on the "
                             "same WiFi drive too (default: this laptop only)")
    parser.add_argument("--no-browser", action="store_true", help="with --web: do not open a browser")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    from dataclasses import replace
    if args.backend:
        cfg = replace(cfg, backend=Backend(args.backend))
    if args.step:
        cfg = replace(cfg, step=replace(cfg.step, enabled=True))
    if args.track:
        cfg = replace(cfg, sim=replace(cfg.sim, track=args.track))
    setup_logging(cfg.logging.level, cfg.logging.json)
    log.info("config", extra={
        "file": args.config, "backend": cfg.backend.value, "lines": cfg.pilot.line_color,
        "steering": cfg.pilot.steering_law,
        "image": f"{cfg.timing.processing_size[0]}x{cfg.timing.processing_size[1]}"})

    from rc_autodrive.app import App
    try:
        app = App(cfg)
    except NotImplementedError as exc:
        log.error(str(exc))
        return 2
    try:
        if args.headless:
            summary = app.run_headless(args.duration)
        elif args.web is not None:
            summary = app.run_web(args.web_host, args.web, open_browser=not args.no_browser)
        else:
            summary = app.run_window()
    except ConnectionError as exc:
        log.error("could not connect to the car")
        print(exc, file=sys.stderr)
        return 1
    log.info("run finished", extra={
        "frames": summary.processed, "stale_skipped": summary.skipped_stale,
        "stop_reason": summary.trip.value if summary.trip else None, "csv": summary.log_path,
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
