"""Replay a recorded FPV video through the real detector and pilot.

    python -m rc_autodrive.replay video.mp4 --config config.paper.yaml
    python -m rc_autodrive.replay video.mp4 --config config.paper.yaml --no-window

Each frame is resized like the car's stream and given to the same LanePilot
the car uses. The window shows the detected line (yellow), the near point
(green), the look-ahead point (red) and the steering and speed it would
send. An overlay video and a CSV are saved to runs/replay_<name>_<time>/.

Open loop: the video was already recorded, so the pilot's commands do not
change what the camera sees. This tests line detection and the commands it
would give, not whether the car would stay in the lane (use the simulator
for that).

Keys: SPACE pause / resume, . next frame while paused, Q or ESC quit.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

from rc_autodrive.config import ConfigError, load_config
from rc_autodrive.control.lane_pilot import LanePilot
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.models import FarStrip, Frame, Mode
from rc_autodrive.telemetry.overlay import draw_overlay


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Replay an FPV video through the pilot (open loop)")
    ap.add_argument("video", help="path to an .mp4 (or any file OpenCV can read)")
    ap.add_argument("--config", default="config.paper.yaml", help="profile (default config.paper.yaml)")
    ap.add_argument("--no-window", action="store_true", help="no window: just save and print the summary")
    ap.add_argument("--no-save", action="store_true", help="do not write the overlay video and CSV")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"cannot open video: {args.video}", file=sys.stderr)
        return 2
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    w, h = cfg.timing.processing_size
    pilot = LanePilot(cfg.pilot, cfg.camera, cfg.car)
    race = RaceSnapshot(Mode.AUTO, 1e9, cfg.race.straight_speed, cfg.race.turn_speed)

    out_dir = writer = csv_file = csv_out = None
    if not args.no_save:
        out_dir = Path(cfg.logging.record_dir) / f"replay_{Path(args.video).stem}_{time.strftime('%Y%m%d_%H%M%S')}"
        out_dir.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out_dir / "overlay.mp4"), cv2.VideoWriter.fourcc(*"mp4v"),
                                 fps, (w * 2, h * 2))
        csv_file = (out_dir / "log.csv").open("w", newline="", encoding="utf-8")
        csv_out = csv.writer(csv_file)
        csv_out.writerow(["time_s", "frame", "line_found", "wheel", "speed"])

    index = found = 0
    paused = False
    try:
        while True:
            ok, raw = cap.read()
            if not ok:
                break
            index += 1
            t = index / fps
            image = cv2.resize(raw, (w, h), interpolation=cv2.INTER_AREA)  # like the car stream (FR-2)
            out = pilot.decide(Frame(image, index, t, far=FarStrip(raw, 0, (raw.shape[1], raw.shape[0]))), race, now=t)
            found += out.line_found
            status = "line" if out.line_found else ("GUARDRAIL" if out.debug.get("edge") else "NO LINE")
            view = draw_overlay(image, out.geometry, out.command,
                                [f"frame {index}/{total}  t {t:5.1f}s  {status}",
                                 "SPACE pause  . step  Q quit"], debug=out.debug)
            if writer is not None and csv_out is not None:
                writer.write(view)
                csv_out.writerow([f"{t:.3f}", index, int(out.line_found),
                                  f"{out.command.steering:.1f}", f"{out.command.speed:.1f}"])
            if args.no_window:
                continue
            cv2.imshow("RC Auto-Driver replay", view)
            delay = max(1, int(1000 / fps))
            while True:
                key = cv2.waitKey(0 if paused else delay) & 0xFF
                if key in (ord("q"), 27):
                    return _finish(index, found, out_dir)
                if key == ord(" "):
                    paused = not paused
                    if paused:
                        continue
                break  # next frame (also ".", or timeout while playing)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if csv_file is not None:
            csv_file.close()
        if not args.no_window:
            cv2.destroyAllWindows()
    return _finish(index, found, out_dir)


def _finish(frames: int, found: int, out_dir: Path | None) -> int:
    pct = 100.0 * found / frames if frames else 0.0
    print(f"frames {frames}  line found {found} ({pct:.0f}%)")
    if out_dir is not None:
        print(f"saved overlay video and CSV to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
