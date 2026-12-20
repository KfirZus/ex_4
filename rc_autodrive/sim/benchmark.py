"""Benchmark: drive the pilot in the simulator, faster than real time.

    python -m rc_autodrive.sim.benchmark                    # default track, 60 s
    python -m rc_autodrive.sim.benchmark --track oval --video

Reports laps in the time limit, time outside the boundaries, mean and max
distance from the center line, and mean speed (SRS BEN-1). With --video it
also writes the overlay video and the CSV (time, frame, wheel, speed) for the
run (SRS REC-3).
"""

from __future__ import annotations

import argparse
import collections
import csv
import time
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from rc_autodrive.config import AppConfig, load_config
from rc_autodrive.control.pilot import make_pilot
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.models import DriveCommand, Frame, Mode
from rc_autodrive.sim.world import Score, SimWorld
from rc_autodrive.telemetry.overlay import draw_overlay


@dataclass
class BenchResult:
    track: str
    score: Score
    frames: int
    out_dir: Path | None

    def row(self) -> str:
        s = self.score
        best = min(s.lap_times) if s.lap_times else float("nan")
        return (f"{self.track:<10} laps {s.laps:>2}  best lap {best:5.2f}s  "
                f"off-track {s.out_of_lane_s:4.1f}s  mean offset {s.mean_offset_m * 100:4.1f}cm  "
                f"max offset {s.max_offset_m * 100:4.1f}cm  mean speed {s.mean_speed_mps:4.2f}m/s")


def run(cfg: AppConfig, duration_s: float = 60.0, video_dir: Path | None = None,
        stop_on_exit: bool = False, seed: int = 0) -> BenchResult:
    world = SimWorld(cfg)
    pilot = make_pilot(cfg.pilot, cfg.camera, cfg.car)
    race = RaceSnapshot(Mode.AUTO, duration_s, cfg.race.straight_speed, cfg.race.turn_speed)
    fps, phys = cfg.sim.fps, cfg.sim.physics_hz
    dt = 1.0 / phys
    steps_per_frame = max(1, round(phys / fps))
    in_flight: collections.deque[tuple[float, Frame]] = collections.deque()

    writer_raw = writer_ovl = None
    csv_file = None
    csv_out = None
    if video_dir is not None:
        video_dir.mkdir(parents=True, exist_ok=True)
        w, h = cfg.timing.processing_size
        fourcc = cv2.VideoWriter.fourcc(*"mp4v")
        writer_raw = cv2.VideoWriter(str(video_dir / "original.mp4"), fourcc, fps, (w, h))
        writer_ovl = cv2.VideoWriter(str(video_dir / "overlay.mp4"), fourcc, fps, (w * 2, h * 2))
        csv_file = (video_dir / "log.csv").open("w", newline="", encoding="utf-8")
        csv_out = csv.writer(csv_file)
        csv_out.writerow(["time_s", "frame", "wheel", "speed"])

    index = 0
    command = DriveCommand.neutral()
    rng = np.random.default_rng(seed)
    try:
        while world.time_s < duration_s:
            image = world.render()
            if rng.random() >= cfg.sim.frame_drop:
                due = world.time_s + cfg.sim.video_delay_s + rng.uniform(0.0, cfg.sim.video_jitter_s)
                due = max(due, in_flight[-1][0] if in_flight else 0.0)   # frames stay in order
                in_flight.append((due, Frame(image, index, due)))
            index += 1
            while in_flight and in_flight[0][0] <= world.time_s + 1e-9:
                _, frame = in_flight.popleft()
                out = pilot.decide(frame, race, now=world.time_s)
                command = out.command
                world.send(command)
                if writer_ovl is not None and writer_raw is not None and csv_out is not None:
                    writer_raw.write(frame.image)
                    extra = [f"lap {world.score.laps}  t {world.time_s:5.1f}s",
                             f"slope {out.debug.get('slope', 0.0):+.2f}"]
                    writer_ovl.write(draw_overlay(frame.image, out.geometry, command, extra))
                    csv_out.writerow([f"{world.time_s:.3f}", frame.index,
                                      f"{command.steering:.1f}", f"{command.speed:.1f}"])
            for _ in range(steps_per_frame):
                world.step(dt)
            if stop_on_exit and world.out_of_lane:
                break
    finally:
        for wr in (writer_raw, writer_ovl):
            if wr is not None:
                wr.release()
        if csv_file is not None:
            csv_file.close()
    return BenchResult(cfg.sim.track, world.score, index, video_dir)


# How far the real car may differ from the model (DonkeyCar-style robustness test:
# the Donkey simulator adds artificial latency; sim-to-real work randomizes the
# dynamics and the image too). Each run draws one value from each range.
RANDOM_RANGES: dict[str, tuple[float, float]] = {
    "real_speed_factor": (0.6, 1.6),       # battery full / tired
    "real_steer_left": (0.8, 1.2),         # steering lock, each side on its own
    "real_steer_right": (0.8, 1.2),
    "video_jitter_s": (0.0, 0.08),         # WiFi video delay that varies frame to frame
    "frame_drop": (0.0, 0.1),
    "light": (0.7, 1.25),                  # exposure
    "camera_pitch_offset_deg": (-2.0, 2.0),
    "camera_height_scale": (0.9, 1.1),
}


def randomized(cfg: AppConfig, runs: int, duration_s: float, seed: int = 0,
               ) -> list[tuple[dict[str, float], BenchResult]]:
    """Drive ``runs`` cars that each differ from the model in a random way."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(runs):
        params = {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in RANDOM_RANGES.items()}
        run_cfg = replace(cfg, sim=replace(cfg.sim, **params))
        out.append((params, run(run_cfg, duration_s, stop_on_exit=True, seed=seed + i)))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Simulator benchmark (SRS BEN-1)")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--track", action="append", help="track name or .yaml (repeatable)")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--video", action="store_true", help="save original + overlay video and CSV")
    ap.add_argument("--randomize", type=int, default=0, metavar="N",
                    help="N runs, each with a car that differs from the model (speed, steering, "
                         "delay jitter, dropped frames, light, camera tilt): how robust is the pilot")
    args = ap.parse_args(argv)
    base = load_config(args.config)
    tracks = args.track or [base.sim.track]
    if args.randomize:
        for name in tracks:
            cfg = replace(base, sim=replace(base.sim, track=name))
            results = randomized(cfg, args.randomize, args.duration)
            for params, res in results:
                ok = "ok " if res.score.out_of_lane_s == 0 and res.score.time_s >= args.duration - 0.1 else "OFF"
                print(ok, res.row(), " ".join(f"{k}={v:.2f}" for k, v in params.items()))
            passed = sum(r.score.out_of_lane_s == 0 and r.score.time_s >= args.duration - 0.1 for _, r in results)
            print(f"{name}: {passed}/{len(results)} stayed on the track for {args.duration:.0f} s")
        return 0
    for name in tracks:
        cfg = replace(base, sim=replace(base.sim, track=name))
        out_dir = Path(base.logging.record_dir) / f"bench_{time.strftime('%Y%m%d_%H%M%S')}_{Path(name).stem}" if args.video else None
        t0 = time.monotonic()
        result = run(cfg, args.duration, out_dir)
        print(result.row() + f"   ({time.monotonic() - t0:.1f}s wall)")
        if out_dir is not None:
            print(f"  saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
