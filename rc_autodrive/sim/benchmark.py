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

from rc_autodrive.config import AppConfig, load_config
from rc_autodrive.control.lane_pilot import LanePilot
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.models import DriveCommand, Frame, Mode
from rc_autodrive.sim.topview import TopView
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
        stop_on_exit: bool = False) -> BenchResult:
    world = SimWorld(cfg)
    if cfg.step.enabled:
        from rc_autodrive.control.step_pilot import StepPilot
        pilot = StepPilot(cfg.pilot, cfg.step, cfg.camera, cfg.car, timed_settle=True)
    else:
        pilot = LanePilot(cfg.pilot, cfg.camera, cfg.car)
    race = RaceSnapshot(Mode.AUTO, duration_s, cfg.race.straight_speed, cfg.race.turn_speed)
    fps, phys = cfg.sim.fps, cfg.sim.physics_hz
    dt = 1.0 / phys
    steps_per_frame = max(1, round(phys / fps))
    in_flight: collections.deque[tuple[float, Frame]] = collections.deque()

    writer_raw = writer_ovl = writer_top = None
    top = None
    csv_file = None
    csv_out = None
    if video_dir is not None:
        video_dir.mkdir(parents=True, exist_ok=True)
        w, h = cfg.timing.processing_size
        fourcc = cv2.VideoWriter.fourcc(*"mp4v")
        writer_raw = cv2.VideoWriter(str(video_dir / "original.mp4"), fourcc, fps, (w, h))
        writer_ovl = cv2.VideoWriter(str(video_dir / "overlay.mp4"), fourcc, fps, (w * 2, h * 2))
        veh = world.vehicle
        top = TopView(world.track, car_length_m=veh.length_m if veh else None,
                      car_width_m=veh.width_m if veh else None)
        writer_top = cv2.VideoWriter(str(video_dir / "top.mp4"), fourcc, fps, top.size)   # overhead view
        csv_file = (video_dir / "log.csv").open("w", newline="", encoding="utf-8")
        csv_out = csv.writer(csv_file)
        csv_out.writerow(["time_s", "frame", "wheel", "speed"])

    index = 0
    command = DriveCommand.neutral()
    try:
        while world.time_s < duration_s:
            image = world.render()
            in_flight.append((world.time_s + cfg.sim.video_delay_s,
                              Frame(image, index, world.time_s + cfg.sim.video_delay_s, far=world.render_far())))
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
                    writer_ovl.write(draw_overlay(frame.image, out.geometry, command, extra, debug=out.debug))
                    csv_out.writerow([f"{world.time_s:.3f}", frame.index,
                                      f"{command.steering:.1f}", f"{command.speed:.1f}"])
            if writer_top is not None and top is not None:
                st = world.car.state
                writer_top.write(top.render(st.x, st.y, st.yaw, world.out_of_lane,
                                            f"lap {world.score.laps}  t {world.time_s:5.1f}s"))
            for _ in range(steps_per_frame):
                world.step(dt)
            if stop_on_exit and world.out_of_lane:
                break
    finally:
        for wr in (writer_raw, writer_ovl, writer_top):
            if wr is not None:
                wr.release()
        if csv_file is not None:
            csv_file.close()
    return BenchResult(cfg.sim.track, world.score, index, video_dir)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Simulator benchmark (SRS BEN-1)")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--track", action="append", help="track name or .yaml (repeatable)")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--step", action="store_true", help="drive with the stop-and-go pilot (step.enabled)")
    ap.add_argument("--video", action="store_true",
                    help="save the car camera (original + overlay), an overhead video (top.mp4) and CSV")
    args = ap.parse_args(argv)
    base = load_config(args.config)
    if args.step:
        base = replace(base, step=replace(base.step, enabled=True))
    tracks = args.track or [base.sim.track]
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
