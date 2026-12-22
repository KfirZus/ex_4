"""Replay a recorded run through the live lane finder, offline, and score it.

    python -m rc_autodrive.perception.replay runs/20261220_213142
    python -m rc_autodrive.perception.replay runs/20261220_213142 --video runs/replay_213142.mp4
    python -m rc_autodrive.perception.replay runs/A runs/B --step 2 --all

It reads the run's camera.mp4 frame by frame, as the car saw it, and runs the same
LiveLaneFinder the live pilot uses. Each frame starts from the lane of the frame before
(as live; the car's motion between frames is not applied, it moves < 1 cm per frame).
Only frames where the log says the car was in AUTO are scored unless ``--all``.

Scores (the gates in the 2026-12-20 line-recognition report):

* lane seen 10 / 15 cm or more ahead (share of scored frames),
* jumps: the lane's offset at 10 cm ahead moving > 2.5 cm from one frame to the next,
* time per frame (median, 95th percentile) on this computer.

``--video`` writes an overlay: green middle, blue left side, red right side, the
board mask's floor tinted.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from rc_autodrive.config import load_config
from rc_autodrive.perception.live_lane import LaneTrack, LiveLaneFinder, _model, _Sampler

JUMP_M = 0.025


@dataclass
class ReplayScore:
    run: str
    frames: int = 0
    reach: list[float] = field(default_factory=list)
    ms: list[float] = field(default_factory=list)
    jumps: int = 0

    def line(self) -> str:
        r = np.array(self.reach) if self.reach else np.zeros(1)
        ms = np.array(self.ms) if self.ms else np.zeros(1)
        return (f"{self.run:28s} frames {self.frames:5d} | found {np.mean(r > 0):4.0%}  "
                f"10cm+ {np.mean(r >= 0.10):4.0%}  15cm+ {np.mean(r >= 0.15):4.0%}  "
                f"reach med {np.median(r) * 100:4.0f} cm | jumps {self.jumps} "
                f"({100.0 * self.jumps / max(self.frames, 1):.1f}/100) | "
                f"ms med {np.median(ms):5.1f} p95 {np.percentile(ms, 95):5.1f}")


def _auto_frames(run: Path) -> set[int] | None:
    log = run / "log.csv"
    if not log.exists():
        return None
    out: set[int] = set()
    with log.open() as f:
        for row in csv.DictReader(f):
            if row.get("mode") == "auto":
                out.add(int(row["frame"]))
    return out


def _offset_at(track: LaneTrack, x: float = 0.10) -> float | None:
    if not track.ok:
        return None
    c = track.center
    i = int(np.argmin(np.abs(c[:, 0] - x)))
    return float(c[i, 1]) if abs(c[i, 0] - x) < 0.02 else None


def _draw(img: np.ndarray, finder: LiveLaneFinder, track: LaneTrack, text: str) -> np.ndarray:
    h, w = img.shape[:2]
    m = _model(finder.camera, w, h)
    out = img.copy()
    sm = _Sampler(m, img)
    if sm.board is not None:
        fl = cv2.resize((~sm.board).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        out[fl] = (0.6 * out[fl] + 0.4 * np.array([0, 0, 160])).astype(np.uint8)
    for pts, col in ((track.center, (0, 200, 0)), (track.side_left, (255, 0, 0)), (track.side_right, (0, 0, 255))):
        if len(pts):
            uv, ok = m.ground_to_pixel(pts)
            for (u, v), k in zip(uv, ok):
                if k:
                    cv2.circle(out, (int(u), int(v)), 4, col, -1)
    cv2.putText(out, text, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return out


def replay(run: Path, cfg_path: str, step: int = 1, all_frames: bool = False,
           video: Path | None = None) -> ReplayScore:
    cfg = load_config(cfg_path)
    lc = cfg.live
    finder = LiveLaneFinder(cfg.camera, cfg.lane, lc.line_contrast, lc.view_far_m,
                            middle_gap_max_m=lc.middle_gap_max_m)
    auto = None if all_frames else _auto_frames(run)
    cap = cv2.VideoCapture(str(run / "camera.mp4"))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {run / 'camera.mp4'}")
    score = ReplayScore(run.name)
    writer = None
    prior: LaneTrack | None = None
    last_off: float | None = None
    idx = -1
    while True:
        ok, img = cap.read()
        if not ok:
            break
        idx += 1
        if idx % step:
            continue
        if auto is not None and idx not in auto:
            prior, last_off = None, None
            continue
        t0 = time.perf_counter()
        track = finder.find(img, prior)
        ms = (time.perf_counter() - t0) * 1000.0
        score.frames += 1
        score.reach.append(track.reach_m if track.ok else 0.0)
        score.ms.append(ms)
        off = _offset_at(track)
        if off is not None and last_off is not None and abs(off - last_off) > JUMP_M:
            score.jumps += 1
        last_off = off if off is not None else last_off
        prior = track if track.ok else None
        if video is not None:
            if writer is None:
                video.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25.0 / step,
                                         (img.shape[1] // 2, img.shape[0] // 2))
            o = _draw(img, finder, track, f"f{idx} reach {track.reach_m * 100:.0f} cm {ms:.0f} ms")
            writer.write(cv2.resize(o, (img.shape[1] // 2, img.shape[0] // 2)))
    if writer is not None:
        writer.release()
    return score


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rc_autodrive.perception.replay", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders (with camera.mp4 and log.csv)")
    ap.add_argument("--config", default="config.live.yaml")
    ap.add_argument("--step", type=int, default=1, help="score every Nth frame")
    ap.add_argument("--all", action="store_true", help="score all frames, not only AUTO")
    ap.add_argument("--video", default="", help="overlay video path (one run) or folder (several)")
    args = ap.parse_args(argv)
    for r in args.runs:
        run = Path(r)
        vid = None
        if args.video:
            v = Path(args.video)
            vid = v if (len(args.runs) == 1 and v.suffix) else v / f"replay_{run.name}.mp4"
        print(replay(run, args.config, args.step, args.all, vid).line(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
