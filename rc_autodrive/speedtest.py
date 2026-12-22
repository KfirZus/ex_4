"""Speed test: how fast the real car drives at a fixed throttle.

    python -m rc_autodrive.speedtest --config config.live.yaml
    python -m rc_autodrive.speedtest --redo runs/20261221_100000     # type the distances again

Put the car on the board at the start of a straight, press G: it drives straight at one
throttle for a set time and stops by itself. Measure with a ruler how far it went, put it
back, press G for the next run. X stops the car at once; that run is then repeated.
After the last run the window closes and the distances are typed in, in cm.

Each throttle is held for a short and a long time. The start-up and the coasting are the
same in both, so they cancel:  speed = (long - short distance) / (long - short time).
The camera is only used to see when the car starts and stops moving, which gives the
delay between a command and motion in the video.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from rc_autodrive.config import AppConfig, Backend, ConfigError, load_config
from rc_autodrive.control.pilot import PilotOutput
from rc_autodrive.control.primitives import CarModel
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.models import DriveCommand, Frame, Mode

HOLDS_S = {25.0: (1.0, 2.0), 32.0: (0.7, 1.4)}   # short and long throttle time
KICK_S = 0.25           # below the breakaway throttle a stronger push gets the car rolling
SETTLE_S = 2.5          # wait after the throttle goes off: delay + coasting, all on video
MOVING = 0.9            # mean brightness change per frame: still 0.1-0.7, driving 1.2-10 (real runs)
MOVING_WINDOW = 5       # frames, median: the video's own 1-2 frame flickers do not count
MIN_MOVING_FRAMES = 4


@dataclass
class Run:
    throttle: float
    hold_s: float                       # planned
    held_s: float = 0.0                 # really held (commands go out once per frame)
    kick_s: float = 0.0
    delay_s: float | None = None        # command -> motion in the video
    moving_s: float | None = None       # how long the car moved
    distance_cm: float | None = None    # the ruler


def plan(throttles: list[float], repeats: int) -> list[Run]:
    out = []
    for _ in range(repeats):
        for i in (0, 1):
            for thr in throttles:
                out.append(Run(thr, HOLDS_S.get(thr, (0.7, 1.4))[i]))
    return out


class SpeedTestPilot:
    """Drives the planned runs one by one; each starts with G (``on_start``)."""

    def __init__(self, cfg: AppConfig, runs: list[Run],
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.runs = runs
        self.done = 0
        self.finished = False
        self._model = CarModel(cfg.simcar)
        self._breakaway = cfg.simcar.breakaway_pct
        self._steer = self._model.steering_for(0.0)      # straight, with the car's pull taken out
        self._clock = clock
        self._go = False
        self._t0: float | None = None                    # throttle on
        self._off: float | None = None                   # throttle off
        self._f0 = 0
        self._prev: np.ndarray | None = None
        self._change: deque[tuple[int, float]] = deque(maxlen=400)
        self._note = ""

    @property
    def banner(self) -> str:
        if self._t0 is not None:
            return "DRIVING - X stops" if self._off is None else "wait..."
        if self.done >= len(self.runs):
            return "Measure the last run. Done."
        r = self.runs[self.done]
        measure = f"Measure run {self.done}, write it down, put the car back.\n" if self.done else ""
        return f"{self._note}{measure}G = run {self.done + 1} of {len(self.runs)}: {r.throttle:.0f} % for {r.hold_s:.1f} s"

    def on_start(self) -> None:
        if self._t0 is None and self.done < len(self.runs):
            self._go = True

    def decide(self, frame: Frame, race: RaceSnapshot) -> PilotOutput:
        now = self._clock()
        self._watch(frame)
        if race.mode is not Mode.AUTO:
            if self._t0 is not None:
                self._note = "Stopped: this run is repeated.\n"
            self._t0 = self._off = None
            self._go = False
            return PilotOutput(DriveCommand.neutral())
        if self._go:
            self._go, self._note = False, ""
            self._t0, self._off, self._f0 = now, None, frame.index
        if self._t0 is None:
            return PilotOutput(DriveCommand.neutral())
        r = self.runs[self.done]
        t = now - self._t0
        if self._off is None and t < r.hold_s:
            kick = r.throttle < self._breakaway and t < KICK_S
            if kick:
                r.kick_s = KICK_S
            thr = max(r.throttle, self._model.go_throttle) if kick else r.throttle
            return PilotOutput(DriveCommand(self._steer, thr))
        if self._off is None:
            self._off = now
            r.held_s = t
        if now - self._off >= SETTLE_S:
            self._times(r, frame.fps)
            self._t0 = self._off = None
            self.done += 1
            self.finished = self.done >= len(self.runs)
        return PilotOutput(DriveCommand(self._steer, 0.0))

    def _watch(self, frame: Frame) -> None:
        g = cv2.cvtColor(cv2.resize(frame.image, (320, 180), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)
        if self._prev is not None:
            self._change.append((frame.index, float(np.abs(g - self._prev).mean())))
        self._prev = g

    def _times(self, r: Run, fps: float) -> None:
        """When the car moved, from the picture changes since the command."""
        seen = [(i, c) for i, c in self._change if i >= self._f0]
        half = MOVING_WINDOW // 2
        moving = [seen[k][0] for k in range(half, len(seen) - half)
                  if statistics.median(c for _, c in seen[k - half:k + half + 1]) > MOVING]
        if len(moving) >= MIN_MOVING_FRAMES:
            r.delay_s = (moving[0] - self._f0) / fps
            r.moving_s = (moving[-1] - moving[0] + 1) / fps


@dataclass
class Speed:
    throttle: float
    speed_mps: float
    runs: int
    worst_off_cm: float      # the run farthest from the fitted line


def speeds(runs: list[Run]) -> list[Speed]:
    """Per throttle: the slope of distance over throttle time (start-up and coasting cancel)."""
    out = []
    for thr in sorted({r.throttle for r in runs}):
        rs = [r for r in runs if r.throttle == thr and r.distance_cm is not None]
        if len({r.hold_s for r in rs}) < 2:
            continue
        t = np.array([r.held_s for r in rs])
        d = np.array([float(r.distance_cm or 0.0) for r in rs])
        v, c = np.polyfit(t, d, 1)
        out.append(Speed(thr, float(v) / 100.0, len(rs), float(np.abs(v * t + c - d).max())))
    return out


def report(cfg: AppConfig, runs: list[Run]) -> str:
    model = CarModel(cfg.simcar)
    lines = ["", "run  throttle  held   distance  delay   moving"]
    for i, r in enumerate(runs, 1):
        dist = "   -  " if r.distance_cm is None else f"{r.distance_cm:5.1f} "
        lag = "  -  " if r.delay_s is None else f"{r.delay_s:4.2f}s"
        mov = "  -  " if r.moving_s is None else f"{r.moving_s:4.2f}s"
        lines.append(f"{i:3d}   {r.throttle:4.0f} %   {r.held_s:4.2f}s  {dist}cm  {lag}   {mov}")
    lines.append("")
    found = speeds(runs)
    for s in found:
        want = model.speed(s.throttle)
        lines.append(f"{s.throttle:.0f} % throttle: {s.speed_mps * 100:.1f} cm/s real, "
                     f"{want * 100:.1f} in config.live.yaml ({s.speed_mps / want:.1f} x)"
                     f"   [{s.runs} runs, worst {s.worst_off_cm:.1f} cm off]")
        if s.speed_mps <= 0:
            lines.append("   the long runs did not go farther than the short ones: repeat this throttle")
    if not found:
        lines.append("no speed yet: a short and a long distance are needed for each throttle")
    delays = [r.delay_s for r in runs if r.delay_s is not None]
    if delays:
        lines.append(f"command -> motion in the video: {statistics.median(delays):.2f} s "
                     f"({min(delays):.2f}-{max(delays):.2f}), config says {cfg.live.latency_s:.2f} s")
    return "\n".join(lines)


def ask_distances(runs: list[Run], ask: Callable[[str], str] = input) -> None:
    print("\nType the measured distances in cm (Enter = skip this run):")
    for i, r in enumerate(runs, 1):
        if r.held_s <= 0:       # never driven
            continue
        while True:
            try:
                text = ask(f"  run {i} ({r.throttle:.0f} %, {r.hold_s:.1f} s): ").strip()
            except EOFError:
                return
            text = text.replace(",", ".").removesuffix("cm").strip()
            if not text:
                break
            try:
                value = float(text)
            except ValueError:
                value = -1.0
            if 0.0 <= value <= 300.0:
                r.distance_cm = value
                break
            print("  a number in cm, please")


def save(path: Path, runs: list[Run]) -> None:
    path.write_text(json.dumps([asdict(r) for r in runs], indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Measure the car's real speed at fixed throttles")
    p.add_argument("--config", default="config.live.yaml")
    p.add_argument("--backend", choices=[b.value for b in Backend])
    p.add_argument("--throttle", type=float, nargs="+", default=[25.0, 32.0], help="percent")
    p.add_argument("--repeats", type=int, default=2, help="times each throttle and length is driven")
    p.add_argument("--redo", type=Path, help="a finished test's run folder: type its distances again")
    args = p.parse_args(argv)
    if any(not 15.0 <= t <= 40.0 for t in args.throttle) or not 1 <= args.repeats <= 5:
        p.error("throttle must be 15-40 %, repeats 1-5")
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if args.redo:
        out = args.redo / "speedtest.json"
        if not out.exists():
            print(f"no speed test in {args.redo}", file=sys.stderr)
            return 2
        runs = [Run(**r) for r in json.loads(out.read_text(encoding="utf-8"))]
    else:
        from rc_autodrive.app import App
        from rc_autodrive.logging_setup import setup_logging
        if args.backend:
            cfg = replace(cfg, backend=Backend(args.backend))
        # each run is short; the race clock must not end the test in the middle
        cfg = replace(cfg, race=replace(cfg.race, duration_s=0))
        setup_logging(cfg.logging.level, cfg.logging.json)
        runs = plan(args.throttle, args.repeats)
        app = App(cfg, pilot=SpeedTestPilot(cfg, runs), cfg_path=args.config)
        out = app.recorder.run_dir / "speedtest.json"
        try:
            app.run_window()
        except ConnectionError as exc:
            print(exc, file=sys.stderr)
            return 1
        save(out, runs)          # before asking, so a closed terminal loses nothing
        if not any(r.held_s > 0 for r in runs):
            print("no run was driven")
            return 1
    ask_distances(runs)
    save(out, runs)
    print(report(cfg, runs))
    print(f"\nsaved in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
