"""The calibration drive (milestone 4): a fixed list of moves the car drives by itself.

Each move starts from a standstill: hold one steering and throttle for a set
time, then throttle 0 and wheel centered for ``rest_s`` so the car coasts to a
stop and the camera settles. The camera video and the command log are all the
analysis needs (``calib/analyze.py``).

Run it on the board, one part at a time, with the car put back at the start of
the long left straight between parts: each part stays under about 60 cm, so
it fits on the board. (The tile floor is no good for this: the camera sees
almost no texture there, only glare and the car's own lights.) The turn parts
zig-zag, right then left, so the car keeps its heading and stays on the board.

* ``start``  - lowest throttle that starts the car from a stop (stiction)
* ``roll``   - lowest throttle that keeps it rolling once moving
* ``speed``  - speed per throttle, coasting, the delay
* ``turns``  - turn strength at 10, 20 and 30 % of the wheel, both sides
* ``sharp``  - the same at 45, 65 and 100 %
* ``repeat`` - the same moves again, for the spread between moves
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from rc_autodrive.control.pilot import PilotOutput
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.models import DriveCommand, Frame, Mode

PARTS = ("start", "roll", "speed", "turns", "sharp", "repeat")
TURN_THROTTLE = 45.0


@dataclass(frozen=True)
class Move:
    part: str
    name: str
    steering: float           # 0..100, 50 = straight
    throttle: float           # %
    hold_s: float
    then_throttle: float = 0.0   # roll test: a second, lower throttle ...
    then_s: float = 0.0          # ... held this long before the stop
    rest_s: float = 1.8


def steer(pct_right: float) -> float:
    """Steering command for a share of full lock (+ right, - left)."""
    return 50.0 + pct_right / 2.0


START_STEPS = tuple(range(24, 46, 2))   # start test throttles, lowest first
STATE_FILE = "calib_state.json"         # the start part saves the found throttle here


def default_plan(parts: tuple[str, ...] = PARTS, base: float = 38.0) -> list[Move]:
    """The moves of the given parts. ``base`` is the throttle that just starts the car
    from a stop (found by the ``start`` part); the other parts drive a few % above it.

    Lesson (2026-12-18 17:20 real run): fixed throttles from older measurements were
    far too strong for a fresh battery on this board (the car rolled at 34 %, ran off
    the board at 40 %). Everything is now relative to the car's own starting throttle.
    """
    b = float(base)
    # the lowest throttle that moves the car only creeps (stick-slip, 2026-12-18 18:18 run:
    # 3-6 cm per move at +3 %, too little to see a turn); +5 % rolls steadily
    go = b + 5.0
    moves: list[Move] = []
    if "start" in parts:
        # lowest first; the pilot ends the part right after the first move that moved
        moves += [Move("start", f"start {p:.0f}%", 50, float(p), 0.6, rest_s=1.6)
                  for p in START_STEPS]
    if "roll" in parts:
        moves += [Move("roll", f"roll {go:.0f}->{b - d:.0f}%", 50, go, 0.35, b - d, 0.6)
                  for d in (3.0, 6.0, 10.0)]
    if "speed" in parts:
        moves += [Move("speed", f"speed {b + d:.0f}%", 50, b + d, h)
                  for d, h in ((0.0, 0.7), (3.0, 0.55), (6.0, 0.45), (10.0, 0.35))]
    for part, sizes in (("turns", (10, 20, 30)), ("sharp", (45, 65, 100))):
        if part in parts:
            for pct in sizes:
                moves.append(Move(part, f"right {pct}%", steer(pct), go, 0.5))
                moves.append(Move(part, f"left {pct}%", steer(-pct), go, 0.5))
    if "repeat" in parts:
        for k in range(3):
            moves.append(Move("repeat", f"straight {go:.0f}% #{k + 1}", 50, go, 0.5))
        for k in range(2):
            moves.append(Move("repeat", f"right 30% #{k + 1}", steer(30), go, 0.5))
            moves.append(Move("repeat", f"left 30% #{k + 1}", steer(-30), go, 0.5))
    return moves


def plan_length_s(moves: list[Move], lead_s: float = 1.0) -> float:
    return lead_s + sum(m.hold_s + m.then_s + m.rest_s for m in moves)


@dataclass(frozen=True)
class Step:
    """One command of the plan, from ``t0_s`` after the start."""

    t0_s: float
    move: int            # index into the plan, -1 = rest before the first move
    command: DriveCommand


def schedule(moves: list[Move], lead_s: float = 1.0) -> list[Step]:
    steps = [Step(0.0, -1, DriveCommand.neutral())]
    t = lead_s
    for i, m in enumerate(moves):
        steps.append(Step(t, i, DriveCommand(m.steering, m.throttle)))
        t += m.hold_s
        if m.then_s > 0:
            steps.append(Step(t, i, DriveCommand(m.steering, m.then_throttle)))
            t += m.then_s
        steps.append(Step(t, i, DriveCommand(50.0, 0.0)))
        t += m.rest_s
    steps.append(Step(t, len(moves), DriveCommand.neutral()))
    return steps


class CalibrationPilot:
    """Drives the plan by the clock once the race starts (press G); ignores the camera.

    The control loop logs every command it sends with the frame it answered, so
    the run's log.csv plus camera.mp4 is the whole record. The plan itself is
    saved next to them as calib_plan.json.
    """

    def __init__(self, moves: list[Move], clock: Callable[[], float] = time.monotonic,
                 save_dir: Path | None = None, stop_on_motion: bool | None = None,
                 motion_diff: float = 3.0) -> None:
        self.moves = moves
        self.steps = schedule(moves)
        self._clock = clock
        self._t0: float | None = None
        self._save_dir = save_dir
        self.done = False
        # the start part: stop after the first move the camera saw move
        self.stop_on_motion = (all(m.part == "start" for m in moves)
                               if stop_on_motion is None else stop_on_motion)
        self._motion_diff = motion_diff
        self._go_view = None
        self._checked: set[int] = set()
        self._end_after: int | None = None
        self.started_at_pct: float | None = None

    def save(self, run_dir: Path) -> None:
        (run_dir / "calib_plan.json").write_text(json.dumps({
            "moves": [asdict(m) for m in self.moves],
            "length_s": plan_length_s(self.moves)}, indent=1), encoding="utf-8")

    def decide(self, frame: Frame, race: RaceSnapshot) -> PilotOutput:
        if race.mode is not Mode.AUTO:
            self._t0 = None
            return PilotOutput(DriveCommand.neutral())
        now = self._clock()
        if self._t0 is None:
            self._t0 = now
        t = now - self._t0
        k = 0
        for j, s in enumerate(self.steps):
            if s.t0_s <= t:
                k = j
            else:
                break
        step = self.steps[k]
        if self.stop_on_motion:
            step = self._watch_motion(frame, k, t)
        if self._end_after is not None and step.move > self._end_after:
            step = Step(step.t0_s, len(self.moves), DriveCommand.neutral())
        self.done = step.move >= len(self.moves)
        return PilotOutput(step.command, debug={"calib_move": float(step.move), "calib_t": t})

    def _view(self, frame: Frame):
        import cv2
        import numpy as np
        img = frame.image
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        g = g[g.shape[0] // 2:]                     # the floor only: people move in the room
        return cv2.resize(g, (80, 20), interpolation=cv2.INTER_AREA).astype(np.float32)

    def _watch_motion(self, frame: Frame, k: int, t: float) -> Step:
        """Start part: remember the floor at each go; at the end of the rest after it,
        compare. The first move that changed the floor is the starting throttle."""
        step = self.steps[k]
        if step.move < 0 or step.move >= len(self.moves):
            return step
        m = self.moves[step.move]
        if step.command.speed > 0 and self._go_view is None:
            self._go_view = (step.move, self._view(frame))
        nxt = self.steps[k + 1].t0_s if k + 1 < len(self.steps) else None
        resting = step.command.speed == 0 and nxt is not None and nxt - t < 0.3
        if resting and self._go_view is not None and self._go_view[0] == step.move \
                and step.move not in self._checked:
            import numpy as np
            self._checked.add(step.move)
            diff = float(np.mean(np.abs(self._view(frame) - self._go_view[1])))
            self._go_view = None
            if diff > self._motion_diff and self._end_after is None:
                self._end_after = step.move
                self.started_at_pct = m.throttle
                if self._save_dir is not None:
                    self._save_state()
        return step

    def _save_state(self) -> None:
        assert self._save_dir is not None
        (self._save_dir / STATE_FILE).write_text(json.dumps(
            {"start_pct": self.started_at_pct, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}),
            encoding="utf-8")


class CalibrationRun:
    """All parts in one go: drive a part, stop, ask the operator to put the car back at
    the start, wait for G, drive the next part. One run folder holds everything; the
    moves actually driven are written to calib_plan.json after each part.

    ``start`` comes first and finds the throttle that starts the car; the other parts
    are built from it when they begin.
    """

    WHERE = "Put the car at the bottom of the long left straight, on the middle line,"

    def __init__(self, parts: tuple[str, ...] = PARTS, base: float | None = None,
                 run_dir: Path | None = None, state_dir: Path | None = None,
                 clock: Callable[[], float] = time.monotonic, auto_next: bool = False) -> None:
        parts = tuple(p for p in PARTS if p in parts)   # always in the standard order
        if base is None and "start" not in parts:
            raise ValueError("without the start part, give the starting throttle (base)")
        self.parts = parts
        self.base = base
        self.run_dir = run_dir
        self.state_dir = state_dir
        self._clock = clock
        self._auto_next = auto_next
        self.index = -1                      # part being driven; -1 = not started
        self.current: CalibrationPilot | None = None
        self.driven: list[Move] = []
        self.finished = False
        self._done_at: float | None = None
        self.banner = (f"Calibration: {len(parts)} parts ({', '.join(parts)}).\n"
                       f"{self.WHERE}\npointing up the lane. Press G for part 1: {parts[0]}.")

    @property
    def moves(self) -> list[Move]:
        return self.driven

    def save(self, run_dir: Path) -> None:
        (run_dir / "calib_plan.json").write_text(json.dumps({
            "moves": [asdict(m) for m in self.driven], "parts": list(self.parts),
            "start_pct": self.base}, indent=1), encoding="utf-8")

    def on_start(self) -> None:
        """G pressed: begin the next part (ignored while a part is still driving)."""
        if self.current is not None and not self.current.done:
            return
        if self.index + 1 >= len(self.parts):
            return
        self.index += 1
        part = self.parts[self.index]
        moves = default_plan((part,), self.base if self.base is not None else 38.0)
        self.current = CalibrationPilot(moves, clock=self._clock, save_dir=self.state_dir)
        self._done_at = None
        self.banner = ""

    def decide(self, frame: Frame, race: RaceSnapshot) -> PilotOutput:
        if self.current is None or self.current.done and self._done_at is not None:
            if self._auto_next and self._done_at is not None and \
                    self._clock() - self._done_at > 1.0 and race.mode is Mode.AUTO:
                self.on_start()
            if (self.index + 1 >= len(self.parts) and self._done_at is not None
                    and self._clock() - self._done_at > 2.0):
                self.finished = True                  # the last part's coasting is recorded
            if self.current is None or self.current.done:
                return PilotOutput(DriveCommand.neutral(), debug={"calib_part": float(self.index)})
        out = self.current.decide(frame, race)
        if self.current.done and self._done_at is None:
            self._part_done()
        return out

    def _part_done(self) -> None:
        cur = self.current
        assert cur is not None
        moves = cur.moves
        if cur.started_at_pct is not None:       # the start part: only the moves driven
            self.base = cur.started_at_pct
            k = next(i for i, m in enumerate(moves) if m.throttle == cur.started_at_pct)
            moves = moves[: k + 1]
        self.driven += moves
        if self.run_dir is not None:
            self.save(self.run_dir)
        self._done_at = self._clock()
        part = self.parts[self.index]
        if part == "start" and cur.started_at_pct is None:
            self.banner = ("The camera saw no start up to 44 %.\n"
                           "Is the car on and on the board? Press Q.")
            self.parts = self.parts[: self.index + 1]
            return
        if self.index + 1 >= len(self.parts):
            self.banner = "All parts done. Working out the numbers..."
            return
        nxt = self.parts[self.index + 1]
        found = f" (car starts at {self.base:.0f} %)" if part == "start" else ""
        self.banner = (f"Part {self.index + 1}/{len(self.parts)} '{part}' done{found}.\n"
                       f"{self.WHERE}\npointing up the lane. Press G for '{nxt}'.")
