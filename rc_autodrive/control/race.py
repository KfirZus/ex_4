"""Race state: mode, 60-second timer and the operator's speed settings.

SRS 4.6 and 4.7. Thread-safe because keys come from the UI thread while the
control loop reads the speeds.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from rc_autodrive.config import RaceConfig
from rc_autodrive.models import Mode

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RaceSnapshot:
    mode: Mode
    time_left_s: float
    straight_speed: int
    turn_speed: int


class RaceState:
    def __init__(self, cfg: RaceConfig) -> None:
        self._cfg = cfg
        self._lock = threading.Lock()
        self._mode = Mode.WAITING
        self._started_at: float | None = None
        self._straight = cfg.straight_speed
        self._turn = cfg.turn_speed
        self._load_speeds()

    # -- speeds (FR-21..24) ----------------------------------------------------
    def _load_speeds(self) -> None:
        path = Path(self._cfg.speeds_file)
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            straight = int(data["straight_speed"])
            turn = int(data["turn_speed"])
        except (ValueError, KeyError, TypeError) as exc:
            log.warning("ignoring bad speeds file", extra={"error": str(exc)})
            return
        self._straight = min(100, max(0, straight))
        self._turn = min(self._straight, max(0, turn))

    def _save_speeds(self) -> None:
        payload = {"straight_speed": self._straight, "turn_speed": self._turn}
        try:
            Path(self._cfg.speeds_file).write_text(json.dumps(payload), encoding="utf-8")
        except OSError as exc:
            log.warning("could not save speeds", extra={"error": str(exc)})

    def adjust_straight(self, steps: int) -> None:
        with self._lock:
            self._straight = min(100, max(0, self._straight + steps * self._cfg.speed_step))
            self._turn = min(self._turn, self._straight)  # FR-23
            self._save_speeds()

    def adjust_turn(self, steps: int) -> None:
        with self._lock:
            self._turn = min(self._straight, max(0, self._turn + steps * self._cfg.speed_step))
            self._save_speeds()

    def set_speeds(self, straight: int | None = None, turn: int | None = None) -> None:
        """Set the speeds directly (web sliders). Turn speed never above straight (FR-23)."""
        with self._lock:
            if straight is not None:
                self._straight = min(100, max(0, int(straight)))
            if turn is not None:
                self._turn = int(turn)
            self._turn = min(self._straight, max(0, self._turn))
            self._save_speeds()

    # -- mode and timer (FR-25..29)----------------------------------------------
    def start_race(self, now: float | None = None) -> None:
        with self._lock:
            self._mode = Mode.AUTO
            self._started_at = time.monotonic() if now is None else now

    def set_mode(self, mode: Mode) -> None:
        with self._lock:
            self._mode = mode

    def toggle_manual(self) -> Mode:
        """M key. During a race: auto <-> manual (the race timer keeps running).

        Before a race or after a stop: enter free manual driving with no race
        timer, and M again goes back to waiting. Without this the operator
        could not drive by hand before pressing G.
        """
        with self._lock:
            if self._mode is Mode.AUTO:
                self._mode = Mode.MANUAL
            elif self._mode is Mode.MANUAL:
                self._mode = Mode.AUTO if self._started_at is not None else Mode.WAITING
            else:  # WAITING or STOPPED
                self._mode = Mode.MANUAL
                self._started_at = None  # free driving: no race timer
            return self._mode

    @property
    def race_running(self) -> bool:
        with self._lock:
            return self._started_at is not None and self._mode in (Mode.AUTO, Mode.MANUAL)

    def timer_expired(self, now: float | None = None) -> bool:
        with self._lock:
            if self._started_at is None or self._mode not in (Mode.AUTO, Mode.MANUAL):
                return False
            if self._cfg.duration_s <= 0:
                return False                  # no time limit (test drives)
            now = time.monotonic() if now is None else now
            return now - self._started_at >= self._cfg.duration_s

    def snapshot(self, now: float | None = None) -> RaceSnapshot:
        with self._lock:
            now = time.monotonic() if now is None else now
            if self._cfg.duration_s <= 0:
                left = math.inf
            elif self._started_at is None:
                left = self._cfg.duration_s
            else:
                left = max(0.0, self._cfg.duration_s - (now - self._started_at))
            return RaceSnapshot(self._mode, left, self._straight, self._turn)
