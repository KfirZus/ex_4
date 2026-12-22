"""CSV run log (SRS REC-3): one row per processed frame.

Columns ``time_s, frame, wheel, speed`` are the ones the assignment asks for;
the rest help tuning and the latency checks (NFR-14).
"""

from __future__ import annotations

import csv
import json
import threading
import time
from pathlib import Path
from typing import Any, TextIO

COLUMNS = ("time_s", "frame", "wheel", "speed", "mode", "frame_age_ms", "proc_ms", "line_found",
           "pilot_ms", "phase", "level", "offset_cm", "heading_deg", "stops", "trip")
# pilot debug values that get their own column (others are left out of the CSV)
DEBUG_COLUMNS = ("phase", "level", "offset_cm", "heading_deg", "stops")

STOP_COLUMNS = ("time_s", "stop", "frame", "level", "offset_cm", "heading_deg", "half_width_cm",
                "steering", "throttle", "hold_s", "distance_cm", "curvature", "target_x_cm",
                "target_y_cm", "cycle_s", "reasons")


class CsvRecorder:
    def __init__(self, record_dir: str | Path) -> None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(record_dir) / stamp
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "log.csv"
        self._file: TextIO = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(COLUMNS)
        self._lock = threading.Lock()
        self._t0 = time.monotonic()

        self._stops: Any = None
        self._stop_file: TextIO | None = None

    def write(self, *, frame: int, wheel: float, speed: float, mode: str,
              frame_age_ms: float, proc_ms: float, line_found: bool,
              pilot_ms: float = 0.0, debug: dict[str, float] | None = None,
              trip: str = "") -> None:
        """One frame. ``debug``: the pilot's numbers (phase, level, ...); ``trip``: why the
        watchdog stopped the car, if it has."""
        d = debug or {}

        def num(k: str) -> str:
            v = d.get(k)
            return "" if v is None else f"{v:.2f}"
        with self._lock:
            self._writer.writerow((
                f"{time.monotonic() - self._t0:.3f}", frame, f"{wheel:.1f}", f"{speed:.1f}",
                mode, f"{frame_age_ms:.1f}", f"{proc_ms:.2f}", int(line_found),
                f"{pilot_ms:.2f}", *(num(k) for k in DEBUG_COLUMNS), trip,
            ))

    def write_stop(self, rec: Any, frame: int) -> None:
        """One row per stop of the stop-and-go pilot (stops.csv): what it saw and did."""
        def f(v: Any, scale: float = 1.0, nd: int = 2) -> str:
            return "" if v is None else f"{v * scale:.{nd}f}"
        m, tg = rec.move, rec.target
        row = (f"{time.monotonic() - self._t0:.3f}", rec.index, frame,
               getattr(rec.level, "name", str(rec.level)), f(rec.offset_m, 100), f(rec.heading_deg, 1, 1),
               f(rec.w, 100), f(m.steering if m else None, 1, 1), f(m.throttle if m else None, 1, 0),
               f(m.hold_s if m else None), f(m.distance_m if m else None, 100, 1),
               f(m.curvature if m else None), f(tg[0] if tg else None, 100, 1),
               f(tg[1] if tg else None, 100, 1), f(rec.cycle_s), " | ".join(rec.reasons))
        with self._lock:
            if self._stop_file is None:
                self._stop_file = (self.run_dir / "stops.csv").open("w", newline="", encoding="utf-8")
                self._stops = csv.writer(self._stop_file)
                self._stops.writerow(STOP_COLUMNS)
            self._stops.writerow(row)
            self._stop_file.flush()

    def write_meta(self, meta: dict[str, Any]) -> None:
        """Save what this run was (pilot, config file and its hash, backend) as meta.json.

        Lesson: on the old branch five pilot modes shared one log format and runs
        could not be told apart afterwards.
        """
        (self.run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str),
                                                encoding="utf-8")

    def close(self) -> None:
        with self._lock:
            self._file.close()
            if self._stop_file is not None:
                self._stop_file.close()
