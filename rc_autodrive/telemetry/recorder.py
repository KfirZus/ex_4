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
           "pilot_ms")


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

    def write(self, *, frame: int, wheel: float, speed: float, mode: str,
              frame_age_ms: float, proc_ms: float, line_found: bool,
              pilot_ms: float = 0.0) -> None:
        with self._lock:
            self._writer.writerow((
                f"{time.monotonic() - self._t0:.3f}", frame, f"{wheel:.1f}", f"{speed:.1f}",
                mode, f"{frame_age_ms:.1f}", f"{proc_ms:.2f}", int(line_found),
                f"{pilot_ms:.2f}",
            ))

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
