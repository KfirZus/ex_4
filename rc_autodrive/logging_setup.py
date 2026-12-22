"""Structured logging: key=value text for people, or one JSON object per line."""

from __future__ import annotations

import atexit
import json
import logging
import logging.handlers
import queue
import time
from typing import Any

_RESERVED = set(vars(logging.makeLogRecord({})).keys()) | {"message", "asctime"}


def _extras(record: logging.LogRecord) -> dict[str, Any]:
    return {k: v for k, v in vars(record).items() if k not in _RESERVED}


class KeyValueFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = (f"{time.strftime('%H:%M:%S', time.localtime(record.created))}"
                f".{int(record.msecs):03d} {record.levelname:<7} {record.name}: "
                f"{record.getMessage()}")
        extra = " ".join(f"{k}={v}" for k, v in _extras(record).items())
        out = f"{base} {extra}" if extra else base
        if record.exc_info:
            out += "\n" + self.formatException(record.exc_info)
        return out


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "t": round(record.created, 3), "level": record.levelname,
            "logger": record.name, "msg": record.getMessage(), **_extras(record),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


_listener: logging.handlers.QueueListener | None = None


def _stop_listener() -> None:
    global _listener
    if _listener is not None:
        _listener.stop()
        _listener = None


def setup_logging(level: str = "INFO", as_json: bool = False) -> None:
    """Log lines go through a queue to a writer thread.

    Why: writing to the console can block for seconds on Windows (a click or text
    selection in the console window pauses every write; a busy IDE console is slow).
    Written from the control loop, that froze the loop and the watchdog stopped the
    car (2026-12-17 runs: 1-1.9 s frames, each on a frame that logged a step plan).
    Now the loop only puts the record on a queue.
    """
    global _listener
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter() if as_json else KeyValueFormatter())
    _stop_listener()
    q: queue.SimpleQueue[logging.LogRecord] = queue.SimpleQueue()
    _listener = logging.handlers.QueueListener(q, handler, respect_handler_level=True)
    _listener.start()
    atexit.register(_stop_listener)          # flush what is queued when the program ends
    root = logging.getLogger()
    root.handlers[:] = [logging.handlers.QueueHandler(q)]
    root.setLevel(level.upper())
