"""Web console: the operator window as one local web page.

``python -m rc_autodrive --web`` serves it from this process (standard
library only, no internet needed: the laptop is often on the car's WiFi).
Works the same for the real car and the simulator.

  /             the page (static/index.html, no CDN assets)
  /video.mjpg   the camera with the lane overlay (MJPEG)
  /map.mjpg     simulator only: the board from above with the car
  /api/state    status + new per-frame samples (``?since=<seq>``), polled ~10 Hz
  /api/action   start, stop, mode, center, snapshot, reset_sim, quit
  /api/speeds   {"straight": 38, "turn": 37}
  /api/keys     manual driving keys held in the browser: {"keys": ["w", "a"]}
  /run.csv      this run's CSV log

Every operator action is run on the main thread (like the OpenCV keys were),
so the app keeps one thread touching the race state and the manual driver.
Manual keys are a dead man's switch: the browser re-sends the held keys every
0.1 s, and a key counts as released 0.4 s after the last update, so a closed
tab or a dropped connection lets go of the throttle.
"""

from __future__ import annotations

import collections
import json
import logging
import math
import queue
import threading
import time
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

import cv2

from rc_autodrive.manual_drive import ManualDriver
from rc_autodrive.models import STEERING_STRAIGHT, DriveCommand, Mode

if TYPE_CHECKING:
    from rc_autodrive.app import App

log = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"
KEY_TIMEOUT_S = 0.4          # browser key state older than this = released (dead man's switch)
JPEG_QUALITY = 75
MAP_FPS = 10.0
SIDE_FORGET = 0.995          # left/right turn-gain averages: about the last 200 measured frames
SIDE_MIN_RATE = math.radians(5.0)   # only frames where the model expects a real turn
LOST_LOG_FRAMES = 5          # line missing this many frames in a row = an event in the log


class WebKeyHold:
    """Held driving keys as reported by the browser (same interface as ``KeyHold``)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held: frozenset[str] = frozenset()
        self._t = 0.0

    def set_keys(self, keys: set[str], now: float | None = None) -> None:
        with self._lock:
            self._held = frozenset(k for k in keys if k in ("w", "a", "s", "d", " "))
            self._t = time.monotonic() if now is None else now

    def press(self, ch: str, now: float | None = None) -> None:   # KeyHold interface; unused
        pass

    def release_all(self) -> None:
        with self._lock:
            self._held = frozenset()

    def held(self, ch: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            return ch in self._held and now - self._t < KEY_TIMEOUT_S

    def snapshot(self) -> list[str]:
        now = time.monotonic()
        with self._lock:
            return sorted(self._held) if now - self._t < KEY_TIMEOUT_S else []


def _num(x: Any, nd: int = 3) -> float | None:
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


class Telemetry:
    """Per-frame samples for the charts, plus a short event log. Fed from the main thread."""

    def __init__(self, app: "App", maxlen: int = 3000) -> None:
        self._app = app
        self._lock = threading.Lock()
        self.samples: collections.deque[dict[str, Any]] = collections.deque(maxlen=maxlen)
        self.events: collections.deque[dict[str, Any]] = collections.deque(maxlen=200)
        self.seq = 0
        self.event_seq = 0
        self._t0 = time.monotonic()
        self._last_processed = -1
        self._last_arrival: float | None = None
        self._last_mode: Mode | None = None
        self._last_trip: Any = None
        self._lost_frames = 0
        self._lost_since = 0.0
        self._lost_logged = False
        self._side = {1: [0.0, 0.0], -1: [0.0, 0.0]}   # left (+1) / right (-1): [num, den]

    def event(self, text: str, level: str = "info") -> None:
        with self._lock:
            self.event_seq += 1
            self.events.append({"seq": self.event_seq, "t": round(time.monotonic() - self._t0, 2),
                                "text": text, "level": level})

    def poll(self) -> None:
        app = self._app
        race = app.race.snapshot()
        if race.mode is not self._last_mode:
            if self._last_mode is not None:
                self.event(f"mode: {race.mode.value}")
            self._last_mode = race.mode
        trip = app.watchdog.tripped
        if trip != self._last_trip:
            if trip is not None:
                self.event(f"STOPPED: {trip.value}", "bad")
            self._last_trip = trip

        status = app.loop.status
        if status.frame is None or status.processed == self._last_processed:
            return
        self._last_processed = status.processed
        frame, out, sent = status.frame, status.pilot, status.command
        dt_ms = None if self._last_arrival is None else (frame.arrived_at - self._last_arrival) * 1000.0
        self._last_arrival = frame.arrived_at
        stall_gap = app.cfg.pilot.stall_gap_s
        if dt_ms is not None and stall_gap > 0 and dt_ms > stall_gap * 1000.0:
            self.event(f"camera stall: {dt_ms:.0f} ms between frames", "warn")

        debug = out.debug if out else {}
        found = bool(out and out.line_found)
        edge = bool(debug.get("edge"))
        # Debounced: a loss is logged once it lasts LOST_LOG_FRAMES frames, so a
        # flickering line does not flood the log.
        if found:
            if self._lost_logged and race.mode is Mode.AUTO:
                self.event(f"line back after {frame.arrived_at - self._lost_since:.1f} s")
            self._lost_frames, self._lost_logged = 0, False
        else:
            if self._lost_frames == 0:
                self._lost_since = frame.arrived_at
            self._lost_frames += 1
            if self._lost_frames == LOST_LOG_FRAMES and race.mode is Mode.AUTO:
                self._lost_logged = True
                self.event("line lost, steering by the guardrail" if edge else "line lost", "warn")

        rm, rr = debug.get("rate_model"), debug.get("rate_meas")
        if race.mode is Mode.AUTO and rm is not None and rr is not None and abs(rm) > SIDE_MIN_RATE:
            acc = self._side[1 if rm > 0 else -1]
            acc[0] = SIDE_FORGET * acc[0] + rr * rm
            acc[1] = SIDE_FORGET * acc[1] + rm * rm
        power = debug.get("power")
        v_model = app.cfg.car.speed_mps(sent.speed)
        sample: dict[str, Any] = {
            "t": round(frame.arrived_at - self._t0, 3),
            "i": frame.index,
            "st": round(sent.steering, 1),
            "sp": round(sent.speed, 1),
            "age": round(status.frame_age_ms, 1),
            "proc": round(status.proc_ms, 1),
            "dt": None if dt_ms is None else round(dt_ms, 1),
            "lf": 1 if found else 0,
            "edge": 1 if edge else 0,
            "pw": _num(power, 2),
            "gs": _num(getattr(app.pilot, "speed_scale", None), 2),
            "rm": None if rm is None else round(math.degrees(rm), 1),
            "rr": None if rr is None else round(math.degrees(rr), 1),
            "vm": round(v_model, 4),
            "ve": None if power is None else round(v_model * float(power), 4),
            "mode": race.mode.value,
        }
        truth = sim_truth(app)
        if truth:
            sample.update(truth)
        with self._lock:
            self.seq += 1
            sample["seq"] = self.seq
            self.samples.append(sample)

    def side_gains(self) -> dict[str, float | None]:
        def g(side: int) -> float | None:
            num, den = self._side[side]
            return round(num / den, 2) if den > 0.05 else None
        return {"left": g(1), "right": g(-1)}

    def since(self, seq: int, event_seq: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        with self._lock:
            samples = [s for s in self.samples if s["seq"] > seq] if seq < self.seq else []
            events = [e for e in self.events if e["seq"] > event_seq]
        return samples, events

    def recent(self, seconds: float) -> list[dict[str, Any]]:
        with self._lock:
            if not self.samples:
                return []
            t_end = self.samples[-1]["t"]
            return [s for s in self.samples if s["t"] >= t_end - seconds]


def sim_truth(app: "App") -> dict[str, float] | None:
    """The sim car's true speed and turn rate (the real car has nothing like it)."""
    world = getattr(app.camera, "world", None)
    lock = getattr(app.camera, "lock", None)
    if world is None or lock is None:
        return None
    with lock:
        st = world.car.state
        rate = st.speed_mps / world.car.cfg.wheelbase_m * math.tan(st.wheel_rad)
        return {"sv": round(st.speed_mps, 4), "sr": round(math.degrees(rate), 1),
                "off": 1 if world.out_of_lane else 0}


class JpegCache:
    """Encode each picture once, however many browser tabs watch it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: Any = None
        self._jpg: bytes | None = None

    def get(self, key: Any, render: Callable[[], Any]) -> bytes | None:
        with self._lock:
            if key != self._key:
                img = render()
                if img is None:
                    return self._jpg
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if ok:
                    self._key, self._jpg = key, buf.tobytes()
            return self._jpg


class WebConsole:
    def __init__(self, app: "App", host: str = "127.0.0.1", port: int = 8000) -> None:
        self.app = app
        self.keys = WebKeyHold()
        app.manual_driver = ManualDriver(self.keys)   # type: ignore[arg-type]
        self.telemetry = Telemetry(app)
        self.quit_requested = threading.Event()
        self._actions: queue.Queue[tuple[Callable[[], Any], dict[str, Any], threading.Event]] = queue.Queue()
        self._video = JpegCache()
        self._map = JpegCache()
        self._topview: Any = None
        self._topview_lock = threading.Lock()
        handler = type("Handler", (_Handler,), {"console": self})
        self.httpd = ThreadingHTTPServer((host, port), handler)
        self.httpd.daemon_threads = True
        self.url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{self.httpd.server_address[1]}/"
        self._thread: threading.Thread | None = None

    # -- lifecycle --------------------------------------------------------------
    def start(self) -> None:
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="web", daemon=True)
        self._thread.start()
        log.info("web console", extra={"url": self.url})

    def stop(self) -> None:
        self.quit_requested.set()
        self.httpd.shutdown()
        self.httpd.server_close()

    def tick(self) -> None:
        """Main thread, every ~15 ms: run queued actions, manual driving, telemetry."""
        while True:
            try:
                fn, result, done = self._actions.get_nowait()
            except queue.Empty:
                break
            try:
                result["value"] = fn()
            except Exception as exc:          # report to the page, keep driving safely
                log.exception("web action failed")
                result["error"] = str(exc)
            done.set()
        self.app.tick_manual()
        self.telemetry.poll()

    def call(self, fn: Callable[[], Any], timeout_s: float = 2.0) -> dict[str, Any]:
        result: dict[str, Any] = {}
        done = threading.Event()
        self._actions.put((fn, result, done))
        if not done.wait(timeout_s):
            result["error"] = "main loop busy"
        return result

    # -- actions ------------------------------------------------------------------
    def action(self, name: str) -> dict[str, Any]:
        app = self.app
        if name == "stop":
            # Straight from this thread too: an e-stop must not wait behind anything.
            app.emergency_stop()
            self.telemetry.event("emergency stop (web)", "bad")
            return self.call(lambda: None)
        if name == "quit":
            app.emergency_stop()
            self.quit_requested.set()
            return {"value": "bye"}
        actions: dict[str, Callable[[], Any]] = {
            "start": app.start_race,
            "mode": lambda: app.toggle_manual().value,
            "center": lambda: app.loop.set_manual(DriveCommand(STEERING_STRAIGHT, app.loop.manual.speed)),
            "snapshot": app._screenshot,
            "reset_sim": self._reset_sim,
            "speed_up": lambda: app.race.adjust_straight(1),
            "speed_down": lambda: app.race.adjust_straight(-1),
            "turn_up": lambda: app.race.adjust_turn(1),
            "turn_down": lambda: app.race.adjust_turn(-1),
        }
        fn = actions.get(name)
        if fn is None:
            return {"error": f"unknown action {name!r}"}
        if name in ("start", "mode", "reset_sim"):
            self.telemetry.event(f"{name} (web)")
        return self.call(fn)

    def _reset_sim(self) -> str:
        world = getattr(self.app.camera, "world", None)
        if world is None:
            raise RuntimeError("reset works in the simulator only")
        from rc_autodrive.sim.car_model import CarState
        with self.app.camera.lock:
            x, y, yaw = world.track.start_pose()
            world.car.state = CarState(x, y, yaw)
            world._progress_idx, _ = world.track.nearest(x, y)
            world._dist_since_lap = 0.0
        with self._topview_lock:
            if self._topview is not None:
                self._topview.trail.clear()
        return "car back at the start"

    # -- pictures -------------------------------------------------------------------
    def video_jpeg(self) -> tuple[int, bytes | None]:
        status = self.app.loop.status
        if status.frame is None:
            return -1, None

        def render() -> Any:
            from rc_autodrive.telemetry.overlay import draw_overlay
            out = status.pilot
            return draw_overlay(status.frame.image, out.geometry if out else None, status.command,
                                None, debug=out.debug if out else None)
        return status.frame.index, self._video.get(status.frame.index, render)

    def map_jpeg(self) -> bytes | None:
        world = getattr(self.app.camera, "world", None)
        if world is None:
            return None

        def render() -> Any:
            from rc_autodrive.sim.topview import TopView
            with self._topview_lock:
                if self._topview is None:
                    v = world.vehicle
                    self._topview = TopView(world.track, car_length_m=v.length_m if v else None,
                                            car_width_m=v.width_m if v else None)
                with self.app.camera.lock:
                    st = world.car.state
                    x, y, yaw, off = st.x, st.y, st.yaw, world.out_of_lane
                if len(self._topview.trail) > 4000:
                    del self._topview.trail[:1000]
                return self._topview.render(x, y, yaw, off)
        return self._map.get(int(time.monotonic() * MAP_FPS), render)

    # -- state ------------------------------------------------------------------------
    def state(self, since: int, event_since: int) -> dict[str, Any]:
        app, cfg = self.app, self.app.cfg
        race = app.race.snapshot()
        status = app.loop.status
        samples, events = self.telemetry.since(since, event_since)
        recent = self.telemetry.recent(2.0)
        latest = app.camera.buffer.latest()
        fps = None
        if len(recent) >= 2 and recent[-1]["t"] > recent[0]["t"]:
            fps = (len(recent) - 1) / (recent[-1]["t"] - recent[0]["t"])
        auto = [s for s in recent if s["mode"] == "auto"] or recent
        line_rate = sum(s["lf"] for s in auto) / len(auto) if auto else None
        power = next((s["pw"] for s in reversed(self.telemetry.samples) if s.get("pw") is not None), None) \
            if self.telemetry.samples else None
        battery = None
        if power is not None and cfg.backend.value != "sim":
            lo, hi = cfg.pilot.battery_power_empty, cfg.pilot.battery_power_full
            battery = min(1.0, max(0.0, (power - lo) / max(1e-6, hi - lo)))
        lines: list[str] = []
        for source in (app.camera, app.drive):
            fn = getattr(source, "status_lines", None)
            if callable(fn):
                lines += fn()
        manual = app.loop.manual
        free = race.mode is Mode.MANUAL and not app.race.race_running
        return {
            "seq": self.telemetry.seq,
            "event_seq": self.telemetry.event_seq,
            "samples": samples,
            "events": events,
            "status": {
                "mode": race.mode.value,
                "free_drive": free,
                "time_left": _num(race.time_left_s, 1),
                "straight": race.straight_speed,
                "turn": race.turn_speed,
                "tripped": app.watchdog.tripped.value if app.watchdog.tripped else None,
                "armed": app.watchdog.armed,
                "backend": cfg.backend.value,
                "track": cfg.sim.track if cfg.backend.value == "sim" else None,
                "is_sim": getattr(app.camera, "world", None) is not None,
                "frame_live_ms": None if latest is None else round((time.monotonic() - latest.arrived_at) * 1000),
                "fps": _num(fps, 1),
                "line_rate": _num(line_rate, 2),
                "processed": status.processed,
                "stale_skipped": status.skipped_stale,
                "power": power,
                "battery": _num(battery, 2),
                "governor": _num(getattr(app.pilot, "speed_scale", None), 2),
                "side_gain": self.telemetry.side_gains(),
                "latency_cfg_s": cfg.pilot.latency_s,
                "max_frame_age_ms": cfg.timing.max_frame_age_ms,
                "stall_gap_s": cfg.pilot.stall_gap_s,
                "lines": lines,
                "cmd": {"steering": round(status.command.steering, 1), "speed": round(status.command.speed, 1)},
                "manual": {"steering": round(manual.steering, 1), "speed": round(manual.speed, 1)},
                "keys": self.keys.snapshot(),
                "max_steer_deg": cfg.car.max_steer_deg,
                "v_straight": round(cfg.car.speed_mps(race.straight_speed), 3),
                "v_turn": round(cfg.car.speed_mps(race.turn_speed), 3),
                "csv": str(app.recorder.path),
            },
        }


class _Handler(BaseHTTPRequestHandler):
    console: WebConsole
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:   # keep the console quiet
        log.debug("web " + fmt, *args)

    # -- helpers --------------------------------------------------------------
    def _send(self, body: bytes, ctype: str, code: int = 200, extra: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: Any, code: int = 200) -> None:
        self._send(json.dumps(obj).encode(), "application/json", code)

    def _body(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        try:
            data = json.loads(self.rfile.read(n))
        except json.JSONDecodeError:
            return {}
        return data if isinstance(data, dict) else {}

    # -- routes -----------------------------------------------------------------
    def do_GET(self) -> None:
        url = urlparse(self.path)
        c = self.console
        if url.path in ("/", "/index.html"):
            self._send((STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/state":
            q = parse_qs(url.query)
            since = int(q.get("since", ["0"])[0] or 0)
            ev = int(q.get("ev", ["0"])[0] or 0)
            self._json(c.state(since, ev))
        elif url.path == "/video.mjpg":
            self._mjpeg(lambda: c.video_jpeg(), 1.0 / 60)
        elif url.path == "/map.mjpg":
            if getattr(c.app.camera, "world", None) is None:
                self._send(b"simulator only", "text/plain", 404)
                return
            self._mjpeg(lambda: (int(time.monotonic() * MAP_FPS), c.map_jpeg()), 1.0 / (2 * MAP_FPS))
        elif url.path == "/frame.jpg":
            _, jpg = c.video_jpeg()
            if jpg is None:
                self._send(b"no frame yet", "text/plain", 503)
            else:
                self._send(jpg, "image/jpeg")
        elif url.path == "/run.csv":
            c.app.recorder.flush()
            self._send(Path(c.app.recorder.path).read_bytes(), "text/csv",
                       extra={"Content-Disposition": "attachment; filename=run_log.csv"})
        else:
            self._send(b"not found", "text/plain", 404)

    def do_POST(self) -> None:
        url = urlparse(self.path)
        c = self.console
        body = self._body()
        if url.path == "/api/action":
            self._json(c.action(str(body.get("action", ""))))
        elif url.path == "/api/speeds":
            def apply() -> None:
                c.app.race.set_speeds(body.get("straight"), body.get("turn"))
            self._json(c.call(apply))
        elif url.path == "/api/keys":
            keys = body.get("keys") or []
            c.keys.set_keys({str(k).lower() for k in keys if isinstance(k, str)})
            self._json({"ok": True})
        else:
            self._json({"error": "not found"}, 404)

    def _mjpeg(self, get: Callable[[], tuple[Any, bytes | None]], poll_s: float) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        last = None
        try:
            while not self.console.quit_requested.is_set():
                key, jpg = get()
                if jpg is None or key == last:
                    time.sleep(poll_s)
                    continue
                last = key
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        self.close_connection = True
