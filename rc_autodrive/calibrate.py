"""Measure the real car from its own camera: steering range, turn radius, speed, delay.

    python -m rc_autodrive.calibrate drive                 # car on the floor: scripted test drive
    python -m rc_autodrive.calibrate drive --curve         # the steering table: 16 wheel values
    python -m rc_autodrive.calibrate analyze runs/calib_X  # results + suggested config values
    python -m rc_autodrive.calibrate analyze runs/<run>    # also works on a normal run (camera.mp4 + log.csv)
    python -m rc_autodrive.calibrate track camera.mp4 --from 4 --to 48   # a hand-pushed lap

Why: the pilot's latency compensation and turn planning use a model of the
car (``car.max_speed_mps``, ``car.max_steer_deg``, ``pilot.latency_s``) and
the protocol's steering bytes. On the first real runs all of them were
guesses, and they were far off: at 35 % throttle the car did ~0.07 m/s (the
model said 0.29), and at the 0x40 "full left" byte it turned on a ~0.5 m
radius while the course curves are ~0.08 m. The pilot steered left, the car
barely turned, and it drove straight off the curve.

How it measures (no extra sensors, works on any floor):
  * turn rate: the room above the horizon shifts sideways when the car turns
    (phase correlation). Degrees per second do not depend on any assumption.
  * speed: floor texture near the car is tracked between frames and
    projected to the floor with the camera model. Meters scale with
    ``camera.height_m``: if the real lens height differs, every speed and
    radius scales with it, and ratios (car radius / track radius) do not.
  * delay: the lag that best lines up the commanded steering with the turn
    rate, i.e. command -> wheels -> motion -> camera -> WiFi -> this PC.

``drive`` needs the laptop on the car's WiFi and about 1.5 x 1.5 m of free
floor. It drives slowly: straight, then each steering byte in turn, with a
stop between. Ctrl+C stops the car at once.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from rc_autodrive.config import AppConfig, CameraConfig, ConfigError, load_config
from rc_autodrive.hal.protocol import PacketBuilder
from rc_autodrive.perception.lane import to_ground

# Test bytes: the template's "full lock" is 0x40 / 0xC0, but the packet byte
# goes 0..255 and the real lock may lie beyond it. Center first and last.
TEST_STEER_BYTES = (0x80, 0x60, 0x40, 0x20, 0x00, 0xA0, 0xC0, 0xE0, 0xFF)
# drive --curve: wheel commands, % of full lock from straight, each side (the sizes the pilot's
# live_curve learns separately), smallest first, alternating sides so the car stays near its start
CURVE_SIZES = (5, 10, 14, 20, 28, 40, 65, 100)
FLOW_SIZE = (640, 360)
MIN_SPEED = 0.02      # m/s: slower readings are untracked floor, not motion
YAW_SIZE = (320, 180)


# --------------------------------------------------------------------------
# measuring motion in a video
# --------------------------------------------------------------------------
@dataclass
class Motion:
    frame: npt.NDArray[np.int64]
    yaw_rate: npt.NDArray[np.float64]   # rad/s, left (counter-clockwise) positive
    speed: npt.NDArray[np.float64]      # m/s forward, NaN where the floor had no texture
    fps: float


def measure_motion(video: str | Path, cam: CameraConfig, start: int = 0, end: int | None = None,
                   fps: float | None = None) -> Motion:
    """Turn rate and forward speed for every frame in [start, end).

    ``fps``: the real frame rate. The file's own rate can be wrong: the car
    says 30 fps but delivers ~25 over WiFi, and the recorder writes 30.
    """
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video}")
    fps = fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10**9
    end = total if end is None else min(end, total)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    yw, yh = YAW_SIZE
    band = slice(int(yh * 0.03), int(yh * 0.47))          # above the horizon: the room, far away
    hann = cv2.createHanningWindow((yw, band.stop - band.start), cv2.CV_32F)
    f_px = (yw / 2) / math.tan(math.radians(cam.hfov_deg) / 2)
    fw, fh = FLOW_SIZE
    mask = np.zeros((fh, fw), np.uint8)
    mask[int(fh * 0.62):int(fh * 0.95), int(fw * 0.15):int(fw * 0.85)] = 255
    frames, yaws, speeds = [], [], []
    prev_y = prev_f = None
    for i in range(start, end):
        ok, image = cap.read()
        if not ok:
            break
        g_flow = cv2.cvtColor(cv2.resize(image, FLOW_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        g_yaw = cv2.resize(g_flow, YAW_SIZE, interpolation=cv2.INTER_AREA)[band].astype(np.float32)
        if prev_y is not None and prev_f is not None:
            (dx, _), _ = cv2.phaseCorrelate(prev_y, g_yaw, hann)
            yaws.append(math.atan(dx / f_px) * fps)   # scene moves right = car turns left
            speeds.append(_floor_speed(prev_f, g_flow, mask, cam) * fps)
            frames.append(i)
        prev_y, prev_f = g_yaw, g_flow
    cap.release()
    return Motion(np.array(frames, np.int64), np.array(yaws), np.array(speeds), fps)


def _floor_speed(prev: npt.NDArray[np.uint8], cur: npt.NDArray[np.uint8],
                 mask: npt.NDArray[np.uint8], cam: CameraConfig) -> float:
    """Median forward motion (m per frame) of tracked floor points; NaN if too few."""
    p0 = cv2.goodFeaturesToTrack(prev, 200, 0.01, 6, mask=mask)
    if p0 is None or len(p0) < 10:
        return float("nan")
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(25, 25), maxLevel=3)
    ok = st.ravel() == 1
    h, w = prev.shape
    a, b = p0.reshape(-1, 2)[ok].astype(np.float64), p1.reshape(-1, 2)[ok].astype(np.float64)
    below = (a[:, 1] > h / 2 + 2) & (b[:, 1] > h / 2 + 2)
    a, b = a[below], b[below]
    if len(a) < 10:
        return float("nan")
    ga, gb = to_ground(a, cam, w, h), to_ground(b, cam, w, h)
    return float(np.median(ga[:, 0] - gb[:, 0]))


def best_lag(u: npt.NDArray[np.float64], yaw: npt.NDArray[np.float64], max_lag: int) -> tuple[int, float]:
    """Frames by which the turn rate follows the steering input, and the correlation there."""
    best = (0, -1.0)
    ys = np.convolve(yaw, np.ones(5) / 5, "same")
    for lag in range(0, max_lag + 1):
        a, b = u[: len(u) - lag], ys[lag:]
        m = ~np.isnan(a) & ~np.isnan(b)
        if m.sum() < 20 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
            continue
        r = float(np.corrcoef(a[m], b[m])[0, 1])
        if r > best[1]:
            best = (lag, r)
    return best


# --------------------------------------------------------------------------
# drive: scripted test on the real car
# --------------------------------------------------------------------------
def raw_packet(cfg: AppConfig, steer_byte: int, throttle_byte: int) -> bytes:
    """A drive packet with exact bytes (bypasses the 0..100 % mapping)."""
    p = cfg.protocol
    packet = bytearray(p.base_packet)
    packet[p.steering_offset] = steer_byte
    packet[p.throttle_offset] = throttle_byte
    checksum = 0
    for offset in p.checksum_inputs:
        checksum ^= packet[offset]
    packet[p.checksum_offset] = checksum
    return bytes(packet)


def drive(cfg: AppConfig, throttle_pct: float, move_s: float, pause_s: float, out_dir: Path,
          steer_bytes: tuple[int, ...] = TEST_STEER_BYTES, wait: bool = False) -> Path:
    """``wait``: after each steering byte the car stops until Enter (time to put it back)."""
    import socket
    import threading

    from rc_autodrive.hal.udp_car import RtspCamera   # needs the car's WiFi

    p = cfg.protocol
    throttle_byte = PacketBuilder(p).throttle_byte(throttle_pct)
    steps: list[tuple[float, int, int]] = []   # duration, steering byte, throttle byte
    for b in steer_bytes:
        steps += [(move_s, b, throttle_byte), (pause_s, p.steering_center, p.throttle_stop)]
    addr = (cfg.network.car_ip, cfg.network.control_port)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    out_dir.mkdir(parents=True, exist_ok=True)
    camera = RtspCamera(cfg.network, cfg.timing)
    camera.set_recording(out_dir / "camera.mp4")   # every raw frame, full size; frame k = buffer index k
    camera.start()
    log_f = (out_dir / "log.csv").open("w", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    log.writerow(["time_s", "frame", "steer_byte", "throttle_byte"])
    send_every = 1.0 / max(cfg.timing.heartbeat_hz, 50.0)
    last_send = 0.0
    last_index = -1
    stop = raw_packet(cfg, p.steering_center, p.throttle_stop)
    try:
        t0 = time.monotonic()
        for n, (duration, s_byte, t_byte) in enumerate(steps):
            print(f"  steering byte 0x{s_byte:02X}  throttle byte 0x{t_byte:02X}  for {duration:.1f} s")
            packet = raw_packet(cfg, s_byte, t_byte)
            end = time.monotonic() + duration
            go_on: threading.Event | None = None
            if wait and t_byte == p.throttle_stop and n + 1 < len(steps):
                go_on = threading.Event()
                threading.Thread(target=lambda e=go_on: (time.sleep(duration), input(
                    f"  [{n // 2 + 1}/{len(steps) // 2}] put the car back at the start, then press Enter "),
                    e.set()), daemon=True).start()
            while (now := time.monotonic()) < end or (go_on is not None and not go_on.is_set()):
                if now - last_send >= send_every:
                    sock.sendto(packet, addr)
                    last_send = now
                frame = camera.buffer.latest()
                if frame is not None and frame.index != last_index:
                    last_index = frame.index
                    log.writerow([f"{time.monotonic() - t0:.3f}", frame.index, s_byte, t_byte])
                time.sleep(0.004)              # poll often: record every frame
    finally:
        for _ in range(cfg.safety.stop_burst_count):
            sock.sendto(stop, addr)
            time.sleep(cfg.safety.stop_burst_interval_s)
        sock.close()
        camera.stop()
        log_f.close()
    return out_dir


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------
def _read_log(run: Path, cfg: AppConfig) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64],
                                                  npt.NDArray[np.float64], float]:
    """(frame, steering byte, throttle byte) per logged frame, and the real fps."""
    frames, steer, thr, times = [], [], [], []
    builder = PacketBuilder(cfg.protocol)
    with (run / "log.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            times.append(float(row["time_s"]))
            if "steer_byte" in row:
                frames.append(int(row["frame"]))
                steer.append(float(row["steer_byte"]))
                thr.append(float(row["throttle_byte"]))
            else:                                            # normal run: % commands
                frames.append(int(row["frame"]))
                steer.append(builder.steering_byte(float(row["wheel"])))
                thr.append(builder.throttle_byte(float(row["speed"])))
    fps = (frames[-1] - frames[0]) / (times[-1] - times[0]) if len(frames) > 1 and times[-1] > times[0] else 30.0
    return np.array(frames), np.array(steer), np.array(thr), float(fps)


def analyze(run: Path, cfg: AppConfig, start_s: float = 0.0, end_s: float | None = None) -> int:
    video = run / "camera.mp4"
    frames, steer, thr, fps = _read_log(run, cfg)
    lo = frames[0] + start_s * fps
    hi = frames[-1] if end_s is None else frames[0] + end_s * fps
    moving_rows = (thr > cfg.protocol.throttle_stop) & (frames >= lo) & (frames <= hi)
    if not moving_rows.any():
        print("the log has no frame with the car driving: nothing to measure")
        return 1
    first, last = int(frames[moving_rows].min()) - 15, int(frames[moving_rows].max()) + 30
    print(f"measuring frames {max(0, first)}-{last} of {video} at {fps:.1f} fps ...")
    mot = measure_motion(video, cfg.camera, max(0, first), last, fps)
    # commands per video frame (hold the last logged command)
    idx = np.searchsorted(frames, mot.frame, side="right") - 1
    valid = idx >= 0
    s_b = np.where(valid, steer[np.clip(idx, 0, None)], 0x80)
    t_b = np.where(valid, thr[np.clip(idx, 0, None)], cfg.protocol.throttle_stop)
    moving = t_b > cfg.protocol.throttle_stop
    center = cfg.protocol.steering_center
    u = np.where(moving, (center - s_b) / 128.0, 0.0)        # left positive, like the yaw rate
    lag, r = best_lag(u, mot.yaw_rate, int(mot.fps * 0.8))
    latency = lag / mot.fps
    print(f"\ndelay command -> visible turn: {latency * 1000:.0f} ms (correlation {r:+.2f})")
    if r < 0.3:
        print("  weak correlation: the delay is uncertain (too little steering in this run?)")
    if r < -0.3:
        print("  NEGATIVE: the car turns the other way: set protocol.invert_steering: true")

    # Whole run: turn rate = gain x steering input (lagged), so the tightest
    # radius at the configured full lock is speed / gain. Works for normal
    # runs, where the pilot changes the steering every frame.
    u_lag = np.r_[np.zeros(lag), u[: len(u) - lag]]
    mv = np.r_[np.zeros(lag, bool), moving[: len(moving) - lag]]
    ys = np.convolve(mot.yaw_rate, np.ones(5) / 5, "same")
    if mv.sum() >= 20 and float(u_lag[mv] @ u_lag[mv]) > 0:
        gain = float(u_lag[mv] @ ys[mv]) / float(u_lag[mv] @ u_lag[mv])   # rad/s per unit (byte offset / 128)
        v = float(np.nanmedian(mot.speed[mv])) if np.isfinite(mot.speed[mv]).any() else float("nan")
        span_l = (center - cfg.protocol.steering_full_left) / 128.0
        span_r = (cfg.protocol.steering_full_right - center) / 128.0
        g_full = gain * (span_l + span_r) / 2
        print(f"turn rate at the configured full lock: {math.degrees(g_full):+.1f} deg/s"
              f"  (bytes 0x{cfg.protocol.steering_full_left:02X}/0x{cfg.protocol.steering_full_right:02X})")
        print(f"median speed while driving: {v:.3f} m/s")
        if g_full > 0.03 and np.isfinite(v) and v > MIN_SPEED:
            r_full = v / g_full
            print(f"tightest turn radius at that lock: about {r_full:.2f} m"
                  f"  -> car.max_steer_deg: {math.degrees(math.atan(cfg.car.wheelbase_m / r_full)):.1f}"
                  f" (config says {cfg.car.max_steer_deg})")
        print("  (a linear fit over the whole run; 'calibrate drive' gives cleaner numbers per byte)")

    # steady state per command: skip the delay plus 0.3 s after every change
    shifted_s = np.roll(s_b, lag)
    shifted_t = np.roll(t_b, lag)
    change = np.r_[True, (np.diff(shifted_s) != 0) | (np.diff(shifted_t) != 0)]
    since = np.zeros(len(change))
    for k in range(1, len(change)):
        since[k] = 0 if change[k] else since[k - 1] + 1
    settled = since >= int(0.3 * mot.fps)
    print("\n steer byte | throttle byte | frames |  turn rate  |  speed   | turn radius")
    results: dict[tuple[int, int], tuple[float, float]] = {}
    for sb, tb in sorted({(int(a), int(b)) for a, b in zip(shifted_s, shifted_t)}):
        sel = settled & (shifted_s == sb) & (shifted_t == tb) & (tb > cfg.protocol.throttle_stop)
        if sel.sum() < 8:
            continue
        yr = float(np.median(mot.yaw_rate[sel]))      # median: a hand moving the car is a short spike
        touched = bool(np.max(np.abs(mot.yaw_rate[sel])) > math.radians(90))
        sp = float(np.nanmedian(mot.speed[sel])) if np.isfinite(mot.speed[sel]).any() else float("nan")
        radius = abs(sp / yr) if abs(yr) > 0.03 and sp > MIN_SPEED else float("nan")
        results[(sb, tb)] = (yr, sp)
        side = "left " if sb < center else ("right" if sb > center else "     ")
        sp_txt = f"{sp:5.3f} m/s" if sp > MIN_SPEED else "   ?     "
        r_txt = f"{radius:6.2f} m" if np.isfinite(radius) else "   ?" if abs(yr) > 0.03 else "  straight"
        print(f"   0x{sb:02X} {side} |     0x{tb:02X}      | {sel.sum():6d} | {math.degrees(yr):+6.1f} deg/s"
              f" | {sp_txt} | {r_txt}" + ("   (moved by hand? spike)" if touched else ""))
    _lock_curvature(cfg, mot, shifted_s, np.roll(t_b, lag))
    if not results:
        print("  (no steady stretch long enough: drive at least ~1 s per command)")
        return 0
    _suggest(cfg, results, latency)
    return 0


def _lock_curvature(cfg: AppConfig, mot: Motion, steer_b: npt.NDArray[np.int64],
                    thr_b: npt.NDArray[np.int64]) -> None:
    """Path curvature at full lock = turn rate / speed, per side.

    The ratio does not depend on the speed, so a charged or a tired battery
    give the same number, and any throttle counts: it works on a normal race
    run, not only on `calibrate drive`. ``steer_b``/``thr_b``: the bytes in
    force for each video frame (already shifted by the delay).
    """
    p, car = cfg.protocol, cfg.car
    hold = int(0.3 * mot.fps)                       # the wheel must have been at the lock for 0.3 s
    print("\npath curvature at full lock (turn rate / floor speed, any throttle):")
    found = []
    for side, lock in (("left", p.steering_full_left), ("right", p.steering_full_right)):
        near = 0.05 * abs(lock - p.steering_center)   # within 5 % of full lock
        at = (np.abs(steer_b.astype(np.int64) - lock) <= near) & (thr_b > p.throttle_stop)
        held = np.convolve(at, np.ones(hold + 1), "full")[: len(at)] >= hold + 1
        ok = held & np.isfinite(mot.speed) & (mot.speed > MIN_SPEED)
        if ok.sum() < 8:
            print(f"  {side:5s}: too few frames at full lock with a measurable speed ({int(ok.sum())})")
            continue
        k = float(np.median(np.abs(mot.yaw_rate[ok] / mot.speed[ok])))
        deg = math.degrees(math.atan(car.wheelbase_m * k))
        found.append(deg)
        print(f"  {side:5s}: {k:5.1f} /m (radius {1 / k:.2f} m) over {int(ok.sum())} frames"
              f" -> wheel angle {deg:.0f} deg")
    model_k = math.tan(math.radians(car.max_steer_deg)) / car.wheelbase_m
    print(f"  car model: {model_k:.1f} /m (car.max_steer_deg {car.max_steer_deg})")
    if found:
        print(f"  suggested car.max_steer_deg: {0.85 * min(found):.0f}   (a bit below the measured"
              " lock: an over-estimate takes back its own turn; scales with camera.height_m)")


def _suggest(cfg: AppConfig, results: dict[tuple[int, int], tuple[float, float]], latency: float) -> None:
    p, car = cfg.protocol, cfg.car
    center = p.steering_center
    print("\nsuggested config values (check them, then copy what fits):")
    print(f"  pilot.latency_s: {latency:.2f}")
    straight = [(tb, sp) for (sb, tb), (_, sp) in results.items() if sb == center and sp > MIN_SPEED]
    if straight:
        tb, sp = straight[0]
        pct = (tb - p.throttle_stop) / (p.throttle_max - p.throttle_stop) * 100
        if pct > 0:
            print(f"  car.max_speed_mps: {sp / pct * 100:.2f}      # {sp:.3f} m/s at {pct:.0f} % throttle"
                  " (assumes speed grows linearly with the throttle byte)")
    for side, pick in (("left", lambda b: b < center), ("right", lambda b: b > center)):
        rows = sorted(((abs(sb - center), sb, yr, sp) for (sb, _), (yr, sp) in results.items() if pick(sb)))
        if not rows:
            continue
        rates = [abs(yr) for _, _, yr, _ in rows]   # same throttle for every byte: turn rate ranks them
        k_max = max(rates)
        full = next(sb for (_, sb, _, _), k in zip(rows, rates) if k >= 0.9 * k_max)
        _, _, yr, sp = next(r for r in rows if r[1] == full)
        right_way = (yr > 0) == (side == "left")
        print(f"  protocol.steering_full_{side}: 0x{full:02X}   # first byte with >= 90 % of the tightest turn"
              + ("" if right_way else "   (!! turns the WRONG way)"))
        if sp > MIN_SPEED and abs(yr) > 0.03:
            radius = sp / abs(yr)
            print(f"     tightest radius {side}: {radius:.2f} m -> car.max_steer_deg: "
                  f"{math.degrees(math.atan(car.wheelbase_m / radius)):.1f}  (with wheelbase {car.wheelbase_m} m)")
    _suggest_curve(cfg, results)
    print("  (meters scale with camera.height_m; turn rates in deg/s do not)")
    print("  Do not touch the car during the test: lifting or turning it by hand spoils that byte's numbers.")
    if not any(sp > MIN_SPEED for _, sp in results.values()):
        print("  speed '?': the floor had too little texture to track (plain tiles). Turn rates are still\n"
              "  valid; for speed and radius drive on the paper mat or a textured floor.")


def curve_bytes(cfg: AppConfig) -> tuple[int, ...]:
    """drive --curve: the steering bytes of every size, left and right in turn, straight first."""
    builder = PacketBuilder(cfg.protocol)
    out = [builder.steering_byte(50.0)]
    for size in CURVE_SIZES:
        out += [builder.steering_byte(50.0 - size / 2), builder.steering_byte(50.0 + size / 2)]
    return tuple(out)


def _suggest_curve(cfg: AppConfig, results: dict[tuple[int, int], tuple[float, float]]) -> None:
    """car.steer_curve_left/right from the turn rate of each held wheel value (drive --curve).

    All at one throttle, so the turn rate is speed x curvature with the same
    speed: each size's share of the full-lock rate is its share of the
    full-lock curvature. The full lock itself stays what the config says.
    """
    p, car = cfg.protocol, cfg.car
    builder = PacketBuilder(p)
    by_byte = {sb: yr for (sb, _), (yr, _) in results.items()}
    # the car's pull with the wheel straight is not the steering's doing (it is learned live):
    # measure every size from the straight byte's turn rate (2026-12-16 calib: -9 deg/s at 0x80)
    pull = by_byte.get(p.steering_center, 0.0)
    if abs(pull) > 0.03:
        print(f"  (straight 0x{p.steering_center:02X} turns {math.degrees(pull):+.0f} deg/s: "
              "every size below is measured from that)")
    by_byte = {sb: yr - pull for sb, yr in by_byte.items()}
    for side, sign, name in (("left", -1.0, "steer_curve_left"), ("right", 1.0, "steer_curve_right")):
        rows = []
        for size in CURVE_SIZES:
            b = builder.steering_byte(50.0 + sign * size / 2)
            if b in by_byte:
                rows.append((size, -sign * by_byte[b]))          # turn rate toward that side, rad/s
        if len(rows) < 4 or rows[-1][0] != 100 or rows[-1][1] <= 0.03:
            continue
        lock_frac = abs(car.wheel_rad(50.0 + sign * 50.0)) / math.radians(car.max_steer_deg)
        k_lock = math.tan(math.radians(car.max_steer_deg) * lock_frac)
        pts, prev = [], 0.0
        for i, (size, rate) in enumerate(rows):
            share = max(0.0, rate / rows[-1][1])
            frac = math.atan(k_lock * min(share, 1.0)) / math.radians(car.max_steer_deg)
            frac = lock_frac if i == len(rows) - 1 else min(frac, lock_frac - 0.01 * (len(rows) - i))
            prev = max(frac, prev + 0.005) if pts else max(frac, 0.01)   # the table must rise, above 0
            pts.append(f"[{size}, {prev:.3f}]")
        print(f"  car.{name}: [{', '.join(pts)}]")
        print(f"     ({side} turn rates: " + ", ".join(f"{s} %: {math.degrees(r):+.0f}" for s, r in rows)
              + " deg/s)")


# --------------------------------------------------------------------------
# track: how tight are the curves? (from a hand-pushed lap)
# --------------------------------------------------------------------------
def track(video: Path, cfg: AppConfig, start_s: float, end_s: float | None) -> int:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    start = int(start_s * fps)
    end = None if end_s is None else int(end_s * fps)
    mot = measure_motion(video, cfg.camera, start, end)
    win = int(fps)                                        # 1 s windows
    radii, rates = [], []
    for k in range(0, len(mot.frame) - win + 1, max(1, win // 2)):
        yr = float(np.mean(mot.yaw_rate[k:k + win]))
        sp = float(np.nanmedian(mot.speed[k:k + win]))
        if np.isfinite(sp) and sp > 0.02 and abs(yr) > math.radians(15):
            radii.append(sp / abs(yr))
            rates.append(abs(yr))
    if not radii:
        print("no curve found: push the car slowly and steadily around the lap")
        return 1
    tight = float(np.percentile(radii, 10))
    print(f"curves found: {len(radii)} one-second windows turning faster than 15 deg/s")
    print(f"tightest curves (10th percentile): radius {tight:.2f} m; median curve radius {np.median(radii):.2f} m")
    car_r = cfg.car.wheelbase_m / math.tan(math.radians(cfg.car.max_steer_deg))
    print(f"car model (car.wheelbase_m / tan(car.max_steer_deg)): tightest radius {car_r:.2f} m")
    if car_r > tight:
        print("  the car as configured CANNOT turn this tight: measure it with 'calibrate drive', and if the\n"
              "  real car can't either, widen protocol.steering_full_left / _right toward 0x00 / 0xFF")
    print("(meters scale with camera.height_m; compare against 'analyze', which uses the same scale)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Measure the real car from its camera")
    ap.add_argument("--config", default="config.paper.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("drive", help="scripted slow test drive on the real car (needs its WiFi)")
    d.add_argument("--throttle", type=float, default=None, help="%% (default: race.turn_speed)")
    d.add_argument("--move", type=float, default=2.5, help="seconds per steering byte")
    d.add_argument("--pause", type=float, default=1.5, help="seconds stopped between them")
    d.add_argument("--bytes", default=None, help="steering bytes to try, e.g. 0x90,0xA0,0x70")
    d.add_argument("--curve", action="store_true",
                   help="measure the steering table: 16 wheel values (5-100 %% each side), 2 s each; "
                        "after each one the car waits for Enter so you can put it back")
    d.add_argument("--no-wait", action="store_true", help="--curve: do not wait for Enter between values")
    a = sub.add_parser("analyze", help="results for a calib_ run or a normal run folder")
    a.add_argument("run", type=Path)
    a.add_argument("--from", dest="start", type=float, default=0.0, help="skip the first seconds of the log")
    a.add_argument("--to", dest="end", type=float, default=None, help="seconds into the log")
    t = sub.add_parser("track", help="curve radii of a hand-pushed lap video")
    t.add_argument("video", type=Path)
    t.add_argument("--from", dest="start", type=float, default=0.0, help="seconds")
    t.add_argument("--to", dest="end", type=float, default=None, help="seconds")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if args.cmd == "drive":
        thr = cfg.race.turn_speed if args.throttle is None else args.throttle
        out = Path(cfg.logging.record_dir) / f"calib_{time.strftime('%Y%m%d_%H%M%S')}"
        if args.curve:
            steer_bytes = curve_bytes(cfg)
            if "--move" not in (argv or sys.argv):
                args.move = 2.0
        else:
            steer_bytes = (tuple(int(b, 0) for b in args.bytes.split(",")) if args.bytes else TEST_STEER_BYTES)
        if not all(0 <= b <= 0xFF for b in steer_bytes):
            print("--bytes: each must be 0x00..0xFF", file=sys.stderr)
            return 2
        n = len(steer_bytes)
        print(f"test drive: {n} steering bytes x ({args.move:.1f} s moving + {args.pause:.1f} s stopped) "
              f"at {thr:.0f} % throttle. Ctrl+C stops the car.")
        try:
            drive(cfg, thr, args.move, args.pause, out, steer_bytes, wait=args.curve and not args.no_wait)
        except KeyboardInterrupt:
            print("stopped")
        except ConnectionError as exc:
            print(exc, file=sys.stderr)
            return 1
        print(f"saved to {out}\nnow run: python -m rc_autodrive.calibrate analyze {out}")
        return 0
    if args.cmd == "analyze":
        return analyze(args.run, cfg, args.start, args.end)
    return track(args.video, cfg, args.start, args.end)


if __name__ == "__main__":
    raise SystemExit(main())
