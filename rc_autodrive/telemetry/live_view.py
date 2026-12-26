"""The operator's screen for the live pilot: what the algorithm sees and decides.

Three panels (Kfir, 2026-12-22: "I want to see how the algorithm sees the track"):

* **Camera** (left): the picture, with the lane found in THIS frame. Line hits the
  finder really measured are filled dots, places it only inferred (a dash gap, a
  side line out of view) are hollow rings. The yellow line is the line the car is
  driving by, the magenta ring the point it steers at.
* **Top-down** (right): the same picture as the finder reads it, warped onto the
  floor (10 cm grid, forward is up). Floor that is not board is tinted red, dark
  marks (line candidates) cyan. On it: the lane found now (green corridor), the
  remembered lane (grey), the driving line, the car now (white box) and where it will
  be when this command lands (dashed box, ~0.7 s on), with the path the command
  steers it on (orange).
* **Numbers** (bottom): phase, how the lane was found, wheel and throttle, and the
  last 10 s of wheel, throttle and lane-seen.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import cv2
import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from rc_autodrive.control.live_pilot import LivePilot

W, H = 1680, 860              # the whole window
CAM_W, CAM_H = 1120, 630      # camera panel
TOP_W = W - CAM_W             # top-down panel (560 x 630)
PPM = TOP_W / 0.60            # top-down: pixels per metre (0.6 m across)
X_BACK = 0.12                 # top-down: this much behind the camera shows (the car)
HIST_S = 10.0                 # chart: seconds shown

GREEN, BLUE, RED = (0, 200, 0), (255, 140, 0), (0, 0, 255)
YELLOW, MAGENTA, ORANGE, GREY = (0, 230, 255), (255, 0, 255), (0, 140, 255), (150, 150, 150)
PHASE_NAMES = {0: ("DRIVE", (0, 220, 0)), 1: ("MEMORY - lane not seen", (0, 220, 255)),
               2: ("CRAWL - lane not seen", (0, 160, 255)), 3: ("STOPPED - looking", (0, 0, 255)),
               4: ("idle", (200, 200, 200)), 5: ("CREEP - looking", (0, 80, 255)),
               6: ("BLIND TURN - full lock", (255, 0, 255)),
               7: ("CORNER - full lock, held", (255, 200, 0))}


def _top(pts: npt.ArrayLike) -> npt.NDArray[np.int32]:
    """Car-frame ground points (x ahead, y left) -> top-down panel pixels."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    u = TOP_W / 2 - p[:, 1] * PPM
    v = CAM_H - (p[:, 0] + X_BACK) * PPM
    return np.stack([u, v], axis=1).round().astype(np.int32)


def _text(img: npt.NDArray[np.uint8], s: str, org: tuple[int, int], scale: float = 0.55,
          color: tuple[int, int, int] = (255, 255, 255), thick: int = 1) -> None:
    (tw, th), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    sub = img[max(0, y - th - 3):min(img.shape[0], y + base), max(0, x - 2):min(img.shape[1], x + tw + 2)]
    sub[:] = (sub * 0.35).astype(np.uint8)        # darken behind the text so it reads on any picture
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _in_taken(view: dict[str, object], pts: npt.NDArray[np.float64] | None) -> npt.NDArray[np.float64] | None:
    """Points in the frame of the car when the command lands -> frame of the picture."""
    pt, pa = view.get("pose_taken"), view.get("pose_act")
    if pts is None or pt is None or pa is None or len(pts) == 0:
        return None
    return pt.to_car(pa.to_board(pts))  # type: ignore[attr-defined]


def _laps(canvas: npt.NDArray[np.uint8], pilot: "LivePilot") -> None:
    """Run timer and laps, top right in the camera panel; the last run's stay after a stop."""
    from rc_autodrive.telemetry.laps import clock_text
    lap = pilot.lap_counter
    x0, y0 = CAM_W - 250, 10
    sub = canvas[y0:y0 + 142, x0:CAM_W - 10]
    sub[:] = (sub * 0.3).astype(np.uint8)
    def put(s: str, x: int, y: int, scale: float, col: tuple[int, int, int], thick: int = 1) -> None:
        cv2.putText(canvas, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)
    white, grey = (255, 255, 255), (190, 190, 190)
    put("TIME", x0 + 10, y0 + 32, 0.5, grey)
    put(clock_text(lap.run_s), x0 + 80, y0 + 36, 1.0, white, 2)
    put("LAPS", x0 + 10, y0 + 70, 0.5, grey)
    if not lap.can_count:
        put("cannot tell", x0 + 80, y0 + 70, 0.6, (0, 160, 255))
        put("start view too plain", x0 + 10, y0 + 100, 0.5, grey)
        return
    put(str(lap.laps), x0 + 80, y0 + 74, 1.0, (0, 220, 0) if lap.laps else white, 2)
    put(f"this lap {clock_text(lap.lap_s)}", x0 + 10, y0 + 102, 0.55, white)
    if lap.lap_times:
        put(f"last {clock_text(lap.lap_times[-1])}   best {clock_text(min(lap.lap_times))}",
            x0 + 10, y0 + 128, 0.55, white)


def _light(canvas: npt.NDArray[np.uint8], pilot: "LivePilot") -> None:
    """Light reading, below the timer: brightness of the board, darkness of its lines."""
    m = pilot.light
    x0, y0 = CAM_W - 250, 160
    sub = canvas[y0:y0 + 84, x0:CAM_W - 10]
    sub[:] = (sub * 0.3).astype(np.uint8)
    text, well = m.verdict
    col = (0, 220, 0) if well else (0, 160, 255)
    for s, y, scale, c in ((f"LIGHT  {m.paper:3.0f} / 255", 24, 0.6, (255, 255, 255)),
                           (f"LINES  {m.lines * 100:3.0f}% dark", 48, 0.6, (255, 255, 255)), (text, 72, 0.5, col)):
        cv2.putText(canvas, s, (x0 + 10, y0 + y), cv2.FONT_HERSHEY_SIMPLEX, scale, c, 1, cv2.LINE_AA)


def draw_live_view(pilot: "LivePilot", image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    from rc_autodrive.control.live_pilot import Lane
    from rc_autodrive.models import DriveCommand
    from rc_autodrive.perception.live_lane import BEV_RES, BEV_Y0, LaneTrack, _model

    # not driving: the last view is old, show the plain picture. Driving: draw on the very
    # picture the lane was found in, not on a newer one.
    view = dict(pilot.view) if int(pilot.phase) != 4 else {}
    image = getattr(view.get("sample"), "image", image)
    canvas = np.full((H, W, 3), 30, np.uint8)
    track = view.get("track")
    track = track if isinstance(track, LaneTrack) and track.ok else None
    lane = view.get("lane")
    line = view.get("line")
    mem = None
    if isinstance(lane, Lane):
        c, tip = _in_taken(view, lane.center), _in_taken(view, lane.center + lane.normal)
        if c is not None and tip is not None:
            mem = Lane(c, tip - c, lane.half_width)
    drive = _in_taken(view, np.asarray(line)) if line is not None else None
    target = view.get("target")
    target_t = _in_taken(view, np.array([target])) if target is not None else None

    # -- camera panel ------------------------------------------------------------------
    cam = image.copy()
    h, w = cam.shape[:2]
    model = _model(pilot.cfg.camera, w, h)
    r_dot = max(2, w // 300)

    def proj(pts: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
        uv, ok = model.ground_to_pixel(pts)
        return uv, ok & (pts[:, 0] > 0.02)

    if drive is not None and len(drive) >= 2:
        uv, ok = proj(drive)
        pts = uv[ok].round().astype(np.int32)
        if len(pts) >= 2:
            cv2.polylines(cam, [pts], False, YELLOW, max(2, w // 400), cv2.LINE_AA)
    if track is not None:
        for k, (pts, col) in enumerate(((track.side_left, BLUE), (track.center, GREEN),
                                        (track.side_right, RED))):
            uv, ok = proj(pts)
            for (u, v), good, hit in zip(uv, ok, track.seen[:, k]):
                if good:
                    if hit:
                        cv2.circle(cam, (int(u), int(v)), r_dot + 1, col, -1, cv2.LINE_AA)
                    else:
                        cv2.circle(cam, (int(u), int(v)), r_dot + 1, col, 1, cv2.LINE_AA)
    if target_t is not None:
        uv, ok = proj(target_t)
        if ok[0]:
            cv2.circle(cam, (int(uv[0, 0]), int(uv[0, 1])), 4 * r_dot, MAGENTA, 2, cv2.LINE_AA)
    canvas[:CAM_H, :CAM_W] = cv2.resize(cam, (CAM_W, CAM_H), interpolation=cv2.INTER_AREA)

    # -- top-down panel -----------------------------------------------------------------
    top = np.full((CAM_H, TOP_W, 3), 45, np.uint8)
    sample = view.get("sample")
    if sample is not None and getattr(sample, "_bev", None) is not None:
        bev = sample._bev                       # rows: x ahead from 0, cols: y from BEV_Y0 (right)
        ok_cells = sample._bev_ok
        x_far = min((CAM_H / PPM) - X_BACK, (bev.shape[0] - 1) * BEV_RES)
        i1 = int(x_far / BEV_RES)
        j0 = int(round((-0.30 - BEV_Y0) / BEV_RES))
        j1 = int(round((0.30 - BEV_Y0) / BEV_RES))
        g = bev[:i1 + 1, j0:j1 + 1].astype(np.float32)
        okc = ok_cells[:i1 + 1, j0:j1 + 1]
        paper = float(np.percentile(g[okc], 75)) if okc.any() else 255.0
        local = cv2.blur(g, (15, 15))
        dark = okc & (g < 0.85 * local) & (g < 0.85 * paper)
        rgb = np.dstack([g, g, g]).clip(0, 255).astype(np.uint8)
        rgb[~okc] = (45, 45, 45)
        flo = getattr(sample, "_bev_floor", None)
        if flo is not None:
            f = flo[:i1 + 1, j0:j1 + 1] & okc
            rgb[f] = (0.5 * rgb[f] + np.array([0, 0, 110])).astype(np.uint8)
        rgb[dark] = (230, 230, 0)
        rgb = rgb[::-1, ::-1]                   # forward up, left on the left
        hh = int(round((i1 + 1) * BEV_RES * PPM))
        y_top = CAM_H - int(round(X_BACK * PPM)) - hh
        img = cv2.resize(rgb, (TOP_W, hh), interpolation=cv2.INTER_NEAREST)
        a, b = max(0, y_top), y_top + hh
        top[a:b] = img[a - y_top:]
    for d in np.arange(0.0, 0.6, 0.10):        # 10 cm grid
        v = int(CAM_H - (d + X_BACK) * PPM)
        cv2.line(top, (0, v), (TOP_W, v), (80, 80, 80), 1)
        _text(top, f"{d * 100:.0f} cm", (TOP_W - 48, v - 3), 0.4, (180, 180, 180))
    for yy in np.arange(-0.3, 0.31, 0.10):
        u = int(TOP_W / 2 - yy * PPM)
        cv2.line(top, (u, 0), (u, CAM_H), (70, 70, 70), 1)

    if mem is not None and len(mem.center) >= 2:
        for off in (-1.0, 0.0, 1.0):
            p = mem.center + off * mem.half_width[:, None] * mem.normal
            cv2.polylines(top, [_top(p)], False, GREY, 1, cv2.LINE_AA)
    if track is not None:
        left, right = track.side_left, track.side_right
        poly = np.vstack([_top(left), _top(right)[::-1]])
        over = top.copy()
        cv2.fillPoly(over, [poly], (0, 120, 0))
        top[:] = cv2.addWeighted(over, 0.35, top, 0.65, 0)
        for k, (pts, col) in enumerate(((left, BLUE), (track.center, GREEN), (right, RED))):
            uv = _top(pts)
            for (u, v), hit in zip(uv, track.seen[:, k]):
                if hit:
                    cv2.circle(top, (int(u), int(v)), 3, col, -1, cv2.LINE_AA)
                else:
                    cv2.circle(top, (int(u), int(v)), 3, col, 1, cv2.LINE_AA)
    if drive is not None and len(drive) >= 2:
        cv2.polylines(top, [_top(drive)], False, YELLOW, 2, cv2.LINE_AA)
    if target_t is not None:
        cv2.circle(top, tuple(_top(target_t)[0]), 7, MAGENTA, 2, cv2.LINE_AA)

    # the car now and when the command lands, and the path the command steers
    half = pilot.cfg.live.car_half_width_m
    body = np.array([[0.0, half], [0.0, -half], [-0.15, -half], [-0.15, half]])
    cv2.polylines(top, [_top(body)], True, (255, 255, 255), 2, cv2.LINE_AA)
    pt, pa = view.get("pose_taken"), view.get("pose_act")
    if pt is not None and pa is not None:
        rel = pt.to_car(np.array([[pa.x, pa.y]]))[0]
        dyaw = pa.yaw - pt.yaw
        c, s = math.cos(dyaw), math.sin(dyaw)
        ghost = rel + body @ np.array([[c, s], [-s, c]])
        gp = _top(ghost)
        for k in range(4):
            p0, p1 = gp[k], gp[(k + 1) % 4]
            for t in np.linspace(0, 1, 8)[::2]:
                q0 = p0 + (p1 - p0) * t
                q1 = p0 + (p1 - p0) * min(t + 1 / 7, 1)
                cv2.line(top, tuple(q0.astype(int)), tuple(q1.astype(int)), (220, 220, 220), 1, cv2.LINE_AA)
        kappa = float(view.get("kappa", 0.0))
        sarc = np.linspace(0, 0.30, 31)
        if abs(kappa) > 1e-6:
            ax, ay = np.sin(kappa * sarc) / kappa, (1 - np.cos(kappa * sarc)) / kappa
        else:
            ax, ay = sarc, np.zeros_like(sarc)
        arc = rel + np.stack([ax, ay], axis=1) @ np.array([[c, s], [-s, c]])
        cv2.polylines(top, [_top(arc)], False, ORANGE, 2, cv2.LINE_AA)
    _text(top, "TOP-DOWN (what the finder reads)", (8, 20), 0.5, (255, 255, 255))
    legend = [("line hit", (255, 255, 255), True), ("inferred", (255, 255, 255), False)]
    for k, (name, col, fill) in enumerate(legend):
        cv2.circle(top, (14, 40 + 18 * k), 4, col, -1 if fill else 1, cv2.LINE_AA)
        _text(top, name, (24, 45 + 18 * k), 0.42)
    for k, (name, col) in enumerate((("dark marks", (230, 230, 0)), ("floor (off board)", (60, 60, 200)),
                                     ("driving line", YELLOW), ("steer point", MAGENTA),
                                     ("commanded path", ORANGE), ("remembered lane", GREY))):
        cv2.rectangle(top, (8, 80 + 18 * k), (20, 90 + 18 * k), col, -1)
        _text(top, name, (24, 90 + 18 * k), 0.42)
    _text(top, "dashed box: car when this command lands", (8, CAM_H - 10), 0.42, (220, 220, 220))
    canvas[:CAM_H, CAM_W:] = top
    cv2.line(canvas, (CAM_W, 0), (CAM_W, CAM_H), (90, 90, 90), 2)

    # -- numbers and chart ------------------------------------------------------------------
    y0 = CAM_H
    cv2.line(canvas, (0, y0), (W, y0), (90, 90, 90), 2)
    phase = int(view.get("phase", 4))
    name, col = PHASE_NAMES.get(phase, ("?", (255, 255, 255)))
    _text(canvas, name, (16, y0 + 38), 0.95, col, 2)
    cmd = view.get("cmd")
    edge = view.get("edge")
    rows = [f"how the lane was found: {view.get('mode', '') or '-'}",
            f"lane seen {track.reach_m * 100:4.0f} cm   width {np.median(track.half_width) * 200:4.1f} cm"
            if track is not None else "lane seen: none",
            f"lost for {min(float(view.get('lost_for', 0.0)), 99.9):4.1f} s   misreads rejected {view.get('jumps', 0)}"
            + ("   blind side: " + ("LEFT" if float(view.get('blind', 0)) > 0 else "RIGHT")
               if float(view.get("blind", 0.0)) != 0.0 else ""),
            f"speed (model) {float(view.get('v', 0.0)) * 100:4.1f} cm/s   finder {float(view.get('finder_ms', 0.0)):4.1f} ms",
            "board edge ahead: none near" if not isinstance(edge, tuple) else
            f"board edge {edge[0] * 100:3.0f} cm ahead when this command lands"
            + (" (at a slant)" if edge[2] < 55.0 else " - corner " + (
                "LEFT" if edge[1] > 0 else "RIGHT" if edge[1] < 0 else "?"))]
    for k, s_ in enumerate(rows):
        _text(canvas, s_, (16, y0 + 64 + 22 * k), 0.55)
    if isinstance(cmd, DriveCommand):
        # wheel gauge: 0 full left .. 100 full right
        gx, gy, gw = 16, y0 + 180, 330
        cv2.rectangle(canvas, (gx, gy), (gx + gw, gy + 14), (90, 90, 90), 1)
        cv2.line(canvas, (gx + gw // 2, gy - 3), (gx + gw // 2, gy + 17), (200, 200, 200), 1)
        u = int(gx + gw * np.clip(cmd.steering, 0, 100) / 100)
        cv2.rectangle(canvas, (min(u, gx + gw // 2), gy + 2), (max(u, gx + gw // 2), gy + 12), ORANGE, -1)
        _text(canvas, f"wheel {cmd.steering:3.0f}  (L 0 - 50 - 100 R)", (gx + gw + 10, gy + 13), 0.5)
        tx, ty = 16, y0 + 205
        cv2.rectangle(canvas, (tx, ty), (tx + gw, ty + 14), (90, 90, 90), 1)
        cv2.rectangle(canvas, (tx, ty + 2), (tx + int(gw * np.clip(cmd.speed, 0, 60) / 60), ty + 12), (0, 200, 0), -1)
        _text(canvas, f"throttle {cmd.speed:3.0f}%", (tx + gw + 10, ty + 13), 0.5)

    # chart: last HIST_S seconds
    cx0, cx1, cy0, cy1 = 760, W - 16, y0 + 8, y0 + 100
    cv2.rectangle(canvas, (cx0, cy0), (cx1, cy1), (70, 70, 70), 1)
    hist = list(pilot.history.copy())          # copy() is one step: the drive thread keeps adding
    if hist:
        t_end = hist[-1][0]
        def xs(t: float) -> int:
            return int(cx1 - (t_end - t) / HIST_S * (cx1 - cx0))
        for t, _, _, seen_, ph in hist:      # background: lane seen (dark green) / not (dark red)
            if t_end - t > HIST_S:
                continue
            colr = (0, 70, 0) if seen_ else (0, 0, 110)
            if ph == 6:
                colr = (110, 0, 110)
            cv2.line(canvas, (xs(t), cy1 - 8), (xs(t), cy1 - 1), colr, 2)
        mid = (cy0 + cy1 - 10) // 2
        cv2.line(canvas, (cx0, mid), (cx1, mid), (60, 60, 60), 1)
        wl = [(xs(t), int(mid + (st - 50) / 50 * (mid - cy0 - 4))) for t, st, _, _, _ in hist if t_end - t <= HIST_S]
        tl = [(xs(t), int(cy1 - 10 - np.clip(sp, 0, 60) / 60 * (cy1 - cy0 - 20))) for t, _, sp, _, _ in hist
              if t_end - t <= HIST_S]
        if len(wl) >= 2:
            cv2.polylines(canvas, [np.array(wl, np.int32)], False, ORANGE, 2, cv2.LINE_AA)
            cv2.polylines(canvas, [np.array(tl, np.int32)], False, (0, 200, 0), 1, cv2.LINE_AA)
    _text(canvas, f"last {HIST_S:.0f} s:  wheel (orange, up = left)   throttle (green)   "
                  "strip: lane seen / not seen / blind turn", (cx0, cy0 + 16), 0.45)
    pilot.tuning.draw(canvas)
    _laps(canvas, pilot)
    _light(canvas, pilot)
    return canvas
