# Architecture and gap analysis (Milestone 1)

Sources: the SRS (`SRS - Autonomous Toy Car Lane Following (Exercise 4)`), the
I2SE_Exe4 assignment, and the base controller
[naomital/my-car-control](https://github.com/naomital/my-car-control) (`beginner_car_control.py`).

## 1. Hardware stack (as documented)

There is **no on-board compute, GPIO or PWM** in this project. The car is a
closed toy; all computing runs on a laptop that joins the car's WiFi.

| Part | What it is | Interface |
| --- | --- | --- |
| Compute | Student laptop, Python 3.10+, Windows / macOS / Linux | - |
| Car | "Tech FPV Car" toy RC car, stock firmware | WiFi access point, car IP `172.16.11.1` |
| Camera (only sensor) | Roof-mounted WiFi camera, forward and down | RTSP `rtsp://172.16.11.1/live/ch00_1` |
| Motor / steering control | Car firmware; we send bytes, it drives the motors | UDP port `23458`, 16-byte packet |

Drive packet (from the base controller): template
`ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99`; byte 9 = steering
(0x40..0xC0, center 0x80), byte 10 = throttle (0x80 = stop, above = forward),
byte 14 = XOR of bytes 9, 10, 11. Re-sent every 50 ms (20 Hz heartbeat).

Core requirements carried into the code: fresh-frame reading (FR-34..37),
one decision per frame (FR-16), steering 0..100 and speed 0..100 % (FR-15,
NFR-16), 20 Hz heartbeat (NFR-3), 60 s race with G / X / M / 1-4 keys
(FR-21..30), stop within 0.5 s (NFR-6), all tuning in one config (NFR-10).

## 2. Gaps and the defaults assumed

| # | Gap in the docs | Default assumed in this code |
| --- | --- | --- |
| 1 | Throttle byte for "full speed" is not given; the base code only uses 0x8A (gentle forward) | Speed 100 % = byte `0xC0` (`protocol.throttle_max`). **Must be verified on the car at low speed first.** |
| 2 | Which side 0x40 steers to is not confirmed | 0x40 = full left, as in the SRS; `invert_steering: true` flips it (FR-42) |
| 3 | Whether the car stops by itself when packets stop is unknown | Assume it does **not**. The watchdog sends a stop burst directly, separate from the heartbeat thread |
| 4 | No loop-hang watchdog in the SRS | Control loop must check in every 0.30 s while driving, or the car stops |
| 5 | Heartbeat thread failure not covered | Watchdog also checks the heartbeat; stale for > 3 periods + 0.1 s -> stop |
| 6 | FR-4 "frames stop" has no time limit | 1.0 s, same as FR-13 (`safety.frame_timeout_s`) |
| 7 | Watchdog check rate not given | 50 Hz, so a trip + 10 x 20 ms stop burst stays within 0.5 s (NFR-6) |
| 8 | Reverse: the brief says none is needed, the base code's S key reverses | No reverse. S and SPACE both cut the throttle |
| 9 | WiFi drop mid-race (UDP send error) | Logged; the frame timeout then stops the car |
| 10 | Video and command latency not yet measured (FR-46) | Left for the calibration step; `max_frame_age_ms: 100` until then |
| 11 | No baud rates or pins apply (no serial / GPIO) | n/a |

## 3. Conflicts with the SRS simplicity rules, and the balance chosen

| Request | SRS rule | Choice |
| --- | --- | --- |
| Modular package (HAL, safety, control, telemetry) | NFR-11: "one main script" | Small package, one entry point (`python -m rc_autodrive`). Each file is short and single-purpose. Proposed SRS change: NFR-11 -> "one entry point" |
| `config.yaml` | NFR-10: config block at top of the code; FR-24 JSON | YAML file, because it allows comments next to each value. Adds PyYAML (one small package). Tuned speeds still saved to `speeds.json` (FR-24) |
| Pydantic settings | 2.5: "Python, OpenCV and NumPy only" | Not used. Frozen dataclasses + a `validate()` function give the same safety without a new dependency |
| asyncio | 2.5 simplicity | Threads, because OpenCV video reads block. Four threads: camera, control loop, heartbeat, watchdog |
| Structured logging | - | Standard `logging`, key=value lines, or JSON with `logging.json: true` |

## 4. Directory structure

```
ex_4/
  config.yaml                 all tuning values (NFR-10)
  requirements.txt            opencv-python, numpy, PyYAML
  requirements-dev.txt        + pytest
  rc_autodrive/
    __main__.py               CLI: python -m rc_autodrive [--backend mock|udp|sim] [--headless]
    app.py                    wires the parts, operator window and keys (SRS 6.2)
    config.py                 YAML -> frozen dataclasses + validation
    models.py                 DriveCommand (steering 0..100, speed 0..100 %), Frame, Mode
    logging_setup.py          structured logging
    hal/                      the only code that knows about hardware
      base.py                 Camera / DriveOutput interfaces, latest-frame buffer
      protocol.py             16-byte packet builder (pure, tested)
      udp_car.py              real car: RTSP reader thread + UDP sender
      mock.py                 no hardware: synthetic camera, recorded commands
      sim.py                  3D simulator backend (SRS 8) -> rc_autodrive/sim/
    safety/
      heartbeat.py            20 Hz command sender with a neutral latch
      watchdog.py             loop / frame / heartbeat / e-stop failsafe
    control/
      loop.py                 frame-driven main loop
      race.py                 mode, 60 s timer, live speed settings
      pilot.py                Pilot interface; HoldPilot (keeps the car still)
      lane_pilot.py           lane following: PD + slope steering, slope-based speed
    perception/lane.py        center-line detection, look-ahead row from camera geometry
    sim/                      3D simulator: track, camera ray-caster, car model, world, benchmark
    telemetry/recorder.py     CSV: time, frame, wheel, speed (+ debug columns)
    telemetry/overlay.py      yellow lane center + wheel % and speed
  tracks/                     simulator tracks (centerline points)
  tests/                      pytest, runs on the mock backend
  docs/architecture.md        this file
```

## 5. Threads and timing

| Thread | Rate | Job | If it fails |
| --- | --- | --- | --- |
| Camera reader | camera fps | Keep only the newest frame, time-stamped | Watchdog: frame timeout 1.0 s |
| Control loop | once per new frame (>= 15 fps) | Skip stale frames, decide, set command, log CSV | Watchdog: loop stall 0.30 s |
| Heartbeat | 20 Hz | Send the current command; neutral while latched | Watchdog: heartbeat stall |
| Watchdog | 50 Hz | Check the three above; e-stop; stop burst on trip | Exceptions caught; latches neutral |

The car starts **latched** (neutral). Only G (start race) releases it. Any
trip (fault, X, race end, exit) latches it again and sends a stop burst.
