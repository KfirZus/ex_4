# Ex4 SOW: Simulation first

We build the simulation first. The lane-following controller from the SRS is developed and tuned there, then the same code is pointed at the real car. Phase 1 also covers the two things the course requires before it hands out a car: the lane-center overlay on the given FPV video, and a simulation that matches that video.

## 1. Purpose and scope

This SOW lists the work, deliverables and acceptance checks for Ex4, "The Amazing Race". It follows the [SRS](SRS.md) and the I2SE_Exe4 assignment.

In scope:

- A lightweight FPV car simulation that looks and drives like the real "Tech FPV Car"
- The SRS lane-following controller (center-line detection, PD steering, slope-based speed, latency compensation), shared by the simulation and the real car
- An offline mode that runs on recorded FPV videos and writes the overlay video and the CSV log
- The real-car integration, races, recordings and the class demo
- A simple phone web page to start, stop and watch the car (the assignment's KISS requirement)
- The README, a short simulator review, a training and benchmark method, a testing strategy, and the final write-up

Out of scope: neural networks, obstacle detection, automatic lap counting, and changes to the car's firmware (the same as the SRS).

**Gaps between the SRS and the assignment.** The SRS covers the real car only. This SOW adds what the assignment asks for that the SRS doesn't yet cover: the simulation, the overlay video, the CSV log, the benchmark, and the phone web app. The simulation, overlay, CSV and benchmark are now in SRS section 8; the web app is still open (see section 5).

## 2. Phase 1: Simulation

Phase 1 ends when the controller drives a full simulated lap in under 60 seconds without leaving the lane, and the overlay runs on the course's FPV video. Both are needed to get a car.

**Recommended approach: a 3D simulator.** Build the scene in Panda3D, a Python 3D engine that installs with `pip install panda3d` and runs on Windows, macOS and Linux. The scene has the track floor textured from real video frames, the room around it, lighting and shadows, and a car with a roof camera set to the real camera's height, angle and field of view. The main alternative is the Donkey Car simulator (Unity, driven from Python through gym-donkeycar), which is ready-made but harder to make look like our track. The simulator review (WP-1.1) confirms the pick. Requirements are in [SRS section 8](SRS.md#8-simulation).

> Note (Dec 3, 2026): as built, the simulator ray-casts the real camera onto a flat 3D floor with NumPy and OpenCV instead of using Panda3D. See [simulator.md](simulator.md) for why.

### 2.1 Work packages

| ID | Work package | What it includes | Output |
| --- | --- | --- | --- |
| WP-1.0 | Repository setup | Folder layout, `requirements.txt` (opencv-python, numpy), README with problem statement and scope, one config file for all tuning values (NFR-10) | Repo skeleton, README v1 |
| WP-1.1 | Simulator review | Short comparison of 3D options: Panda3D (custom scene), Ursina, Donkey Car sim (gym-donkeycar), Duckietown gym, CARLA and AirSim; plus a 2D OpenCV warp as a baseline. Criteria: realism against the FPV video, install effort, control model, cost to match the track | `docs/sim_review.md` |
| WP-1.2 | Reference data from the real video | Download the course FPV videos. Measure camera height and pitch, field of view, frame size and rate, line color, dash and gap length, and track width in pixels. Pull sample frames | `docs/camera_calibration.md`, sample frames |
| WP-1.3 | Track model | A top-down track image to scale: closed loop, left and right turns, two lanes, dashed center line, outer boundaries; colors taken from the real video. Track shape set in config so other tracks can be loaded | `sim/tracks/*.png` + track config |
| WP-1.4 | Car model | Kinematic bicycle model: position, heading, speed; steering 0 to 100 mapped to wheel angle; throttle mapped to speed with acceleration limits; max speed and turn radius fitted to the real car | `sim/car_model.py` |
| WP-1.5 | 3D scene and FPV camera | 3D scene: textured track floor, room, lights and shadows; virtual camera fixed to the car at the measured height, pitch, FOV and resolution, with small shake; optional blur, noise, lens distortion and compression artifacts to look like the WiFi stream (SRS SIM-1, SIM-4, SIM-5, SIM-7, SIM-9) | `sim/scene.py, sim/camera.py` |
| WP-1.6 | Latency and frame-rate model | Configurable video delay, processing delay and command delay; configurable frame rate and dropped frames, so the SRS latency rules (4.9) can be tested | Sim config values |
| WP-1.7 | Shared car interface | One interface with two backends: `SimCar` and `RealCar` (RTSP in, UDP 16-byte packets out). The controller only sees "get newest frame" and "send steering, throttle", so the same code runs on both | `car_interface.py` |
| WP-1.8 | Lane-following controller | SRS 4.1 to 4.9: fresh-frame reader, near and look-ahead ROIs, threshold + line fit, near and far points, turn slope, PD steering + slope term, slope-based speed, lost-line memory, safe stop | `controller.py` |
| WP-1.9 | Overlay | Draws the lane center in yellow, both ROIs, near and far points, and the wheel % and speed on each frame, as in the assignment example ("55% wheel" = slightly right) | Live window + saved video |
| WP-1.10 | Offline video mode | Runs the controller on a recorded FPV video and writes the overlay video and a CSV of time, frame, wheel and speed at the video's own frame rate | `run_video.py`, `out/*.mp4`, `out/*.csv` |
| WP-1.11 | Race mode in sim | The 60-second race with G start, X stop and keys 1 to 4 for speeds (SRS 6.2); automatic lap counting in the sim only, for benchmarks | `run_sim.py` |
| WP-1.12 | Benchmark and tuning | Fixed set of sim tracks and real videos. Metrics: laps in 60 s, time off-lane, mean and max distance from center, mean speed. A simple parameter sweep (grid search) over gains, speeds and thresholds; best values saved to config | `benchmark.py`, results table |
| WP-1.13 | Sim-to-real check | Compare sim frames with real frames side by side, and the controller's outputs on both. Adjust the renderer until they match | Comparison images in `docs/` |

### 2.2 Phase 1 deliverables

- Simulator that can be started with one `python` command
- Overlay video and CSV for at least one course FPV video (the first preliminary requirement)
- Recorded sim run of a full lap under 60 s, with overlay and CSV (the second preliminary requirement)
- Simulator review, camera calibration notes, benchmark results
- README updated with how to run the sim and the video mode

## 3. Later phases

### Phase 2: Real car

Starts once the course hands out the car.

| ID | Work package | Output |
| --- | --- | --- |
| WP-2.1 | Connect `RealCar` backend from [naomital/my-car-control](https://github.com/naomital/my-car-control/tree/master): RTSP reader thread, UDP packet builder, 20 Hz heartbeat, safe stop | Car drives from keyboard through our code |
| WP-2.2 | Steering range and direction check (SRS T-11), throttle range | Config values |
| WP-2.3 | Latency calibration with a filmed stopwatch (SRS FR-46); camera distance-to-row table (FR-48) | Latency + row mapping in config |
| WP-2.4 | Line threshold and ROI tuning on the class track | Tuned config |
| WP-2.5 | Speed tuning: raise the straight speed and turn speed step by step until laps fail, then back off | Final speeds |
| WP-2.6 | Record every run: original video, overlay video, CSV (time, frame, wheel, speed) | `races/<date>_<run>/` |

### Phase 3: Phone web app

A single page served by the laptop on the car's WiFi, opened in the phone's browser. Buttons: Start, Stop, Auto/Manual, speed up/down. Shows: live overlay view, time left, wheel %, speed. Built with Python's standard library or one small package, to keep installs to one `pip install` (SRS NFR-8).

### Phase 4: Races, demo and write-up

- A set of recorded races on the class track, with laps per 60 s for each
- A testing strategy document: unit checks (packet builder, steering mapping, line fit on saved frames), sim regression benchmark, real-car acceptance tests T-1 to T-13
- The live class demo, recorded
- Final README: setup in under 15 minutes for a non-CS student (NFR-7), results, and a short conclusion

## 4. Acceptance, schedule and risks

### 4.1 Acceptance per phase

| Phase | Accepted when |
| --- | --- |
| 1. Simulation | Full sim lap in under 60 s with no lane exit, 3 times in a row; overlay video + CSV produced for a course FPV video; sim frames judged close to real frames in the side-by-side check |
| 2. Real car | One full lap on the class track in under 60 s without leaving the lane (the pass bar); SRS tests T-1 to T-13 pass |
| 3. Web app | A phone on the car's WiFi can start and stop a race and see the live view |
| 4. Demo | Recorded races with original video, overlay video and CSV; live demo done; write-up in the README |

### 4.2 Schedule

The order is fixed; dates depend on the course deadlines, which we don't have yet.

1. Phase 1, week 1: WP-1.0 to WP-1.2 (repo, sim review, measurements from the real video)
2. Phase 1, week 2: WP-1.3 to WP-1.10 (sim, controller, overlay, video mode)
3. Phase 1, week 3: WP-1.11 to WP-1.13 (race mode, benchmark, sim-to-real check), then request the car
4. Phase 2 and 3, after the car arrives
5. Phase 4, race day and demo

### 4.3 Risks

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Sim looks different from the real camera | Gains tuned in sim fail on the car | Measure the camera from the real video first (WP-1.2); side-by-side check (WP-1.13); also tune on the real videos |
| WiFi latency higher or less steady than modeled | Car reacts late and leaves the lane in turns | Fresh-frame reader, measured latency, look-ahead set by speed × latency (SRS 4.9); test in sim with extra delay |
| Lighting or glare on the class track | Line threshold fails | Threshold in config, quick retune with the P screenshot key; test on all course videos |
| Battery drain changes speed | Laps vary across runs | Live speed keys (SRS 4.6); tune on a charged battery |
| Track changes on race day | Tuned values no longer fit | Track-agnostic center-line method; all values in config (NFR-13) |

## 5. Open questions

- [ ] What are the course deadlines for the preliminary demo, the race and the final hand-in?
- [ ] Should the SRS also get requirements for the phone web app? (Simulation, overlay and CSV are now in SRS section 8.)
- [ ] Panda3D custom scene or the ready-made Donkey Car simulator? (Settled by WP-1.1; Panda3D recommended for a closer match to our track.)
