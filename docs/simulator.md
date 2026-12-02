# 3D simulator

![Simulator camera view with overlay](sim_overlay.png)

The simulator lets the lane-following code drive a virtual car before the
real car is available (SRS section 8, SOW Phase 1).

## How it works

| Part | File | What it does |
| --- | --- | --- |
| Track | `rc_autodrive/sim/track.py`, `tracks/*.yaml` | Closed centerline through control points (meters), smoothed. Painted as a top-down floor: two solid boundaries and the dashed center line |
| Camera | `rc_autodrive/sim/camera.py` | Pinhole camera at the real camera's height, tilt and field of view. Every pixel's ray is intersected with the floor (true 3D perspective), then blur, noise, JPEG artifacts and a small pitch shake like the WiFi stream |
| Car | `rc_autodrive/sim/car_model.py` | Kinematic bicycle model: steering servo rate, max wheel angle, max speed, acceleration |
| World | `rc_autodrive/sim/world.py` | Physics at 200 Hz, WiFi video and command delays, lap counting, off-track time |
| Live backend | `rc_autodrive/sim/backend.py` | Same interfaces as the real car, so the app, keys and watchdog work unchanged |
| Benchmark | `rc_autodrive/sim/benchmark.py` | Runs faster than real time; prints laps and offsets; can save original video, overlay video and CSV |

**Why not a 3D engine (Panda3D, Donkey Car sim)?** The track is a flat floor,
so ray-casting the floor gives exactly the same perspective a 3D engine would,
with no new dependency, no graphics driver issues and about 8 ms per frame.
It keeps to the SRS rule of Python, OpenCV and NumPy only. A full engine only
adds value for things off the floor (walls with detail, other objects), which
this race doesn't need. The renderer sits behind the `Camera` interface, so it
can be swapped later if needed.

## Run it

```bash
python -m rc_autodrive                              # window: press G, the car drives itself
python -m rc_autodrive.sim.benchmark                # 60 s benchmark on the default track
python -m rc_autodrive.sim.benchmark --track oval --track default --video
```

`--video` writes `runs/bench_<time>_<track>/original.mp4`, `overlay.mp4` and `log.csv`.

## Making it match the real car

The camera and car numbers in `config.yaml` are **assumed** until measured.
Once the course FPV video is available:

1. Take a frame from the video on a straight section.
2. Adjust `camera.pitch_deg`, `camera.height_m` and `camera.hfov_deg` until a
   sim frame at the same spot shows the lines at the same pixel positions
   (SRS T-S1).
3. Set `sim.lane_half_width_m`, `dash_m`, `gap_m` and the colors from the track.
4. On the car: measure top speed and the smallest turning circle and set the
   `car:` section (SRS T-S2).

## Current results (default config, assumed values)

| Track | Laps in 60 s | Best lap | Off track | Mean / max offset from center |
| --- | --- | --- | --- | --- |
| default (left + right turns, 13.7 m) | 3 | 15.9 s | 0 s | 1.3 cm / 4.6 cm |
| oval (8.2 m) | 6 | 9.3 s | 0 s | 1.3 cm / 4.4 cm |

At straight 80 % / turn 45 % the default track gives 4 laps (13.4 s best);
at straight 100 % / turn 70 % the car leaves the track, so the benchmark
finds the limit.
