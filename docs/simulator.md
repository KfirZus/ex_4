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

## Current results (No. 6401 motion values, camera still assumed)

Car values from the No. 6401 specs: top speed 0.83 m/s (3 km/h), wheelbase
4.5 cm (from the body size). The camera stays at the tuned 9 cm / 18 deg: a
3.5 cm camera (the real car's height) makes the pilot lose the line in the
S-bend and leave the lane, so the pilot must be retuned once the real camera
is measured.

| Track | Speeds (straight / turn) | Laps in 60 s | Best lap | Off track | Mean / max offset |
| --- | --- | --- | --- | --- | --- |
| default (13.7 m) | 60 % / 35 % | 1 | 33.6 s | 0 s | 0.6 cm / 1.9 cm |
| oval (8.2 m) | 60 % / 35 % | 2 | 21.0 s | 0 s | 0.7 cm / 1.6 cm |
| default | 80 % / 50 % | 2 | 25.0 s | 0 s | 0.7 cm / 1.7 cm |
| oval | 80 % / 50 % | 3 | 15.4 s | 0 s | 0.7 cm / 1.6 cm |
| default | 100 % / 60 % | 2 | 21.0 s | 0 s | 0.7 cm / 1.9 cm |
| oval | 100 % / 60 % | 4 | 12.6 s | 0 s | 0.8 cm / 1.8 cm |

A 60 s run covers only about 1.5 laps, so it can miss a weak spot. Check a
change with a long run too: `python -m rc_autodrive.sim.benchmark --duration 300`
(60 % / 35 %: 300 s on both tracks without leaving the lane). The sim tracks
are larger than a 1:64 course will be; lap counts change once the real track
is measured.

## Paper track: the real course (`config.paper.yaml`)

From the three FPV videos of the course: black tape lines (solid edges,
dashed center) on white paper sheets, dark wood floor around the mat, and a
camera that sits so low that the horizon is in the middle of the frame.

What had to change for it:

| Problem on the real course | Change |
| --- | --- |
| Lines are darker than the floor, not brighter | `pilot.line_color: dark` |
| The stream is 16:9; squeezing it to 320x240 bent the geometry | `timing.processing_size: [320, 180]` |
| Level, low lens: a line that is only offset to the side already looks slanted, so the image-slope PD cancelled its own correction and left the lane at the first corner | `pilot.steering_law: pursuit`: line points projected onto the floor, pure pursuit from the wheelbase |
| WiFi delay made pursuit swing more and more | the pilot replays the commands it sent in the last `latency_s` through the car model and steers from the predicted pose |
| The detector locked onto a solid edge line or the floor beyond the paper | `require_dashes` (only a line with dash gaps near the car counts) and `max_line_px` |
| Room, people and lights above the horizon | `lookahead_min_row: 0.55` |

Tracks `paper_loop`, `paper_s` and `paper_hairpin` copy the features seen in
the videos (long straights, 90 degree corners, an S-bend, a tight loop with
about 0.15 m radius). The sizes are estimates: the lens height (3 cm) is
assumed, and every simulated length scales with it.

### Results (speeds 60 % / 35 %)

| Track | 300 s run | Laps | Best lap | Max offset (lane edge 4.8 cm) |
| --- | --- | --- | --- | --- |
| paper_loop (5.3 m) | no lane exit | 18 | 15.0 s | 0.8 cm |
| paper_s (5.8 m) | no lane exit | 16 | 17.4 s | 1.5 cm |
| paper_hairpin (7.1 m) | no lane exit | 13 | 21.0 s | 1.1 cm |

Stress tests, 60 s on each of the 3 tracks (the pilot keeps the config
values, the simulated car differs):

| Case | Passed | Max offset |
| --- | --- | --- |
| Real lens 2.5 cm instead of 3 cm | 3 / 3 | 1.3 cm |
| Real lens tilted 4 deg down | 3 / 3 | 1.4 cm |
| Real FOV 120 instead of 100 deg | 3 / 3 | 3.0 cm |
| Video delay 200 ms (sim default 80 ms) | 3 / 3 | 2.1 cm |
| Video delay 300 ms | 0 / 3 | - |
| Speeds 70 / 40 | 1 / 3 | - |
| Speeds 80 / 50 | 0 / 3 | - |

So: keep 60 / 35 on this course, and measure the real delay before the race
(`latency_s` works for real delays of about 0.12 to 0.24 s; set too high,
the car swings).

### On the real videos

`python -m rc_autodrive.replay <video> --config config.paper.yaml` on the
three course videos, checked by eye on 48 random frames at full size:

| | Before | Now |
| --- | --- | --- |
| Follows the dashed center line | 14 / 24 | 33 / 48 |
| Follows an edge line, the frame edge or floor | **8 / 24** | **0 / 48** |
| No line, and truly none in view | 0 | 2 |
| No line although dashes are visible | 2 / 24 | 13 / 48 |

How the edge line is told apart: every dark blob near the car is measured
on the floor. Dashes are 0.3-2.8 cm long, the edge lines 8-45 cm
(`max_dash_m: 0.07`); farther away, where one pixel row spans several cm of
floor, a blob over `max_dash_px` pixels counts as an edge. Tracking stops at
such a blob, so an edge line is never followed, near or far. A line also
needs white paper on both sides (`paper_min_gray`), which drops the wood
floor and the frame edge. Counting gaps per image row was not enough: a
slanted solid line is wider than `max_line_px` in many rows, which looked
like dash gaps.

Why it does not find a line in every frame: the videos were driven by hand,
and in most of the misses the car stands across the track, so the dashed
line runs sideways through the image. The detector follows a line that runs
away from the car (bottom to top of the image), which is where it is while
the car follows it. Sideways means the car is already lost, and then the
pilot holds the last steering for up to 1 s and stops (FR-10, FR-13).

### The road-mat track (video 12): white lines on dark asphalt

`pilot.line_color: auto` decides every frame from the floor in front of the
car: bright (paper) -> dark lines, dark (asphalt) -> white lines. On asphalt
the image is handled as if inverted, so the paper checks work unchanged,
plus color checks, because this mat also has yellow and green paint,
red-white curbs and a checkered start line:

- a line pixel must be white (`max_line_saturation: 60`), not paint;
- the road beside a dash must not be a red curb or grass
  (`road_max_saturation: 140`);
- blob lengths are measured before the color filter, otherwise a white edge
  line touching yellow paint breaks into dash-sized pieces;
- a dashed line must pass through 2 or more separate dashes near the car
  (`min_dash_px: 8`, so specks do not count): an edge-line piece or the
  checkered line is one blob.

Checked by eye on 24 random frames of video 12:

| | `line_color: dark` | inverted only | now |
| --- | --- | --- | --- |
| line found (whole video) | 2 % | 62-80 % | 77 % |
| follows the dashed line | - | 15 | 14 |
| follows a wrong line (edge, paint, checkered) | - | **5** | **0** (1 blurred frame unclear) |
| no line, correctly | - | 1 | 4 |
| no line although dashes visible (car sideways) | - | 3 | 5 |

The paper videos keep 0 wrong lines (17 of the same 24 frames correct, one
blurred frame fewer than before) and the simulator results are unchanged.

### The 6401's own camera (first real recording, runs/.../camera.mp4)

1280x720 at 30 fps (16:9, so `processing_size: [320, 180]` keeps pixels
square). Measured on straight frames: horizon at 52-53 % of the height
(pitch about 0) and lane edge / lens height 1.64, the same as the course
videos. But the image is darker: white paper comes out at gray ~120, not
~200. The old auto rule (floor darker than 128 = asphalt) took the paper
for asphalt and inverted it, so the dashes were rejected (48 % on the
track part). Now:

- auto mode decides by contrast: lines far darker than the floor = paper,
  far brighter = asphalt;
- `dark_line_ratio: 0.6` / `paper_ratio: 0.8`: line threshold and paper
  check follow the floor brightness when the image is dark (no change for
  bright videos, where 100 / 105 stay lower);
- blob lengths use everything that is not paper, so a thin edge line does
  not break into dash-sized pieces under the stricter threshold.

Result on the track part of that recording (hand-pushed car): 82 % of
frames with a line; of 24 frames checked by eye 18 follow the dashes, 1
(blurred, hand in view) an edge line, 4 miss visible dashes. The course
videos and the simulator give the same results as before.

The stream also froze for 13 s once. The camera now reconnects after 1 s
without frames, and opens/reads with 3 s / 1.5 s timeouts so a stalled
WiFi stream cannot block for ~30 s.

### Second real run: two hand-pushed laps, then auto (2026-12-09)

Detection on the two clean hand-pushed laps: the line is found in 86 % of
the frames, and where the car clearly turned, the pilot's steering pointed
the same way in 82 % of them (correlation with the real turn +0.81).

The auto run left the track at a left curve. Measured from its own video
(`python -m rc_autodrive.calibrate analyze`):

| | old guess | measured |
|---|---|---|
| delay, command -> visible turn | 0.20 s | 0.33 s |
| speed at 35 % throttle | 0.29 m/s | ~0.05 m/s |
| turning radius at bytes 0x40/0xC0 | 0.08 m (28 deg) | ~0.18 m (~14 deg) |
| course curves (hand-pushed lap) | | ~0.07 m |

The pilot replays its recent commands through the car model to predict
where the car is. With the old model a full-left command "turned" the car
about 10x more than it really did, so the next frame the pilot took the
steering back; it alternated between full left and half and the car went
straight off. The simulator reproduces this (`real_speed_factor`,
`real_steer_factor` make the sim car differ from the pilot's model; test
`test_wrong_car_model_drives_off_like_the_real_run`).

`config.paper.yaml` now has the measured values (car 0.15 m/s at 100 %,
14 deg, latency 0.33 s, sim delays 0.25 + 0.08 s). Simulator, 150-220 s per
track, no lane exit on any of the three paper tracks:

| case | max offset (lane half-width 4.8 cm) |
|---|---|
| model = car | 0.5-0.8 cm |
| car 30 % slower / 40 % faster than the model | 0.9 / 0.7 cm |
| car steers 30 % less / 40 % more than the model | 3.6 / 1.2 cm |
| video delay 0.35 s instead of 0.25 s | 0.7 cm |
| old model on the measured car (the real failure) | leaves the lane after ~30 s |

Open question: the course curves (~0.07 m) are tighter than the car turned
at 0x40/0xC0 (~0.18 m). Those bytes come from the template repo, where they
are only a suggestion; the packet byte goes 0..255. `calibrate drive` tries
0x00..0xFF; if the lock goes further, widen `steering_full_left/right`.

### Still to measure on the car

1. Steering range and turning radius per byte: `calibrate drive`, then
   `calibrate analyze` (replaces the rough values above).
2. Lens height (ruler), then `camera.height_m`; every measured speed and
   radius scales with it (their ratios do not).
3. Lane width, dash and gap on the mat, to check the 1.6 ratio and set `sim:`.
4. The real lens is a fisheye; the sim and the floor projection use a plain
   pinhole. Fine near the middle of the frame, less so at the edges.
