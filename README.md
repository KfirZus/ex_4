# Ex4: RC Auto-Driver

Autonomous lane following for the "Tech FPV Car" WiFi toy car: a laptop reads
the car's camera over WiFi, finds the dashed center line and sends steering
and speed back, to drive as many laps as possible in 60 seconds without
leaving the lane.

**Status:** the car drives itself in the 3D simulator: center-line
detection, steering, slope-based speed and the yellow overlay are in. The
real car is not tested yet; camera and car values in `config.yaml` are
assumptions until measured.

**Two profiles:**
- [`config.paper.yaml`](config.paper.yaml): the **real course** (black lines
  on white paper, the No. 6401's low level camera, measured from the course
  videos). Use this one on the car.
- [`config.yaml`](config.yaml): the original dark-road simulator profile.

![Simulator view](docs/sim_overlay.png)

## Quick start

```bash
pip install -r requirements.txt
python -m rc_autodrive                   # 3D simulator window: click it, press G
python -m rc_autodrive.sim.benchmark     # 60 s simulated race, prints laps and offsets
python -m rc_autodrive.sim.benchmark --video   # + original video, overlay video, CSV
python -m rc_autodrive --backend mock    # fake camera, no driving (tests the safety parts)
python -m rc_autodrive --backend udp     # real car: join the car's WiFi first

# Real course (paper track and road mat). config.paper.yaml is the default
# profile, so --config can be left out; the first log line names the profile:
python -m rc_autodrive                              # simulator, paper track
python -m rc_autodrive --track paper_s              # pick the track: white_1 (default) | paper_loop | paper_s | paper_hairpin
python -m rc_autodrive --backend udp                # real car: also saves runs/<time>/camera.mp4
python -m rc_autodrive --config config.yaml         # the old dark-road simulator profile
python -m rc_autodrive.sim.benchmark --config config.paper.yaml --track paper_hairpin --duration 300
python -m rc_autodrive.sim.benchmark --config config.paper.yaml --track white_1 --video   # + overhead video top.mp4

# Replay a recorded FPV video through the detector and pilot
# (e.g. the camera.mp4 of a real run, or of a lap driven by hand with M):
python -m rc_autodrive.replay runs/<time>/camera.mp4

# Web console instead of the OpenCV window (opens http://localhost:8000/)
python -m rc_autodrive --web                        # simulator
python -m rc_autodrive --backend udp --web          # real car
python -m rc_autodrive --web 8080 --web-host 0.0.0.0   # other port; a phone on the same WiFi can open it too
```

The web console is one local page (no internet needed): live video with the
lane overlay, start / STOP / quit, auto and manual (WASD or on-screen buttons,
released by themselves 0.4 s after the page goes quiet), speed sliders, a
steering wheel, live metrics, and 20 s charts of steering and throttle, the
turn rate the pilot expects vs. the one the camera measures, assumed vs.
estimated speed, and frame freshness. In the simulator it also shows the
board from above and the true speed and turn rate.

The replay shows, frame by frame, the line the detector found and the
steering and speed the pilot would send, and saves an overlay video and a CSV
to `runs/replay_<name>_<time>/`. It is open loop: the recorded video does not
react to the commands, so it checks detection, not lane keeping (that is
what the simulator is for). Keys: **SPACE** pause, **.** next frame while
paused, **Q** quit.

### Calibrate the car (do this once per car, and after changing the steering bytes)

The pilot predicts where the car will be when a command lands, so it needs
the real car's speed, steering lock and delay. Measured on 2026-12-09 from a
real run: delay 0.33 s, about 0.05 m/s at 35 % throttle, and at steering
bytes 0x40/0xC0 a turning radius of about 0.18 m (the old guesses were
0.2 s, 0.29 m/s and 0.08 m). With the old guesses the pilot thought its left
turn was already done, took it back, and drove off the curve.

```bash
# car on open floor, laptop on its WiFi: slow scripted drive, one steering byte at a time
python -m rc_autodrive.calibrate drive
python -m rc_autodrive.calibrate analyze runs/calib_<time>   # prints the config values to use
python -m rc_autodrive.calibrate analyze runs/<time>         # rougher numbers from any normal run
python -m rc_autodrive.calibrate track runs/<time>/camera.mp4 --from 4 --to 48   # curves of a hand-pushed lap
```

#### Steering table (`drive --curve`)

The pilot guesses where the car is from `car.steer_curve_left/right` (how
much the car turns at each wheel value), because the picture is ~0.7 s old.
If that table is off, the pilot thinks it has turned when it has not. To
measure it, put the car on open floor (about 1.5 x 1.5 m, not the board),
laptop on its WiFi, app closed:

```bash
python -m rc_autodrive.calibrate drive --curve
python -m rc_autodrive.calibrate analyze runs/calib_<time>
```

It holds 16 wheel values (5, 10, 14, 20, 28, 40, 65, 100 % each side,
smallest first, left and right in turn) for 2 s each at race turn speed.
After each one the car stops and waits: put it back at the start and press
Enter (`--no-wait` runs straight through, for a big floor; `--move 3` holds
longer). `analyze` prints the measured turn
rates and two lines `car.steer_curve_left: [...]` /
`car.steer_curve_right: [...]` to paste into `config.paper.yaml`. Add
`--throttle 37` for a different speed. Ctrl+C stops the car.

While driving, the pilot also keeps correcting the table from the camera
(`pilot.live_curve`). On the real car it saves what it learned every 5 s to
`runs/learned_steering.json` and loads it at the next start; delete that
file after changing the table or the car. After a stop the car counts as
standing until the camera sees the floor move, so the pilot does not assume
it is already turning while it is only setting off.

`drive` also tries steering bytes past 0x40/0xC0 (down to 0x00, up to 0xFF):
if those turn tighter, set `protocol.steering_full_left/right` to them and
calibrate again. The real course curves (about 0.07 m, measured from a
hand-pushed lap) are tighter than the car turned at 0x40/0xC0, so this is
the first thing to check.

The car's speed at a given throttle depends on the battery (charged, the
6401 ran ~4x faster than on the run the model was calibrated on). While
driving, the pilot measures how fast the car really turns, from the room
sliding sideways in the camera image, and compares that with the car
model. When the car turns more than `pilot.turn_gain_ok` (2.5) times what
the model expects, it cuts the throttle in proportion, down to at most
`turn_gain_min_scale`. On the tired battery the pilot was tuned on, this
almost never applies.

Keys (click the video window first): **G** start race, **X** emergency stop,
**M** auto / manual, **1/2** straight speed -/+, **3/4** turn speed -/+,
manual driving like a game: hold **W** to drive (at the straight speed), **S** or **SPACE** to brake
(no reverse), hold **A / D** to steer (lets go back to straight), **C** straight; **P** screenshot, **Q / ESC** quit.
**M** before **G** (or after a stop) starts free manual driving with no race
timer; **M** again stands the car still. Keys also work on the Hebrew layout.

All tuning values are in [`config.yaml`](config.yaml). Each run writes a CSV
log to `runs/<date_time>/log.csv`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Documents

- [3D simulator](docs/simulator.md): how it works, how to match it to the real car, results
- [Architecture and gap analysis](docs/architecture.md): hardware, assumed defaults, structure, threads
- SRS and SOW: kept as project docs (links in the PR description)
