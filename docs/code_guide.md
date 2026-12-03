# How the RC Auto-Driver code works

The program is a loop that sees, decides and drives: it takes the newest camera picture, finds the dashed center line, turns its position into a steering and speed command, and sends that to the car, about 25 times a second. Everything else in the code exists to make that loop safe, testable and easy to tune.

## 1. The big picture

**The car is "dumb", the laptop is the brain.** The toy car has no computer we can program. It only streams video over WiFi and obeys small command packets. So all our code runs on the laptop.

**One frame's journey** (file names in brackets):

1. The camera reader keeps only the newest picture (`hal/udp_car.py`, or `sim/backend.py` in the simulator).
2. The control loop picks it up, unless it is too old (`control/loop.py`).
3. The detector finds the center line in it (`perception/lane.py`).
4. The pilot turns the line's position into steering 0 to 100 and speed 0 to 100 % (`control/lane_pilot.py`).
5. The heartbeat sender sends that command 20 times a second (`safety/heartbeat.py`).
6. The packet builder turns it into the car's 16 bytes (`hal/protocol.py`).
7. Meanwhile the watchdog checks that all of the above is still alive (`safety/watchdog.py`), and the CSV recorder and overlay write down what happened (`telemetry/`).

**The folders, as layers.** Each layer only talks to the one below it, so you can change one without breaking the others.

| Folder | Job | Knows about hardware? |
| --- | --- | --- |
| `hal/` | Talk to the car (real, simulated or fake) | Yes, and nothing else does |
| `safety/` | Keep sending commands; stop the car when something breaks | No |
| `control/` | The loop, the race timer and keys, the pilot | No |
| `perception/` | Find the line in a picture | No |
| `sim/` | The 3D simulator | Pretends to be hardware |
| `telemetry/` | Overlay drawing, CSV log | No |
| `config.py` + `config.yaml` | Every number you can tune | No |

**Tools and libraries used**

| Tool | What it is | What we used it for |
| --- | --- | --- |
| Python 3.10+ | The language | Everything |
| OpenCV (`cv2`) | Image and video library | Reading the RTSP stream, thresholding, drawing the overlay, writing videos, the window and keys, the simulator's `remap` |
| NumPy | Fast math on arrays | Line fitting (`polyfit`), the simulator's per-pixel ray math |
| PyYAML | Reads `.yaml` files | `config.yaml` and the track files |
| `socket` (built in) | Network | Sending UDP packets to the car |
| `threading` (built in) | Run things at the same time | Camera reader, control loop, heartbeat, watchdog |
| `logging`, `dataclasses`, `csv`, `argparse` (built in) | Standard helpers | Logs, typed settings, the CSV file, command-line options |
| pytest | Test runner | 24 automatic tests |
| mypy | Type checker | Catches mistakes like passing the wrong kind of value |

We deliberately avoided neural networks, 3D engines and big frameworks. The SRS asks for something a non-CS student can run and tune, so every part uses the simplest method that works.

## 2. Settings, talking to the car, fresh frames

### Problem 1: tuning without touching the code

**The problem.** A student should be able to change speeds, thresholds or the car's IP without reading Python. And a typo like `straigth_speed` should not silently be ignored.

**The solution.** Every number lives in `config.yaml`, with a comment beside it. `config.py` reads it into **frozen dataclasses**: small typed records that can't be changed while the program runs. A `validate()` function checks the dangerous values at start-up: the packet must be 16 bytes, the heartbeat at least 20 Hz, the turn speed not above the straight speed, and the stop burst must finish inside 0.5 s. Unknown keys are rejected, so typos fail loudly.

**Why YAML and not JSON?** YAML allows comments, so the file explains itself.

### Problem 2: one program, three different cars

**The problem.** We want to run the same driving code on the real car, in the simulator, and on a PC with nothing attached, for tests.

**The solution: a Hardware Abstraction Layer (HAL).** `hal/base.py` defines two "plugs" that every car must offer:

- `Camera`: "give me the newest frame"
- `DriveOutput`: "apply this steering and speed"

There are three implementations behind the plugs. `udp_car.py` drives the real car, `sim/backend.py` drives the simulator, and `mock.py` draws a fake road and just records the commands. `hal/__init__.py` picks one from `backend:` in the config. The rest of the program never knows which one it is talking to. This is the same idea as a USB port: the computer doesn't care which mouse you plug in.

**Speaking the car's language (`hal/protocol.py`).** The car expects a 16-byte UDP packet, copied from the course's base code. Only three bytes change:

| Byte | Meaning | Our mapping |
| --- | --- | --- |
| 9 | Steering | Steering 0 / 50 / 100 becomes 0x40 / 0x80 / 0xC0, in a straight line between them |
| 10 | Throttle | Speed 0 to 100 % becomes 0x80 (stop) to 0xC0 |
| 14 | Checksum | Byte 9 XOR byte 10 XOR byte 11, so the car can spot a corrupted packet |

The rest of the program only uses friendly numbers (0 to 100). Only `PacketBuilder` knows about bytes. If the car steers backwards, `invert_steering: true` flips it in one place.

**Why UDP?** UDP is "fire and forget": fast, no waiting for a reply, but a packet can get lost. That is fine for driving because we send a fresh command many times a second anyway (see the heartbeat, Problem 4).

### Problem 3: never steer on an old picture

**The problem.** Video over WiFi arrives late, and if the program is busy, frames pile up in a queue. Steering on a picture from half a second ago means steering toward where the car *used to be*. At 1 m/s that is 50 cm, more than the lane is wide.

**The solution: a one-slot mailbox (`LatestFrameBuffer` in `hal/base.py`).**

- The camera reader runs in its own **thread** (a second worker running at the same time) and drops each new frame into the slot, **replacing** the old one. Nothing ever queues (FR-34).
- Each frame gets a **time stamp** when it arrives and a running **number**.
- The control loop waits for a frame with a *higher number* than the last one it used, so it never processes the same frame twice (FR-35).
- If the frame is older than 100 ms when the loop gets to it, it is skipped (FR-36).
- When you press G, the loop forgets every frame from before the key press, so the first decision uses a fresh picture (FR-37).

The mailbox uses a `threading.Condition`: the loop sleeps until the camera thread says "new frame", instead of checking again and again and wasting CPU.

## 3. Safety and the main loop

### Problem 4: the car must always hear from us, and stop when things go wrong

**The heartbeat (`safety/heartbeat.py`).** UDP packets can get lost, so one command is not enough. A small thread re-sends the *current* command every 50 ms (20 times a second, NFR-3), whether or not a new frame arrived. The control loop only **sets** the command; the heartbeat owns the **sending**. This split means a slow frame never leaves the car without packets.

**The latch.** The sender has a "locked to neutral" switch. While it is on, it sends stop-and-center no matter what the loop asks for. It starts **on**, so the car stays still until you press G (FR-25). Any stop turns it back on, and only G turns it off.

**The watchdog (`safety/watchdog.py`).** Think of a lifeguard that checks 50 times a second. While the car is allowed to move, it stops the car if:

| Check | Limit | Why |
| --- | --- | --- |
| The control loop hasn't checked in ("petted" the watchdog) | 0.3 s | The loop is stuck, so the last steering would stay on |
| No new camera frame | 1.0 s | Driving blind is never safe (FR-4, FR-13) |
| The heartbeat thread stopped | 3 beats + 0.1 s | The car might keep its last command |
| You pressed X | at once | Emergency stop (FR-28) |

When it trips, it does three things: locks the sender to neutral, sends a **stop burst** of 10 stop packets 20 ms apart *directly* (in case the heartbeat thread is the broken part), and switches the mode to "stopped". The burst takes 0.2 s, well inside the 0.5 s the SRS allows (NFR-6). The race timer ending and quitting the program use the same path, so there is exactly one way to stop the car, and it is tested.

### Problem 5: a loop that is fast, regular and never blocks

**Four workers at once.** The program runs four threads, because some jobs wait on others. Reading video blocks until a frame arrives, and sending must happen on a fixed beat.

| Thread | Pace | Job |
| --- | --- | --- |
| Camera reader | camera frame rate | Fill the one-slot mailbox |
| Control loop | once per new frame | Decide steering and speed |
| Heartbeat | 20 per second | Send the current command |
| Watchdog | 50 per second | Check everyone else |

The main thread only draws the window and reads keys. OpenCV windows must live on the main thread, especially on macOS.

**Why threads and not asyncio?** OpenCV's video reading blocks: it simply waits. asyncio only helps with code written to cooperate, so threads are the simpler fit.

**One loop step (`control/loop.py`):**

1. Wait up to 50 ms for a newer frame, and pet the watchdog either way.
2. Skip the frame if it is older than 100 ms.
3. If 60 seconds have passed, stop the race.
4. Ask the pilot for a command. Use it in auto mode, use the keyboard's command in manual mode, and use neutral otherwise.
5. Hand the command to the heartbeat sender.
6. Write a CSV row and publish the status for the screen.

The loop is **driven by frames, not by a clock**: there is nothing new to decide until a new picture arrives.

**Shared data between threads.** Each shared value sits behind a `threading.Lock`, so two threads never read and write it at the same moment. The race state (mode, timer, speeds) in `control/race.py` works the same way, because keys come from the window thread while the loop reads the speeds.

## 4. The 3D simulator

### Problem 6: a virtual car that looks and moves like the real one

The simulator has four parts: the track, the camera, the car and the "WiFi". All of them are in `rc_autodrive/sim/`.

**The track (`track.py`, `tracks/*.yaml`).** A track file is just a list of points in meters around the loop. A **Catmull-Rom spline** draws a smooth curve through them (a curve that passes exactly through every point, like bending a flexible ruler around pins). The curve is resampled every 5 mm. From it we paint a big top-down picture of the floor, 4 mm per pixel: a slightly noisy gray floor, two solid boundary lines offset to each side, and the center line drawn only where `distance along the track mod (dash + gap) < dash`, which makes the dashes.

**The camera: ray casting (`camera.py`).** This is the heart of the "3D". Imagine a string going from the camera lens out through each pixel of the picture:

1. The camera sits at height h (9 cm) and is tilted down by the pitch (18°). The field of view (100°) sets how spread out the strings are.
2. A string that points down hits the floor. Where it hits depends only on the angle, by similar triangles:

   ```
   t = h / (-r_up),   floor point = t · (r_forward, r_left)
   ```

3. We look up the floor picture's color at that point. That is the pixel's color.
4. Strings that point up, or hit very far away, see the wall color instead.

This is real perspective: lines get thinner and closer together with distance, and curves bend the way they do on the real camera. A full 3D engine would draw the same thing, because our world is a flat floor.

**The speed trick.** The camera is bolted to the car and the floor is flat, so where each string lands, *measured from the car*, never changes. We compute those landing points **once**, at start-up. Every frame we only rotate and shift them by the car's position and heading, then let OpenCV's `cv2.remap` fetch all the colors in one fast call. That brought a frame from 73 ms down to about 8 ms.

**Making it look like a WiFi camera.** After drawing, we add a small blur, random noise, JPEG compression artifacts (the real stream is compressed too) and a tiny up-down shake. We also draw at 2x size and shrink it (**supersampling**), so thin far-away lines don't flicker.

**The car: bicycle model (`car_model.py`).** We treat the car as a bicycle: one front wheel that steers and one rear wheel. Each small time step (1/200 s):

- The steering 0 to 100 becomes a target wheel angle of ±28°. The wheel turns toward it at a limited rate, like a real servo.
- The speed 0 to 100 % becomes a target speed up to 1.6 m/s, reached with limited acceleration.
- The car moves forward along its heading, and the heading changes like this:

```
turn rate = (v / L) · tan(δ)
```

Here v is the speed, L is the wheelbase (10 cm) and δ is the wheel angle. A short car with a big wheel angle turns tightly.

**The WiFi delays (`world.py`).** Commands wait 40 ms before they reach the car, and frames wait 80 ms before they reach the program. This is done with simple queues of (release time, item). Without it, the sim would be easier than reality, and the controller would fail on the real car.

**Scoring.** After every step the world finds the nearest centerline point. That gives the **offset** (how far the car is from the center line) and the **progress** around the track. A lap is counted each time the progress passes one full track length. The car is "off track" when the offset is more than the 22 cm from the center line to the boundary.

**Two ways to run it.**

- **Live** (`backend.py`): a thread steps the physics in real time and hands frames to the same one-slot mailbox as the real camera. To the rest of the program it is just another car.
- **Benchmark** (`benchmark.py`): no threads and no waiting. It renders a frame, lets the pilot decide, then steps physics. A 60-second race takes about 20 seconds to run.

**The numbers are guesses for now.** The camera height, tilt and field of view, and the car's speed and turning, are guesses in `config.yaml` until we measure them from the real FPV video.

## 5. Finding the line and driving with it

### Problem 7: find the dashed center line in a picture (`perception/lane.py`)

**Step 1: threshold.** Convert the picture to gray, then mark every pixel brighter than `line_threshold` (160 out of 255) as "line". Painted lines are bright and the floor is dark, so this one comparison does most of the work (FR-6).

**Step 2: follow the line upward, row by row.** The tricky part is that the boundary lines are bright too. Instead of taking every bright pixel, we start at the bottom row where the line was in the *last* frame, and climb up two rows at a time:

- In each row, group the bright pixels into runs (stretches of bright pixels side by side).
- Pick the run closest to where we expect the line, if it is within `max_jump_px` (18 px). Runs that are too wide are ignored, because they aren't a line.
- If a row has nothing (a **gap between dashes**), keep climbing and let the search window grow a little with each empty row. The next dash is found again.

This "tracking" is why the detector doesn't jump to a boundary line, and why gaps don't break it.

**Step 3: fit a curve.** Through all the points we found, `np.polyfit` fits a straight line in the near region (FR-7), and a gentle curve (2nd order) over the whole height. From these we read:

| Value | How | Used for |
| --- | --- | --- |
| Near point | The line's x in the middle of the bottom strip (near ROI) | How far off-center the car is now |
| Far point | The curve's x at the look-ahead row | Where the line is heading |
| Turn slope | Sideways shift from near to far, divided by their height difference | How sharp the coming turn is, and which way |

```
slope = (x_far - x_near) / (y_near - y_far)
```

If the line isn't visible up to the far row, the angle of the near line is used as the slope instead (FR-40).

**Where is the look-ahead row? (`ground_row`).** We want to look at the floor that the car will reach *after* the delay: speed × latency + a 20 cm margin (FR-47). To turn "x meters ahead" into "row y in the picture", we run the camera math backwards: a floor point d meters ahead is seen at an angle of atan(h / d) below horizontal, minus the camera's tilt, times the focal length in pixels. Faster car means a farther point, so the row moves up the picture. Because it is a formula from the camera settings, nobody has to measure a table by hand.

### Problem 8: turn the line into steering and speed (`control/lane_pilot.py`)

**Steering: a PD controller plus a look-ahead term.**

```
steering = 50 + Kp · e + Kd · Δe + Ks · slope
```

| Term | Meaning | Like a driver who... |
| --- | --- | --- |
| e | Near point's distance from the picture center, scaled to -1 to +1 | ...corrects when they drift off the line (P = proportional) |
| Δe | How much e changed since the last frame | ...eases off the wheel when the correction is already working, so they don't zig-zag (D = derivative) |
| slope | The turn coming up | ...starts turning as the curve begins, not after drifting |

The result is clipped to 0 to 100 (FR-15). We don't use the I (integral) part of the classic PID, because nothing pushes the car steadily to one side, so it isn't needed. That keeps it simpler.

**Speed: slow down before the turn.**

- If |slope| is below `slope_straight` (0.15): drive at the straight speed.
- If |slope| is above `slope_sharp` (0.60): drive at the turn speed.
- In between: slide linearly from one to the other. Sharper turns get lower speeds (FR-18).

The slope comes from the look-ahead point, so the car brakes *before* entering the turn (FR-43). To stop the speed flickering, it only speeds back up after the slope has been small for 4 frames in a row (FR-19).

**When the line is lost.** For the first frames, keep the last steering and drop to the turn speed (FR-10, FR-11). After 1 second without a line, set the speed to 0 (FR-13). The watchdog is a second safety net on top of this.

## 6. Seeing the results, and testing

### Problem 9: show and record what the car decided

- **Overlay (`telemetry/overlay.py`).** It draws on each frame: the fitted center line in **yellow**, the near point (green), the far point (red), the near ROI box and look-ahead row (blue), the frame center (gray), and the text "wheel 45% speed 60%". The same function is used in the live window and in the benchmark videos, so what you see is what was saved.
- **CSV log (`telemetry/recorder.py`).** One row per processed frame: `time_s, frame, wheel, speed` (the columns the assignment asks for), plus mode, frame age, processing time and whether the line was found. Useful for plotting and for checking latency.
- **Benchmark (`sim/benchmark.py`).** It runs a whole race faster than real time and prints laps, best lap, time off track, and average and worst distance from the center. With `--video` it saves `original.mp4`, `overlay.mp4` and `log.csv`. Changing a number in `config.yaml` and re-running it is how you tune: for example, straight speed 100 % with turn speed 70 % leaves the track, so the benchmark finds the limit for you.

### Problem 10: knowing it works without a car

**Automatic tests (`tests/`, run with `pytest`).** 24 tests, each checking one promise from the SRS:

| Test file | Checks |
| --- | --- |
| `test_protocol.py` | Our neutral packet is byte-for-byte the base code's packet; steering 0/50/100 map to 0x40/0x80/0xC0; the checksum |
| `test_config.py` | Typos and unsafe values are refused |
| `test_watchdog.py` | A stuck loop, a camera dropout and the X key each stop the car, and it stays stopped until G |
| `test_app_mock.py` | The whole program on the fake car: heartbeat rate, CSV written, stops at 60 s, stops when frames stop |
| `test_sim.py` | The car starts on the line, the look-ahead row moves up with distance, full left really turns left, losing the line stops the car, and a lap on the oval with 0 s off track |

**Type checking (`mypy --strict`).** Every function says what it takes and returns (`def steering_byte(self, steering: float) -> int`). mypy reads the code without running it and complains when a value of the wrong kind is passed or returned. It found six such spots in the simulator, which were fixed before the PR.

**Logging.** We use Python's `logging` instead of `print`. Every line has a time, a level (INFO, ERROR) and named values like `reason=camera frames stopped`, so you can search a log after a run.

## 7. Try it yourself

1. In `config.yaml`, set `pilot.kd: 0` and run the benchmark. Does the car zig-zag more? (Look at the max offset.)
2. Set `pilot.k_slope: 0`. The car now only reacts to where the line *is*, not where it's going. What happens in the S-bend?
3. Raise `race.straight_speed` and `race.turn_speed` step by step. Which one decides when the car flies off?
4. Set `sim.video_delay_s: 0.3` (a bad WiFi). Then raise `pilot.latency_s` to match. Does looking farther ahead save it?
5. Make your own track: copy `tracks/oval.yaml`, move the points, and run `python -m rc_autodrive.sim.benchmark --track yourtrack.yaml --video`.
