# Ex4 SRS: Autonomous RC Car

Recreated from the SRS "SRS - Autonomous Toy Car Lane Following (Exercise 4)", dated Nov 30, 2026. Section 8 (Simulation) was added on Dec 2, 2026.

## 1. Introduction

### 1.1 Purpose

This document specifies the requirements for software that drives a small WiFi camera car around a race track on its own. The car follows the dashed center line, stays inside the track boundaries, and completes as many laps as possible in 60 seconds. The audience is the course staff and the student team.

### 1.2 Scope

The system runs on a laptop that is connected to the car over WiFi. It reads the car's live camera stream, detects the dashed center line, computes steering and speed, and sends drive commands back to the car.

In scope:

- Lane following along the dashed center line, through left and right turns
- Dynamic speed: full speed on straights, slower before and during turns
- A 60-second race mode with automatic stop
- Adjustable speed settings for straights and turns, changed with the keyboard while the program runs
- Manual keyboard override and a safe stop

Added to scope (section 8): a 3D simulation of the car and track that matches the real FPV video, where the same controller is developed and tested before it drives the real car, plus the overlay video and CSV log the assignment asks for.

Out of scope:

- Obstacle detection, depth estimation and mapping
- Automatic lap counting (laps are counted by the observer)
- Changes to the car's hardware or firmware

### 1.3 Definitions

| Term | Meaning |
| --- | --- |
| Center line | The dashed line painted in the middle of the track, between the two lanes |
| Track boundaries | The outer edge lines of the track |
| Dash / gap | One painted segment of the center line / the empty space between two segments |
| ROI | Region of interest: the part of the camera frame that the software analyses |
| Near ROI / look-ahead ROI | The strip at the bottom of the frame (close to the car) / a strip higher in the frame (farther ahead on the track) |
| Near point / far point | The center of the detected line in the near ROI / in the look-ahead ROI |
| Turn slope | Horizontal shift of the line between the near point and the far point, divided by their vertical distance in pixels. Its sign gives the turn direction; its size gives how sharp the turn is |
| Steering error | Horizontal distance, in pixels, between the near point and the center of the frame |
| Steering value | The steering command used by the software, from 0 to 100: 0 = full left, 50 = straight, 100 = full right |
| PD controller | Proportional-derivative controller that turns the steering error into a steering value |
| End-to-end latency | Total delay from the moment the camera captures a scene until the car acts on the command computed from it: video transfer + frame processing + command transfer |
| Stale frame | A frame that waited in a buffer and no longer shows where the car is now |
| Heartbeat | Re-sending the current drive command at a fixed rate so the car does not time out |
| RTSP | Real Time Streaming Protocol, used by the car to stream video |
| UDP | User Datagram Protocol, used to send drive commands to the car |

### 1.4 References

- Race Ex4 assignment brief (course exercise 4)
- Lecturer's exercise document I2SE_Exe4, including the guideline that the repository must suit the common student, not only CS students: keep the design simple and clear
- [naomital/my-car-control](https://github.com/naomital/my-car-control/tree/master): base code for WiFi connection, video stream and UDP drive commands (`beginner_car_control.py`)
- IEEE 830 / ISO/IEC/IEEE 29148: structure of this SRS

## 2. Overall description

### 2.1 Product perspective

The product extends the manual keyboard controller in the base repository. It reuses its WiFi connection, RTSP video reading and UDP drive packets, and replaces the human driver with a vision-based autopilot. The keyboard stays available for start, stop, tuning and emergency override.

### 2.2 Design approach: follow the center line

The car follows the dashed center line, not the two outer boundaries. Because the car drives on top of the center line, the line stays near the middle of the frame, even in turns. The outer boundaries tend to leave the frame in sharp turns. Driving in the middle of the track is allowed for this toy race, so there is no need to compute a lane center from two boundaries.

The dashed line has gaps, so some frames show little or no line. The design closes these gaps in three ways:

1. A tall ROI: the analysed strip is taller than one gap, so it always holds at least one dash.
2. Line fitting: a straight line or a low-order polynomial is fitted through all dashes in the ROI. This gives the line's position and its angle.
3. Short-term memory: when no line is found, the last steering command is kept for a short time.

The outer boundaries are a fallback. If the center line is lost for longer than the memory window, the system steers away from the closest boundary.

**Turn detection by look-ahead.** The system finds the line in two places: a near point in the bottom ROI and a far point in a look-ahead ROI higher in the frame. The slope between the two points shows how sharp the coming turn is and which way it bends:

```
slope = (x_far - x_near) / (y_near - y_far)
```

A slope near 0 means a straight. A larger slope, in either direction, means a sharper turn. The steering value uses both the steering error at the near point and the slope, so the car starts to turn as the curve begins.

**Speed from the slope.** The throttle drops as the slope grows. It runs at the straight speed while the slope is below a straight threshold, falls gradually, and reaches the turn speed at a sharp-turn threshold. Because the slope comes from the look-ahead point, the car slows before it enters the turn, not inside it.

**Latency compensation.** Every decision is made on a picture that is already old. The total delay is the video transfer from camera to laptop, plus the processing time, plus the command transfer from laptop to car. During this delay the car keeps moving, so the look-ahead point is placed far enough ahead to cover it:

```
d_look-ahead = v × t_latency + d_margin
```

At a higher speed the look-ahead ROI moves farther up the frame, so the car reacts in time and not late.

**Fresh frames only.** Video frames can pile up in a buffer when processing or WiFi is slow. Processing them in order would make the car react to where it was, not where it is. The system therefore reads frames in a separate thread, keeps only the newest one, and skips any frame that is too old.

### 2.3 User classes

| User | Needs |
| --- | --- |
| Student operator, not necessarily from CS | Start the race with one command and one key, change speeds with simple keys, read clear on-screen status |
| Developer / maintainer (student team) | Readable code, all tuning values in one place, simple steps to adapt to a different track |
| Course staff | Run the program from the README and judge laps completed in 60 seconds |

### 2.4 Operating environment

- Car: the "Tech FPV Car" toy RC car with a roof-mounted WiFi camera, or a car with the same protocol
- Computer: a laptop with Python 3.8+ and OpenCV (`opencv-python`), on Windows, macOS or Linux
- Network: the laptop joins the car's own WiFi network. Defaults: car IP 172.16.11.1, UDP control port 23458, video at `rtsp://172.16.11.1/live/ch00_1`
- Track: a closed loop with left and right turns, two lanes, a dashed center line and marked outer boundaries

### 2.5 Constraints

- Simple: the design and the code must be as simple, clear and direct as possible, so a common student, not only CS students, can run, understand and tune them. Each feature uses the simplest method that meets its requirement. It uses classic image processing (thresholding and line fitting), not neural networks or training data.
- Few dependencies: Python, OpenCV and NumPy only.
- WiFi latency: video and commands travel over WiFi, so every frame arrives late. The design must keep processing light, process the newest frame only, and compensate for the total delay when it looks ahead.
- The drive packet format is fixed by the car's firmware: a 16-byte packet with steering at byte 9, throttle at byte 10 and an XOR checksum at byte 14.
- Steering is set as a steering value from 0 to 100: 0 = full left, 50 = straight, 100 = full right. Only the packet builder converts it to the car's steering byte (0x40 to 0xC0, center 0x80). Throttle byte 0x80 is stop.

### 2.6 Assumptions and dependencies

- The center line and the boundaries are clearly marked and contrast with the track surface (the operator reports this is so).
- Lighting is roughly even across the track. Strong reflections or shadows may need a retuned threshold.
- The camera faces forward and down at a fixed angle that does not change during a race.
- The car's battery is charged. Speed values tuned on a full battery may need adjustment as it drains.

## 3. System architecture

The laptop sees, decides and drives the car over WiFi.

- **Toy car** (WiFi camera, steering motor, drive motor) sends video frames (RTSP) to the laptop and receives drive packets (UDP).
- **Laptop (Python + OpenCV)**, main path, left to right:
  - Read frame: newest frame only, own thread, no queue
  - Find center line: threshold + line fit, 2 ROIs + gap memory
  - Steer and speed: slope from 2 points, slow before turns
  - Send command: 16-byte UDP packet, heartbeat 20 per s
- **Laptop, support blocks:**
  - Screen view (fed by Find center line): ROI, line, status, time left, speeds
  - Race control (feeds Steer and speed): start, 60 s timer, stop, speed limits
  - Operator keys (feed Race control): G start, X stop, M mode, 1-4 speeds

All processing runs on the laptop. The car only streams video and carries out drive packets. Each frame passes once through the top row; race control sets the limits for steering and speed, and the operator can override at any time.

## 4. Functional requirements

Priority: **Must** = required to pass the race; **Should** = expected, can be simplified if time runs out.

### 4.1 Connection, video and fresh frames

| ID | Requirement | Priority |
| --- | --- | --- |
| FR-1 | The system shall open the car's RTSP video stream and set the video buffer to one frame. | Must |
| FR-34 | A separate frame-reading thread shall read frames from the stream all the time and keep only the newest one. A new frame replaces the previous one; frames are never queued. | Must |
| FR-35 | The control loop shall always take the newest frame and process each frame at most once. If no new frame has arrived, it shall wait for the next one instead of processing an old one again. | Must |
| FR-36 | Each frame shall get a time stamp when it arrives. A frame older than the maximum frame age (configurable, default 100 ms) shall be skipped. | Must |
| FR-37 | Before the race starts, the system shall drop all frames that arrived earlier, so the first decision is made on a fresh frame. | Must |
| FR-2 | The system shall resize each frame to a fixed processing size (default 320×240) before analysis. | Must |
| FR-3 | If the stream cannot be opened, the system shall print the URL it tried and short troubleshooting steps, then exit. | Must |
| FR-4 | If frames stop arriving during a race, the system shall stop the car. | Must |

### 4.2 Center line detection

| ID | Requirement | Priority |
| --- | --- | --- |
| FR-5 | The system shall analyse a near ROI at the bottom of the frame that is taller than the gap between two dashes. | Must |
| FR-6 | The system shall separate the line color from the track surface by a brightness or color threshold, set in the configuration. | Must |
| FR-7 | The system shall fit one line or a low-order polynomial through all line pixels found in the ROI. | Must |
| FR-8 | From the fitted line, the system shall compute the near point and the steering error (near point against frame center). | Must |
| FR-9 | The system shall analyse a look-ahead ROI higher in the frame and find the far point of the line in it. Its position is set by the latency compensation in 4.9. | Must |
| FR-38 | The system shall compute the turn slope between the near point and the far point: horizontal shift divided by vertical distance, in pixels. | Must |
| FR-39 | The sign of the turn slope shall give the turn direction (left or right). Its size shall be used as the measure of turn sharpness for steering and speed. | Must |
| FR-40 | If the far point is not found, the system shall use the angle of the line fitted in the near ROI as the turn slope. | Should |

### 4.3 Lost line handling

| ID | Requirement | Priority |
| --- | --- | --- |
| FR-10 | When no line is detected, the system shall keep the last steering command for a configurable number of frames (default 5). | Must |
| FR-11 | While the line is missing, the system shall reduce speed to the turn speed. | Must |
| FR-12 | If the line is still missing after the memory window, the system shall use the outer boundaries to steer back toward the middle of the track. | Should |
| FR-13 | If neither the line nor a boundary is found for a configurable time (default 1 second), the system shall stop the car. | Must |

### 4.4 Steering control

| ID | Requirement | Priority |
| --- | --- | --- |
| FR-14 | The system shall compute the steering value from the steering error with a PD controller, plus a term proportional to the turn slope, so the car starts turning as the curve begins. All gains are configurable. | Must |
| FR-15 | The steering value shall be a number from 0 to 100: 0 = full left, 50 = straight, 100 = full right. Values outside this range shall be clipped to it. | Must |
| FR-41 | The steering value may be continuous or in fixed steps (configurable step size, default 1). | Should |
| FR-42 | Only the packet builder shall convert the steering value to the car's steering byte, linearly: 0 → 0x40, 50 → 0x80, 100 → 0xC0. If the car turns the wrong way, one configuration switch shall reverse the direction. | Must |
| FR-16 | The system shall run detection and control once per new frame. | Must |

### 4.5 Dynamic speed

| ID | Requirement | Priority |
| --- | --- | --- |
| FR-17 | While the size of the turn slope is below the straight threshold, the system shall drive at the straight speed (the car's full speed by default). | Must |
| FR-18 | As the size of the turn slope grows from the straight threshold to the sharp-turn threshold, the system shall lower the throttle step by step from the straight speed to the turn speed. Sharper turns get lower speed. | Must |
| FR-43 | Because the turn slope comes from the look-ahead point, the slow-down shall start before the car enters the turn. | Must |
| FR-19 | The system shall go back to the straight speed only after the slope has been below the straight threshold for a few frames, so speed does not flicker. | Should |
| FR-20 | The straight threshold and the sharp-turn threshold shall be configurable. | Must |

### 4.6 Speed adjustment by the operator

| ID | Requirement | Priority |
| --- | --- | --- |
| FR-21 | The operator shall be able to raise or lower the straight speed with two keys while the program runs. | Must |
| FR-22 | The operator shall be able to raise or lower the turn speed with two other keys while the program runs. | Must |
| FR-23 | The turn speed shall never be set above the straight speed. | Must |
| FR-24 | The current straight and turn speeds shall be shown on screen and saved, so the next run starts with the last tuned values. | Should |

### 4.7 Race mode and operator control

| ID | Requirement | Priority |
| --- | --- | --- |
| FR-25 | The car shall stay still after launch until the operator presses the start key. | Must |
| FR-26 | The start key shall start autonomous driving and a 60-second race timer at the same moment. | Must |
| FR-27 | When the timer reaches 60 seconds, the system shall stop the car and center the steering. | Must |
| FR-28 | The operator shall be able to stop the car at any moment with one key (emergency stop). | Must |
| FR-29 | The operator shall be able to switch between autonomous and manual keyboard driving. | Should |
| FR-30 | On quit, error or Ctrl+C, the system shall send stop-and-center several times before closing. | Must |

### 4.8 Display

| ID | Requirement | Priority |
| --- | --- | --- |
| FR-31 | The video window shall draw both ROIs, the detected line, the near and far points, the line between them and the frame center. | Must |
| FR-32 | The window shall show mode (waiting / auto / manual / stopped), time left, steering value (0 to 100), throttle, turn slope, frame age, processing time, the two speed settings and whether the line is found. | Must |
| FR-33 | The window shall show a one-line key guide. | Should |

### 4.9 Latency compensation

| ID | Requirement | Priority |
| --- | --- | --- |
| FR-44 | The system shall treat the end-to-end latency as three parts: video transfer (camera to laptop), frame processing, and command transfer (laptop to car). | Must |
| FR-45 | The system shall measure the frame processing time on every frame. | Must |
| FR-46 | The video transfer and command transfer delays shall be measured once with a simple calibration (for example, filming a running stopwatch on the laptop screen and comparing it with the shown frame) and stored in the configuration. | Must |
| FR-47 | The system shall set the look-ahead distance to the current speed × the end-to-end latency + a safety margin, and place the look-ahead ROI at the frame row that matches this distance. | Must |
| FR-48 | The mapping from look-ahead distance to frame row shall be a short table or a straight-line formula in the configuration, measured once with the camera on the car. | Must |
| FR-49 | If the measured processing time rises, the look-ahead distance shall grow with it, within the frame limits. | Should |

## 5. Non-functional requirements

| ID | Category | Requirement |
| --- | --- | --- |
| NFR-1 | Performance | Processing one frame (detection + control) shall take under 30 ms on a typical student laptop. |
| NFR-2 | Performance | The control loop shall run at 15 frames per second or more. |
| NFR-3 | Performance | Drive commands shall be re-sent at least 20 times per second (heartbeat), even when no new frame has arrived. |
| NFR-14 | Low latency | The age of every processed frame shall stay under the maximum frame age (default 100 ms) during a full 60-second race. The delay shall not grow over time. |
| NFR-15 | Low latency | The end-to-end latency shall be measured and recorded in the configuration; target under 200 ms. |
| NFR-4 | Reliability | The car shall complete 3 laps in a row without leaving the track boundaries at the tuned speeds. |
| NFR-5 | Reliability | A single missed frame or a single gap in the center line shall not cause a visible swerve. |
| NFR-6 | Safety | The car shall be stopped and centered within 0.5 seconds of an emergency stop, the end of the race timer, or program exit. |
| NFR-7 | Usability (simplicity) | A non-CS student shall be able to install, connect and start a race by following the README in under 15 minutes. |
| NFR-8 | Usability (simplicity) | Installation shall need one `pip install` command. Starting shall need one `python` command and one key press. |
| NFR-16 | Simplicity | Each part of the design shall use the simplest, most direct method that meets its requirement. Steering values, speeds and thresholds shall use plain, readable units (steering 0 to 100). |
| NFR-9 | Usability (visual feedback) | The on-screen view shall show what the car "sees" (ROIs, line, near and far points) so students can understand and tune it. |
| NFR-10 | Maintainability | All tuning values (network, ROIs, threshold, gains, speeds, slope thresholds, latency values, timers, keys) shall be in one clearly marked configuration block at the top of the code. |
| NFR-11 | Maintainability | The code shall stay small: one main script, plus the existing base controller if reused. |
| NFR-12 | Portability | The software shall run on Windows, macOS and Linux with no code changes. |
| NFR-13 | Adaptability | Moving to a different track, car speed or lighting shall need only configuration changes (threshold, ROIs, speeds, latency values), not code changes. |

## 6. External interfaces

### 6.1 Hardware and communication interfaces

| Interface | Protocol | Details |
| --- | --- | --- |
| Video in | RTSP over WiFi | `rtsp://172.16.11.1/live/ch00_1`, read with OpenCV by a separate frame-reading thread; buffer size 1; only the newest frame is kept, with its arrival time stamp |
| Drive commands out | UDP over WiFi | Car 172.16.11.1, port 23458; 16-byte packet; steering at byte 9, throttle at byte 10, checksum at byte 14 = XOR of bytes 9, 10 and 11 |
| Steering value → steering byte | Inside the software | Steering value 0 to 100 mapped linearly to byte 9: 0 (full left) → 0x40, 50 (straight) → 0x80, 100 (full right) → 0xC0 |
| Heartbeat | UDP | Current command re-sent every 50 ms (20 per second) |

### 6.2 User interface: keyboard

The video window must have keyboard focus and an English keyboard layout. Manual keys are the same as in the base controller.

| Key | Action |
| --- | --- |
| G | Start the race: autonomous driving + 60-second timer |
| X | Emergency stop: throttle off, steering centered, autopilot off |
| M | Switch between autonomous and manual driving |
| 1 / 2 | Lower / raise the straight speed |
| 3 / 4 | Lower / raise the turn speed |
| W / S / A / D / C / SPACE | Manual: forward / backward / steer left / steer right / center / stop throttle |
| P | Save a screenshot of the camera view (for tuning and documentation) |
| Q / ESC | Stop the car and quit |

### 6.3 Software interfaces

- Python 3.8 or later
- OpenCV (`opencv-python`) for video, image processing and the window
- NumPy for line fitting
- A small configuration file (JSON) that stores the last straight and turn speeds (FR-24)

## 7. Acceptance criteria

The system is accepted when all tests below pass on the course track.

| Test | Covers | Pass condition |
| --- | --- | --- |
| T-1 Connect | FR-1 to FR-3 | Live video appears within 5 seconds of start; a wrong IP gives the troubleshooting message |
| T-2 Wait for start | FR-25, FR-37 | The car does not move until G is pressed; the first frame used after G is fresh |
| T-3 Straight | FR-5 to FR-8, FR-17 | On a straight section the car stays on the center line at the straight speed |
| T-4 Turns | FR-9, FR-18, FR-19, FR-38 to FR-40, FR-43 | The slope on screen grows before each turn; the car slows before each left and right turn, slows more in sharper turns, stays inside the boundaries and does not flip |
| T-5 Gaps | FR-10, FR-11, NFR-5 | The car passes dash gaps with no visible swerve |
| T-6 Line lost | FR-12, FR-13 | With the line covered, the car steers back or stops within 1 second |
| T-7 Speed keys | FR-21 to FR-24 | Keys 1-4 change the speeds on screen and in the car's behavior; the turn speed cannot pass the straight speed |
| T-8 Race | FR-26, FR-27, NFR-4 | The car drives laps on its own and stops by itself at 60 seconds; the observer records the number of laps |
| T-9 Safety | FR-28, FR-30, NFR-6 | X, Q and Ctrl+C each stop the car within 0.5 seconds |
| T-10 New user | NFR-7, NFR-8 | A non-CS student starts a race from the README in under 15 minutes |
| T-11 Steering range | FR-15, FR-41, FR-42 | Steering values 0, 50 and 100 turn the wheels full left, straight and full right |
| T-12 Fresh frames | FR-34 to FR-36, NFR-14 | During a 60-second run the frame age on screen stays under the maximum and does not grow; no old frame is processed |
| T-13 Latency | FR-44 to FR-49, NFR-15 | The calibration gives a stored latency value; at full speed the far point moves up the frame and the car starts slowing before the turn entry |

## 8. Simulation

Added to cover the assignment's simulation requirement. The controller is built and tuned in a 3D simulation first, then the same code drives the real car. The simulation must be as close as possible to the real FPV video and to how the real car moves.

### 8.1 Design approach

The simulator is a 3D scene: a flat track floor, the room around it, lighting and the car with its roof camera. A virtual camera placed at the measured height, angle and field of view of the real camera renders each frame. The car moves with a simple kinematic model (bicycle model) fitted to the real car's speed and turning radius. The controller talks to the simulator through the same interface it uses for the real car: get the newest frame, send steering and throttle.

The simulator may use one extra 3D package (chosen in the simulator review). This is an exception to the dependency rule in 2.5 that applies only to the simulator; the race program on the real car keeps to Python, OpenCV and NumPy.

### 8.2 Simulation functional requirements

| ID | Requirement | Priority |
| --- | --- | --- |
| SIM-1 | The simulator shall render the scene in 3D from a virtual camera that matches the real camera's height, downward angle, field of view, resolution and frame rate, measured from the course FPV videos. | Must |
| SIM-2 | The track shall be a 3D floor with a closed loop, left and right turns, two lanes, a dashed center line and outer boundaries. Its line widths, dash and gap lengths, track width and colors shall match the real track. | Must |
| SIM-3 | The track layout shall be loaded from a configuration file, so a new track can be added without code changes. | Must |
| SIM-4 | The floor texture and colors shall be taken from frames of the real video, so the line detector sees similar contrast in sim and on the car. | Should |
| SIM-5 | The scene shall have adjustable lighting, including brightness changes, reflections and shadows, to test the line threshold. | Should |
| SIM-6 | The car shall move with a kinematic bicycle model. Steering 0 to 100 maps to the wheel angle; throttle maps to speed with an acceleration limit. Maximum speed and minimum turning radius shall be fitted to the real car. | Must |
| SIM-7 | The camera shall be fixed to the car and move with it, with optional small pitch and roll shake to imitate the real car's motion. | Should |
| SIM-8 | The simulator shall add a configurable delay to video and to commands, and may drop frames, to imitate the WiFi link (section 4.9). | Must |
| SIM-9 | The simulator shall add optional image effects seen in the real stream: blur, noise, compression artifacts and lens distortion. | Should |
| SIM-10 | The controller shall connect to the simulator and to the real car through the same interface (get newest frame; send steering value and throttle). Switching between them shall be one configuration value. | Must |
| SIM-11 | The simulator shall support the same keys and race mode as the real car (section 6.2): G start, 60-second timer, X stop, M mode, 1 to 4 speeds. | Must |
| SIM-12 | The simulator shall detect when the car leaves the lane and count laps automatically. This is for benchmarks only; real races are still counted by the observer. | Must |
| SIM-13 | The simulator shall be able to run faster than real time with no window, for benchmark runs. | Should |

### 8.3 Overlay and recording

These apply to the simulator, to recorded FPV videos and to the real car.

| ID | Requirement | Priority |
| --- | --- | --- |
| REC-1 | The system shall draw the detected lane center in yellow on each frame, with the required wheel value (0 to 100%, 50% = straight) and speed. | Must |
| REC-2 | The system shall run on a recorded FPV video file, without a car, and produce the overlay video. | Must |
| REC-3 | Each run shall save the original video, the overlay video and a CSV file with time, frame, wheel and speed, at the original video frame rate. | Must |
| REC-4 | Each run shall save the configuration values it used, next to its recordings. | Should |

### 8.4 Benchmark

| ID | Requirement | Priority |
| --- | --- | --- |
| BEN-1 | A benchmark script shall run the controller on a fixed set of simulated tracks and report laps in 60 s, time out of lane, mean and maximum distance from the center line, and mean speed. | Must |
| BEN-2 | The benchmark shall also run on the course FPV videos and report how far the detected center is from a hand-marked center on sample frames. | Should |
| BEN-3 | A simple parameter sweep shall try combinations of gains, speeds and thresholds and save the best set to the configuration. | Should |

### 8.5 Simulation non-functional requirements

| ID | Category | Requirement |
| --- | --- | --- |
| NFR-SIM-1 | Realism | A side-by-side view of a sim frame and a real frame from the same spot on the track shall look alike: same line positions within a few pixels, similar colors and perspective. |
| NFR-SIM-2 | Realism | With the same settings, the controller's steering on sim frames and on real video frames of the same track section shall agree closely. |
| NFR-SIM-3 | Performance | The simulator shall render at 30 frames per second or more on a typical student laptop. |
| NFR-SIM-4 | Simplicity | The simulator shall install with one `pip install` command and start with one `python` command, on Windows, macOS and Linux. |

### 8.6 Simulation acceptance tests

| Test | Covers | Pass condition |
| --- | --- | --- |
| T-S1 Look-alike | SIM-1, SIM-2, SIM-4, NFR-SIM-1 | Side-by-side sim and real frames match in perspective, line positions and colors |
| T-S2 Car motion | SIM-6 | Sim car's top speed and smallest turn circle are within 10% of the real car's |
| T-S3 Same code | SIM-10 | The controller runs on sim and real car with only the backend setting changed |
| T-S4 Sim lap | SIM-11, SIM-12 | The controller drives a full simulated lap in under 60 s without leaving the lane, 3 times in a row |
| T-S5 Latency | SIM-8 | With the measured real latency set in the sim, the car still completes the lap |
| T-S6 Overlay video | REC-1 to REC-3 | A course FPV video produces an overlay video and a CSV with one row per frame |
| T-S7 Benchmark | BEN-1 | The benchmark prints the metrics table for every sim track |
