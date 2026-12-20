# Race pilot: model-based steering, speed planning, a map of the track

Branch `race-control-planning`, from `main`. The ideas are taken from three
open-source projects and rewritten small, for this car (one low camera, WiFi,
no odometer):

| Idea | From | Here |
|---|---|---|
| Pure pursuit whose look-ahead grows with speed | F1TENTH | `control/steering.py: pure_pursuit` |
| LQR lateral control: feedback on lateral + heading error, plus a curvature feedforward | Apollo (control module, LQR) | `control/steering.py: lqr` |
| MPC with a preview of the curvature ahead and the steering lock as a hard limit | Apollo (MPC controller) | `control/steering.py: mpc` |
| Speed profile: curvature limit, forward pass (acceleration), backward pass (braking) | F1TENTH / Apollo speed planning | `control/speed_profile.py` |
| Map the track on lap 1, plan a racing line and a speed profile on the map | F1TENTH | `control/track_map.py` |
| Simulated latency, and testing on cars that differ from the model | DonkeyCar simulator, sim-to-real practice | `sim/benchmark.py --randomize`, `SimConfig` knobs |

Apollo's code is not imported: it is a full-size car stack (CAN bus, GPS,
lidar, HD maps). The control ideas are a few dozen lines each.

## What happens each frame (`control/race_pilot.py`)

1. **Lines.** The dashed center line is found as before. New: the two solid
   edge lines are tracked too (`perception/lane.py: _edges`), and a long line
   with no gap is not taken for the center line. Line points go onto the floor
   with the camera model (`to_ground`) and become a path (`control/path.py`).
2. **Center line lost?** The path becomes an edge line moved a half lane
   width inward (the width is learned while both lines are in view). With
   both edges in view, the one whose lane center continues where the car was
   wins; a path that jumps is used only after it holds still for 3 frames.
   With no path at all the car keeps its last turn, slowly, and stops after
   `lost_stop_s`.
3. **Delay.** The path is seen from where the car will be when the command
   lands: the commands of the last `latency_s` are replayed through the car
   model (`Predictor`).
4. **Steering.** `pilot.steering`: `mpc` (default), `lqr` or `pursuit`.
5. **Speed.** A speed profile over the seen path, which must end at the turn
   speed (what is past the view is unknown: this is what stops the car from
   speeding into a corner it cannot see yet). Once the map is learned it
   plans `map_horizon_m` further, over the map.
6. **Real speed.** `SpeedObserver` measures how far the floor slides between
   frames on straights (a top view of the floor, phase correlation). Real
   speed / model speed is the gain; the throttle is divided by it, and the
   delay prediction and the map use real distances. A charged battery no
   longer means a car that is 3x faster than the pilot thinks.

The operator's speeds (keys 1-4) are now speed targets in % of
`car.max_speed_mps`: straight_speed is the top speed, turn_speed is the speed
the car must be able to slow to before what it cannot see.

## The track map

During lap 1 the curvature driven is recorded along the distance driven. The
lap is closed when everything driven since L meters ago repeats what was
driven before (correlation over at least a third of a lap, and the lap turns
by 360 degrees). Later laps dead-reckon the position and correct it by
matching the last 1.2 m of curvature against the map.

The racing line (`pilot.raceline`) is off by default: a minimum-curvature line
needs the car off the dashed line, and in the simulator the dashed line then
leaves the camera's view in tight bends; laps got slower. It is limited to
`raceline_max_m` (5 cm) when turned on.

## Results in the simulator (60 s, `config.yaml`)

| Track | Pilot | throttle cap 60 % | throttle cap 100 % |
|---|---|---|---|
| default | PD lane pilot (main) | 15.9 s / lap | 14.2 s / lap |
| default | race pilot, MPC | 14.4 s | **8.6 s** |
| oval | PD lane pilot (main) | 9.2 s | 8.4 s |
| oval | race pilot, MPC | 8.7 s | **5.1 s** |

No time off the track in any of these. LQR is within 0.1 s of MPC; pure
pursuit leaves the track on `default` at full speed.

Center line rubbed off in a bend (`sim.missing_center`): with the edge
fallback the car drives on at full speed (1.0 m and 2.0 m gaps in the first
bend, 1.5 m at 9 m); without it the car stops or leaves the track.

Randomized cars (`--randomize 12`, 40 s, speed 0.6-1.6x, steering lock
0.8-1.2x per side, video jitter up to 80 ms, up to 10 % dropped frames,
light 0.7-1.25, camera tilt +-2 degrees, camera height +-10 %): PD pilot 7/12
stay on the track, race pilot (MPC) 10/12. The two failures both had the
camera tilted ~2 degrees up from what the model says: the camera's tilt and
height must be measured.

```bash
python -m rc_autodrive.sim.benchmark --track oval                 # race pilot (config.yaml)
python -m rc_autodrive.sim.benchmark --randomize 12 --duration 40 # robustness
```

## On the real car: `config.paper.yaml`

The first real-car run of this branch (log 2026-12-20) used `config.yaml`,
main's generic simulator car (camera 9 cm high tilted 18 degrees, 1.6 m/s,
white lines on a dark road). The pilot projected the black paper lines with
the wrong camera, swung the wheel between full locks, drove in circles at
40-50 % throttle, and the track-map search cost 45-115 ms every 10 cm. Fixed:

- `config.paper.yaml`: the 6401 on paper (values measured on the car where
  known, ASSUMED where not), `line_polarity: dark`.
  `py -m rc_autodrive --config config.paper.yaml --backend udp`
- the lap search scores every lap length with one FFT, every 10-25 cm of
  driving: under 2 ms;
- the MPC plans a fixed distance ahead (12 cm) at toy-car speeds;
- the speed observer compares frames several frames apart (the 6401 moves
  ~2 mm per frame) and blurs out sensor noise.

In the simulator with this profile on `tracks/small.yaml` (the default track
at a quarter size: 8-11 cm bends, like the boards), MPC and LQR drive full
laps with 0.5-0.6 cm mean offset; main's PD pilot leaves the track after 16 s.
A car three times faster than the model (charged battery) stays on, at ~0.06
m/s instead of 0.16 m/s without the observer.

## Measurements that would make the simulator match the real car

The simulator on this branch still uses `main`'s generic car and dark road.
To make it one-to-one:

1. **Camera**: lens height above the floor (mm), tilt (degrees, 0 = level),
   how far ahead of the rear axle it sits. Easiest: put tape marks on the
   floor at 10, 20, 30, 50 cm ahead and 5 cm to each side, park the car at the
   start and save a frame (P key).
2. **Wheelbase** (axle to axle, mm).
3. **Steering lock, each side**: the circle the car drives at full left and at
   full right, slowly (diameter in cm). The two sides differ on this car.
4. **Steering speed**: how long from straight to full lock (slow-motion video).
5. **Speed per throttle**: time over 1 m at 20, 30, 40, 50, 60 %, once with a
   full battery and once with a tired one.
6. **Coasting**: how far the car rolls after the throttle goes to 0 from a
   steady 40 %.
7. **Delay**: film the laptop screen and the car together in slow motion,
   press a steering key: time until the wheels move, and until the picture
   on screen moves.
8. **Track**: board size, lane width, line width, dash and gap length (or a
   photo from straight above with a ruler on the board).
