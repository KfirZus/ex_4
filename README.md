# Ex4: RC Auto-Driver

Autonomous lane following for the "Tech FPV Car" WiFi toy car: a laptop reads
the car's camera over WiFi, finds the dashed center line and sends steering
and speed back, to drive as many laps as possible in 60 seconds without
leaving the lane.

**Status:** the car drives itself in the 3D simulator: center-line
detection, steering, slope-based speed and the yellow overlay are in. The
real car is not tested yet; camera and car values in `config.yaml` are
assumptions until measured.

![Simulator view](docs/sim_overlay.png)

## Quick start

```bash
pip install -r requirements.txt
python -m rc_autodrive                   # 3D simulator window: click it, press G
python -m rc_autodrive.sim.benchmark     # 60 s simulated race, prints laps and offsets
python -m rc_autodrive.sim.benchmark --video   # + original video, overlay video, CSV
python -m rc_autodrive --backend mock    # fake camera, no driving (tests the safety parts)
python -m rc_autodrive --backend udp     # real car: join the car's WiFi first
```

Keys (click the video window first): **G** start race, **X** emergency stop,
**M** auto / manual, **1/2** straight speed -/+, **3/4** turn speed -/+,
**W A S D C SPACE** manual driving, **P** screenshot, **Q / ESC** quit.

All tuning values are in [`config.yaml`](config.yaml). Each run writes a CSV
log to `runs/<date_time>/log.csv`.

## Race pilot (branch `race-control-planning`)

`pilot.mode: race` (the default in `config.yaml`) drives with a model-based
pilot: MPC / LQR / speed-scaled pure pursuit steering (`pilot.steering`), a
speed profile that brakes before bends, a map of the track learned on lap 1,
a camera-based speed measurement, and steering by the solid edge lines when
the dashed line is lost. `pilot.mode: lane` is the original PD pilot. Design,
results and the measurements the simulator needs: [docs/race_pilot.md](docs/race_pilot.md).

**Real car (WLtoys 6401 on the paper boards): use `--config config.paper.yaml`.**
`config.yaml` is the generic simulator car.

```bash
py -m rc_autodrive --config config.paper.yaml --backend udp          # real car
python -m rc_autodrive.sim.benchmark --config config.paper.yaml     # the same profile in the sim
python -m rc_autodrive.sim.benchmark --track oval --track default
python -m rc_autodrive.sim.benchmark --randomize 12 --duration 40   # cars unlike the model
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Documents

- [3D simulator](docs/simulator.md): how it works, how to match it to the real car, results
- [Architecture and gap analysis](docs/architecture.md): hardware, assumed defaults, structure, threads
- [Race pilot](docs/race_pilot.md): steering laws, speed planning, track map, edge fallback, robustness
- SRS and SOW: kept as project docs (links in the PR description)
