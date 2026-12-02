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

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Documents

- [3D simulator](docs/simulator.md): how it works, how to match it to the real car, results
- [Architecture and gap analysis](docs/architecture.md): hardware, assumed defaults, structure, threads
- SRS and SOW: kept as project docs (links in the PR description)
