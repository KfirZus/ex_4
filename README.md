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

# Real course (paper track):
python -m rc_autodrive --config config.paper.yaml                  # simulator, paper track
python -m rc_autodrive --config config.paper.yaml --track paper_s  # pick the track: paper_loop | paper_s | paper_hairpin
python -m rc_autodrive --config config.paper.yaml --backend udp    # real car
python -m rc_autodrive.sim.benchmark --config config.paper.yaml --track paper_hairpin --duration 300

# Replay a recorded FPV video through the detector and pilot:
python -m rc_autodrive.replay my_video.mp4 --config config.paper.yaml
```

The replay shows, frame by frame, the line the detector found and the
steering and speed the pilot would send, and saves an overlay video and a CSV
to `runs/replay_<name>_<time>/`. It is open loop: the recorded video does not
react to the commands, so it checks detection, not lane keeping (that is
what the simulator is for). Keys: **SPACE** pause, **.** next frame while
paused, **Q** quit.

Keys (click the video window first): **G** start race, **X** emergency stop,
**M** auto / manual, **1/2** straight speed -/+, **3/4** turn speed -/+,
**W A S D C SPACE** manual driving, **P** screenshot, **Q / ESC** quit.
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
