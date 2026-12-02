# Ex4: RC Auto-Driver

Autonomous lane following for the "Tech FPV Car" WiFi toy car: a laptop reads
the car's camera over WiFi, finds the dashed center line and sends steering
and speed back, to drive as many laps as possible in 60 seconds without
leaving the lane.

**Status: Milestone 1 (scaffolding).** Hardware layer, safety watchdog, race
flow and main loop are in place and tested on the mock backend. The car does
not drive itself yet: line detection and steering are the next milestone,
and until then the pilot holds the car still.

## Quick start

```bash
pip install -r requirements.txt
python -m rc_autodrive                 # mock backend (no car needed), opens a window
python -m rc_autodrive --headless      # no window, 5 s test run
python -m rc_autodrive --backend udp   # real car: join the car's WiFi first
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

- [Architecture and gap analysis](docs/architecture.md): hardware, assumed defaults, structure, threads
- SRS and SOW: kept as project docs (links in the PR description)
