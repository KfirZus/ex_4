"""Run the calibration drive on the simulated car (proves the analysis gets back
the numbers the sim car was built with, before it is trusted on the real car)."""

from __future__ import annotations

from dataclasses import replace

from rc_autodrive.calib.analyze import OdoTrack, Recording
from rc_autodrive.calib.plan import CalibrationPilot, Move, plan_length_s
from rc_autodrive.calib.vo import BirdsEye, Odometer
from rc_autodrive.config import AppConfig, SimCarConfig
from rc_autodrive.control.race import RaceSnapshot
from rc_autodrive.models import Mode
from rc_autodrive.sim.render import Effects, Renderer
from rc_autodrive.sim.session import SimSession
from rc_autodrive.world.board import Board
from rc_autodrive.world.pose import Pose

import numpy as np


def simulate(cfg: AppConfig, board: Board, moves: list[Move], car: SimCarConfig | None = None,
             size: tuple[int, int] = (640, 360), start: Pose | None = None,
             effects: Effects | None = None) -> tuple[Recording, SimSession]:
    car = car or cfg.simcar
    renderer = Renderer(board, cfg.camera, size)
    session = SimSession(board, car, renderer, start or board.pose_at(0.05), cfg.camera.fps,
                         effects if effects is not None else Effects.real_like(car.seed))
    now = [0.0]
    pilot = CalibrationPilot(moves, clock=lambda: now[0])
    race = RaceSnapshot(Mode.AUTO, 0.0, 45, 45)
    odo = Odometer(BirdsEye(cfg.camera, size))
    rows, arrivals, commands = [], {}, []
    end = plan_length_s(moves) + 0.5
    while session.time_s < end:
        sf = session.next_frame()
        now[0] = sf.frame.arrived_at
        arrivals[sf.frame.index] = sf.frame.arrived_at
        m = odo.update(sf.frame.image)
        rows.append((sf.frame.index, *odo.pose, m.score))
        cmd = pilot.decide(sf.frame, race).command
        if not commands or commands[-1][1:] != (cmd.steering, cmd.speed):
            commands.append((now[0], cmd.steering, cmd.speed))
        session.send(cmd)
    a = np.array(rows, dtype=np.float64)
    track = OdoTrack(a[:, 0].astype(np.int64), a[:, 1], a[:, 2], a[:, 3], a[:, 4])
    return Recording(cfg.camera.fps, track, arrivals, commands, moves), session


def exact(car: SimCarConfig) -> SimCarConfig:
    """The same car without the random spread between moves."""
    return replace(car, speed_noise=0.0, steer_noise=0.0)


def simulate_all(cfg: AppConfig, board: Board, car: SimCarConfig | None = None,
                 parts: tuple[str, ...] | None = None, size: tuple[int, int] = (640, 360),
                 start: Pose | None = None) -> tuple[Recording, SimSession, "CalibrationRun"]:
    """The whole calibration as the operator runs it: one recording, all parts, the car
    put back at the start before each part (here: moved there by hand of the sim)."""
    from rc_autodrive.calib.plan import PARTS, CalibrationRun
    car = car or cfg.simcar
    start = start or board.pose_at(0.05)
    renderer = Renderer(board, cfg.camera, size)
    session = SimSession(board, car, renderer, start, cfg.camera.fps, Effects.real_like(car.seed))
    now = [0.0]
    run = CalibrationRun(parts or PARTS, clock=lambda: now[0])
    race = RaceSnapshot(Mode.AUTO, 0.0, 45, 45)
    odo = Odometer(BirdsEye(cfg.camera, size))
    rows, arrivals, commands = [], {}, []
    part_seen = -1
    done_at = None
    while not run.finished and session.time_s < 600:
        sf = session.next_frame()
        now[0] = sf.frame.arrived_at
        arrivals[sf.frame.index] = sf.frame.arrived_at
        m = odo.update(sf.frame.image)
        rows.append((sf.frame.index, *odo.pose, m.score))
        # the operator: once the car stands still after a part, put it back and press G
        waiting = run.current is None or run.current.done
        if waiting and session.car.state.speed_mps == 0.0 and not run.finished:
            done_at = now[0] if done_at is None else done_at
            if now[0] - done_at > 1.0 and run.index + 1 < len(run.parts):
                session.car.state.pose = start
                run.on_start()
                done_at = None
        cmd = run.decide(sf.frame, race).command
        if run.index != part_seen:
            part_seen = run.index
        if not commands or commands[-1][1:] != (cmd.steering, cmd.speed):
            commands.append((now[0], cmd.steering, cmd.speed))
        session.send(cmd)
    a = np.array(rows, dtype=np.float64)
    track = OdoTrack(a[:, 0].astype(np.int64), a[:, 1], a[:, 2], a[:, 3], a[:, 4])
    return Recording(cfg.camera.fps, track, arrivals, commands, run.driven), session, run
