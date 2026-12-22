"""A simulated drive: the sim car on a board, seen through the rendered camera.

``SimSession`` runs on its own clock, so tests and scenario runs are exact and
as fast as the PC allows. The camera takes a frame every 1/fps seconds of sim
time; each frame reaches the program ``video_delay_s`` later, like the real
stream. A frame's index is its place in the stream, so ``Frame.stream_time_s``
is when it was taken, as on the real car.

``SimBoardCamera`` / ``SimBoardDrive`` wrap a session as the HAL's camera and
drive output, paced to the wall clock, so the app runs unchanged on it.
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from dataclasses import dataclass, replace

from rc_autodrive.config import AppConfig, SimCarConfig
from rc_autodrive.hal.base import Camera, DriveOutput
from rc_autodrive.models import DriveCommand, Frame
from rc_autodrive.sim.car import SimCar
from rc_autodrive.sim.render import Effects, Rendered, Renderer
from rc_autodrive.world.board import Board
from rc_autodrive.world.pose import Pose

log = logging.getLogger(__name__)

PHYSICS_HZ = 200.0
EXPOSURE_S = 0.03       # smear time of one frame while moving (motion blur)


@dataclass
class Truth:
    """What really happened when a frame was taken (tests and scoring only)."""

    pose: Pose
    speed_mps: float
    yaw_rate: float
    on_board: bool
    s_m: float          # distance along the middle line
    offset_m: float     # from the middle line, + = left
    taken_s: float      # sim time the camera took the frame


@dataclass
class SimFrame:
    frame: Frame
    rendered: Rendered | None
    truth: Truth


class SimSession:
    def __init__(self, board: Board, car_cfg: SimCarConfig, renderer: Renderer | None,
                 start: Pose, fps: float = 25.0, effects: Effects = Effects()) -> None:
        self.board = board
        self.car = SimCar(car_cfg, start, board)
        self.renderer = renderer
        self.fps = fps
        self.effects = effects
        self._dt = 1.0 / PHYSICS_HZ
        self._next_capture = 0
        self._pending: collections.deque[tuple[float, int, Truth]] = collections.deque()
        self.off_board_at: float | None = None

    @classmethod
    def from_config(cls, cfg: AppConfig, board: Board, size: tuple[int, int] | None = (640, 360),
                    start: Pose | None = None, effects: Effects | None = None,
                    render: bool = True, seed: int | None = None) -> "SimSession":
        car_cfg = cfg.simcar if seed is None else replace(cfg.simcar, seed=seed)
        renderer = Renderer(board, cfg.camera, size) if render else None
        return cls(board, car_cfg, renderer, start or board.pose_at(0.0), cfg.camera.fps,
                   effects if effects is not None else Effects.real_like(car_cfg.seed))

    @property
    def time_s(self) -> float:
        return self.car.time_s

    def send(self, command: DriveCommand) -> None:
        self.car.send(command)

    def _capture(self) -> None:
        car = self.car
        s_m, off = car.lane_offset()
        st = car.state
        truth = Truth(st.pose, st.speed_mps, st.yaw_rate, car.on_board, s_m, off, car.time_s)
        if not truth.on_board and self.off_board_at is None:
            self.off_board_at = car.time_s
        deliver = car.time_s + car.cfg.video_delay_s
        self._pending.append((deliver, self._next_capture, truth))
        self._next_capture += 1

    def advance(self, until_s: float) -> None:
        """Run the car (and the camera's shutter) up to ``until_s`` of sim time."""
        while self.car.time_s < until_s - 1e-9:
            if self._next_capture / self.fps <= self.car.time_s + 1e-9:
                self._capture()
            self.car.step(min(self._dt, until_s - self.car.time_s))
        if self._next_capture / self.fps <= self.car.time_s + 1e-9:
            self._capture()

    def next_frame(self) -> SimFrame:
        """Run until the next frame reaches the program, and return it."""
        while not self._pending:
            self.advance(self.car.time_s + self._dt)
        deliver, index, truth = self._pending[0]
        if deliver > self.car.time_s:
            self.advance(deliver)
        self._pending.popleft()
        rendered = None
        if self.renderer is not None:
            fx = self.effects
            w = self.renderer.size[0]
            smear = truth.speed_mps * EXPOSURE_S * 60.0 * w / 640.0   # ~60 px per m near the bottom
            fx = replace(fx, motion_px=max(fx.motion_px, smear), seed=fx.seed + index)
            rendered = self.renderer.render(truth.pose, fx)
            image = rendered.image
        else:
            import numpy as np
            image = np.zeros((2, 2, 3), np.uint8)
        frame = Frame(image=image, index=index, arrived_at=deliver, full=None, fps=self.fps)
        return SimFrame(frame, rendered, truth)

    def run(self, command: DriveCommand, seconds: float) -> None:
        """Send one command and let ``seconds`` of sim time pass (no frames rendered)."""
        self.send(command)
        self.advance(self.car.time_s + seconds)


class SimBoardDrive(DriveOutput):
    def __init__(self, session: SimSession, lock: threading.Lock) -> None:
        self._session = session
        self._lock = lock

    def send(self, command: DriveCommand) -> None:
        with self._lock:
            self._session.send(command)


class SimBoardCamera(Camera):
    """Feeds the session's frames to the app in real time."""

    def __init__(self, session: SimSession, processing_size: tuple[int, int]) -> None:
        super().__init__()
        self.session = session
        self.lock = threading.Lock()
        self.buffer.fps = session.fps
        self._size = processing_size
        self._running = threading.Event()
        self._thread: threading.Thread | None = None
        self._video_path = None
        self._video = None

    def set_recording(self, path) -> None:
        """Save every frame to an mp4, like the real car's camera (frame n = index n)."""
        self._video_path = path

    def start(self) -> None:
        self._running.set()
        self._thread = threading.Thread(target=self._run, name="sim-board", daemon=True)
        self._thread.start()
        log.info("board simulator started", extra={"board": self.session.board.name,
                                                    "lap_m": round(self.session.board.length_m, 2)})

    def status_lines(self) -> list[str]:
        with self.lock:
            t = self.session.car.state
            off = self.session.off_board_at
        return [f"sim {t.speed_mps * 100:.0f} cm/s  odo {t.odometer_m:.2f} m"
                + ("  OFF BOARD" if off is not None else "")]

    def _run(self) -> None:
        import cv2
        t0 = time.monotonic()
        while self._running.is_set():
            with self.lock:
                sf = self.session.next_frame()
            wait = t0 + sf.frame.arrived_at - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            full = sf.frame.image
            if self._video_path is not None and self._video is None:
                self._video = cv2.VideoWriter(str(self._video_path), cv2.VideoWriter.fourcc(*"mp4v"),
                                              self.session.fps, full.shape[1::-1])
            if self._video is not None:
                self._video.write(full)
            small = cv2.resize(full, self._size, interpolation=cv2.INTER_AREA)
            self.buffer.put(small, full)

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._video is not None:
            self._video.release()


def create_board_sim(cfg: AppConfig) -> tuple[Camera, DriveOutput]:
    board = Board.load(cfg.sim.board, cfg.lane)
    session = SimSession.from_config(cfg, board, size=(cfg.camera.width_px // 2,
                                                       cfg.camera.height_px // 2))
    camera = SimBoardCamera(session, cfg.timing.processing_size)
    return camera, SimBoardDrive(session, camera.lock)
