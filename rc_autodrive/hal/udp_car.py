"""Real-car backend: RTSP camera in, 16-byte UDP drive packets out.

Hardware-specific libraries (socket, OpenCV video capture) stay in this file
and are not imported anywhere else in the program.
"""

from __future__ import annotations

import logging
import socket
import threading
import time

import cv2
import numpy as np

from rc_autodrive.config import NetworkConfig, ProtocolConfig, TimingConfig
from rc_autodrive.hal.base import Camera, DriveOutput
from rc_autodrive.hal.protocol import PacketBuilder
from rc_autodrive.models import DriveCommand

log = logging.getLogger(__name__)


class UdpDriveOutput(DriveOutput):
    """Sends drive packets to the car. UDP is fire-and-forget, hence the heartbeat."""

    def __init__(self, net: NetworkConfig, proto: ProtocolConfig) -> None:
        self._addr = (net.car_ip, net.control_port)
        self._builder = PacketBuilder(proto)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._lock = threading.Lock()

    def send(self, command: DriveCommand) -> None:
        packet = self._builder.build(command)
        with self._lock:
            try:
                self._sock.sendto(packet, self._addr)
            except OSError as exc:  # WiFi dropped: log, keep trying on next beat
                log.warning("udp send failed", extra={"error": str(exc)})

    def close(self) -> None:
        with self._lock:
            self._sock.close()


class RtspCamera(Camera):
    """Reads the car's RTSP stream in its own thread and keeps only the newest frame."""

    def __init__(self, net: NetworkConfig, timing: TimingConfig) -> None:
        super().__init__()
        self._net = net
        self._size = timing.processing_size
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._running = threading.Event()

    def start(self) -> None:
        cap = cv2.VideoCapture(self._net.rtsp_url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # FR-1: no backlog of old frames
        if not cap.isOpened():
            cap.release()
            raise ConnectionError(
                f"Could not open video stream {self._net.rtsp_url}.\n"
                "  1. Is the laptop joined to the car's WiFi network?\n"
                f"  2. Is car_ip ({self._net.car_ip}) correct in config.yaml?\n"
                "  3. Is the car switched on and the camera light on?\n"
                "  4. Try the URL in VLC (Media > Open Network Stream)."
            )
        self._cap = cap
        self._running.set()
        self._thread = threading.Thread(target=self._reader, name="rtsp-reader", daemon=True)
        self._thread.start()
        deadline = time.monotonic() + self._net.connect_timeout_s
        while self.buffer.latest() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        if self.buffer.latest() is None:
            self.stop()
            raise ConnectionError(f"Stream opened but no frame within {self._net.connect_timeout_s} s")
        log.info("rtsp connected", extra={"url": self._net.rtsp_url})

    def _reader(self) -> None:
        assert self._cap is not None
        while self._running.is_set():
            ok, image = self._cap.read()
            if not ok:
                time.sleep(0.01)  # the watchdog notices if this goes on (FR-4)
                continue
            if (image.shape[1], image.shape[0]) != self._size:
                image = cv2.resize(image, self._size, interpolation=cv2.INTER_AREA)  # FR-2
            self.buffer.put(np.asarray(image, dtype=np.uint8))

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
