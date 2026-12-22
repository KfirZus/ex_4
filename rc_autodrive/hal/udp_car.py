"""Real-car backend: RTSP camera in, 16-byte UDP drive packets out.

Hardware-specific libraries (socket, OpenCV video capture) stay in this file
and are not imported anywhere else in the program.
"""

from __future__ import annotations

import logging
import os
import queue
import socket
import threading
import time
from pathlib import Path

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
        self._sock.settimeout(0.5)
        self._lock = threading.Lock()
        self._sent_once = threading.Event()
        self._closed = False
        # Whatever the car sends back (if anything) on the control socket. Toy
        # WiFi cars of this kind often report status, battery included; nothing
        # is known about this one yet, so record it to find out (2026-12-13).
        self.replies = 0
        self.last_reply = b""
        threading.Thread(target=self._listen, name="car-replies", daemon=True).start()

    def send(self, command: DriveCommand) -> None:
        packet = self._builder.build(command)
        with self._lock:
            try:
                self._sock.sendto(packet, self._addr)
                self._sent_once.set()
            except OSError as exc:  # WiFi dropped: log, keep trying on next beat
                log.warning("udp send failed", extra={"error": str(exc)})

    def _listen(self) -> None:
        self._sent_once.wait()            # an unbound socket cannot receive
        while not self._closed:
            try:
                data, addr = self._sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:               # closed, or Windows' "port unreachable" echo
                if self._closed:
                    return
                time.sleep(0.2)
                continue
            self.replies += 1
            self.last_reply = data
            if self.replies <= 5 or self.replies % 500 == 0:
                log.info("car replied", extra={"from": f"{addr[0]}:{addr[1]}", "bytes": len(data),
                                               "hex": data[:64].hex(" "), "count": self.replies})

    def status_lines(self) -> list[str]:
        if not self.replies:
            return []
        return [f"car sends {self.replies} pkts: {self.last_reply[:12].hex(' ')}"]

    def close(self) -> None:
        self._closed = True
        with self._lock:
            self._sock.close()


# FFmpeg's RTSP input buffers and reorders frames by default; with these flags it hands
# each frame on as soon as it is decoded. Set before the capture opens; an
# OPENCV_FFMPEG_CAPTURE_OPTIONS already in the environment wins.
LOW_DELAY_OPTIONS = "fflags;nobuffer|flags;low_delay|reorder_queue_size;0"


class _VideoRecorder:
    """Writes the camera's frames to an .mp4 in its own thread.

    Encoding a 1280x720 frame takes ~30 ms on the laptop (2026-12-16). Done in
    the RTSP reader, it made the reader slower than the car's 25 fps stream:
    with recording on, the runs read 20.6-23.6 fps (25.0 without), so frames
    waited in the stream's buffers before the pilot saw them, and packets were
    lost (smeared frames). Frames are never dropped here unless the queue holds
    ``max_queue`` (10 s): frame k of the file stays frame k of the run log.
    """

    max_queue = 250

    def __init__(self, path: Path, fps: float, size: tuple[int, int]) -> None:
        self._writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, size)
        self.ok = self._writer.isOpened()
        self.dropped = 0
        self._q: queue.Queue[np.ndarray | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="camera-recorder", daemon=True)
        if self.ok:
            self._thread.start()

    def put(self, image: np.ndarray) -> None:
        if self._q.qsize() >= self.max_queue:
            self.dropped += 1
            if self.dropped == 1 or self.dropped % 100 == 0:
                log.warning("camera recording falls behind, frames dropped", extra={"dropped": self.dropped})
            return
        self._q.put(image)

    def _run(self) -> None:
        while True:
            image = self._q.get()
            if image is None:
                break
            self._writer.write(image)
        self._writer.release()

    def close(self) -> None:
        if self.ok:
            self._q.put(None)
            self._thread.join(timeout=15.0)
        else:
            self._writer.release()


class RtspCamera(Camera):
    """Reads the car's RTSP stream in its own thread and keeps only the newest frame.

    If the stream stops delivering frames (WiFi hiccup, the car's encoder
    stalls), the reader reopens it after ``reconnect_after_s``. Meanwhile the
    watchdog has already stopped the car (no frames for ``frame_timeout_s``),
    and the operator re-arms with G once video is back.

    ``set_recording(path)`` saves every raw frame, at the stream's own size,
    to an .mp4: input for ``python -m rc_autodrive.replay``.
    """

    reconnect_after_s = 1.0

    def __init__(self, net: NetworkConfig, timing: TimingConfig) -> None:
        super().__init__()
        self._net = net
        self._size = timing.processing_size
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._running = threading.Event()
        self._record_path: Path | None = None
        self._writer: _VideoRecorder | None = None
        self._fps = 25.0
        self._reads = 0                    # frames read since the last rate log
        self._reads_t = 0.0

    def set_recording(self, path: Path) -> None:
        self._record_path = path

    def _open(self) -> cv2.VideoCapture | None:
        # Without timeouts a stalled WiFi stream blocks read() for up to ~30 s,
        # which delays the reconnect (seen on the real car: 13 s frozen).
        if self._net.rtsp_low_delay:
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", LOW_DELAY_OPTIONS)
        params = []
        for name, ms in (("CAP_PROP_OPEN_TIMEOUT_MSEC", 3000), ("CAP_PROP_READ_TIMEOUT_MSEC", 1500)):
            if hasattr(cv2, name):
                params += [getattr(cv2, name), ms]
        try:
            cap = cv2.VideoCapture(self._net.rtsp_url, cv2.CAP_FFMPEG, params)
        except (TypeError, cv2.error):       # older OpenCV: no open parameters
            cap = cv2.VideoCapture(self._net.rtsp_url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # FR-1: no backlog of old frames
        if not cap.isOpened():
            cap.release()
            return None
        return cap

    def start(self) -> None:
        cap = self._open()
        if cap is None:
            raise ConnectionError(
                f"Could not open video stream {self._net.rtsp_url}.\n"
                "  1. Is the laptop joined to the car's WiFi network?\n"
                f"  2. Is car_ip ({self._net.car_ip}) correct in config.yaml?\n"
                "  3. Is the car switched on and the camera light on?\n"
                "  4. Try the URL in VLC (Media > Open Network Stream)."
            )
        self._cap = cap
        fps = cap.get(cv2.CAP_PROP_FPS)
        if 1.0 <= fps <= 120.0:
            self._fps = fps
        self.buffer.fps = self._fps          # the frame clock (Frame.stream_time_s) uses it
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

    def _first_frame(self, image: np.ndarray) -> None:
        """Log the stream size once; warn if resizing would distort it."""
        h, w = image.shape[:2]
        pw, ph = self._size
        log.info("rtsp stream", extra={"width": w, "height": h, "fps": round(self._fps, 1),
                                       "processing": f"{pw}x{ph}"})
        if abs((w / h) / (pw / ph) - 1.0) > 0.05:
            log.warning("stream shape differs from timing.processing_size: the image is "
                        "stretched and the floor geometry is wrong. Set processing_size to "
                        f"the stream's shape, e.g. [320, {round(320 * h / w)}]")
        if self._record_path is not None:
            self._writer = _VideoRecorder(self._record_path, self._fps, (w, h))
            if self._writer.ok:
                log.info("recording camera", extra={"path": str(self._record_path)})
            else:
                log.warning("could not record the camera", extra={"path": str(self._record_path)})
                self._writer.close()
                self._writer = None

    def _reader(self) -> None:
        last_ok = time.monotonic()
        first = True
        while self._running.is_set():
            cap = self._cap
            try:
                ok, image = cap.read() if cap is not None else (False, None)
            except cv2.error as exc:          # a corrupt packet must not kill the reader for good
                log.warning("rtsp read failed", extra={"error": str(exc)})
                ok, image = False, None
            if ok and (image is None or image.size == 0):
                ok = False
            if not ok:
                # The watchdog stops the car after frame_timeout_s (FR-4); here we
                # try to get the video back instead of staying frozen.
                if time.monotonic() - last_ok > self.reconnect_after_s:
                    log.warning("rtsp stream lost, reconnecting")
                    if cap is not None:
                        cap.release()
                    self._cap = self._open()
                    last_ok = time.monotonic()        # give the new stream time
                    if self._cap is not None:
                        log.info("rtsp reopened")
                else:
                    time.sleep(0.01)
                continue
            last_ok = time.monotonic()
            self._count_read(last_ok)
            if first:
                self._first_frame(image)
                first = False
            if self._writer is not None:
                self._writer.put(image)                 # raw, full size, for replay (own thread)
            raw = image
            if (image.shape[1], image.shape[0]) != self._size:
                image = cv2.resize(image, self._size, interpolation=cv2.INTER_AREA)  # FR-2
            # the whole frame stays along at full size: perception works on it
            full = np.asarray(raw, dtype=np.uint8) if raw is not image else None
            self.buffer.put(np.asarray(image, dtype=np.uint8), full)

    def _count_read(self, now: float) -> None:
        """Log the rate frames are read at every 10 s: below the stream's fps = the reader lags."""
        if self._reads_t == 0.0:
            self._reads_t = now
        self._reads += 1
        if now - self._reads_t >= 10.0:
            log.info("rtsp read rate", extra={"fps": round(self._reads / (now - self._reads_t), 1),
                                              "stream_fps": round(self._fps, 1)})
            self._reads, self._reads_t = 0, now

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._writer is not None:
            self._writer.close()
            self._writer = None
