"""RtspCamera: reconnects after the stream drops, records raw frames, logs the shape."""

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from rc_autodrive.config import NetworkConfig, TimingConfig
from rc_autodrive.hal import udp_car

REAL_CAPTURE = cv2.VideoCapture   # kept before the tests swap in the fake stream


class FakeCapture:
    """A stream that delivers ``good`` frames, then fails until it is reopened."""

    opened = 0

    def __init__(self, url: str, *_: object) -> None:
        FakeCapture.opened += 1
        self.left = 5 if FakeCapture.opened == 1 else 10_000   # the first stream dies early

    def set(self, *_: object) -> None:
        pass

    def isOpened(self) -> bool:  # noqa: N802 - OpenCV's name
        return True

    def get(self, prop: int) -> float:
        return 25.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        time.sleep(0.005)
        if self.left <= 0:
            return False, None
        self.left -= 1
        return True, np.full((360, 640, 3), 128, np.uint8)       # 16:9 like the car

    def release(self) -> None:
        pass


@pytest.fixture
def camera(monkeypatch: pytest.MonkeyPatch) -> udp_car.RtspCamera:
    FakeCapture.opened = 0
    monkeypatch.setattr(udp_car.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(udp_car.RtspCamera, "reconnect_after_s", 0.1)
    return udp_car.RtspCamera(NetworkConfig(), TimingConfig(processing_size=(320, 180)))


def test_reconnects_after_the_stream_drops(camera: udp_car.RtspCamera) -> None:
    camera.start()
    try:
        deadline = time.monotonic() + 3.0
        while FakeCapture.opened < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert FakeCapture.opened >= 2                       # it reopened the stream
        before = camera.buffer.latest()
        time.sleep(0.2)
        after = camera.buffer.latest()
        assert before is not None and after is not None and after.index > before.index  # frames flow again
        assert after.image.shape == (180, 320, 3)
    finally:
        camera.stop()


def test_records_raw_frames(camera: udp_car.RtspCamera, tmp_path: Path) -> None:
    path = tmp_path / "camera.mp4"
    camera.set_recording(path)
    camera.start()
    time.sleep(0.5)
    camera.stop()
    cap = REAL_CAPTURE(str(path))
    assert cap.get(cv2.CAP_PROP_FRAME_WIDTH) == 640         # full size, not the 320 processing copy
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) >= 5


def test_warns_when_the_stream_shape_would_be_stretched(monkeypatch: pytest.MonkeyPatch,
                                                         caplog: pytest.LogCaptureFixture) -> None:
    FakeCapture.opened = 0
    monkeypatch.setattr(udp_car.cv2, "VideoCapture", FakeCapture)
    cam = udp_car.RtspCamera(NetworkConfig(), TimingConfig(processing_size=(320, 240)))  # 4:3 vs 16:9
    with caplog.at_level("WARNING"):
        cam.start()
        cam.stop()
    assert any("stretched" in r.getMessage() for r in caplog.records)
