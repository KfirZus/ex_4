"""The camera recording runs in its own thread and keeps every frame (2026-12-16)."""

import cv2
import numpy as np

from rc_autodrive.hal.udp_car import _VideoRecorder


def test_every_frame_is_written_in_order(tmp_path):
    path = tmp_path / "camera.mp4"
    rec = _VideoRecorder(path, 25.0, (64, 48))
    assert rec.ok
    for i in range(40):
        rec.put(np.full((48, 64, 3), i * 6, np.uint8))
    rec.close()
    cap = cv2.VideoCapture(str(path))
    means = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        means.append(float(im.mean()))
    assert len(means) == 40 and rec.dropped == 0
    assert means[-1] > means[0]
