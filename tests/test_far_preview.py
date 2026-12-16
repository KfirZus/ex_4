"""pilot.far_preview: the dashes followed on into the far floor at full size (2026-12-16)."""

from dataclasses import replace

from rc_autodrive.config import load_config
from rc_autodrive.perception.far_line import extend_far
from rc_autodrive.models import DriveCommand
from rc_autodrive.perception.lane import CenterLineDetector, to_ground
from rc_autodrive.sim.world import SimWorld


def test_far_preview_sees_the_line_farther_than_the_small_frame():
    cfg = load_config("config.paper.yaml")
    cfg = replace(cfg, sim=replace(cfg.sim, track="white_1"))
    world = SimWorld(cfg)
    det = CenterLineDetector(cfg.pilot, cfg.camera)
    gained = 0
    for _ in range(12):
        for _ in range(20):                       # 0.1 s at 200 Hz, wheel straight
            world.send(DriveCommand(50.0, 45.0))
            world.step(1.0 / cfg.sim.physics_hz)
        image, strip = world.render(), world.render_far()
        assert strip is not None and strip.image.shape[1] == cfg.sim.far_size[0]
        geo = det.detect(image, 0.15)
        if not geo.found:
            continue
        near = to_ground(geo.points, cfg.camera, geo.width, geo.height)
        far = extend_far(near, strip, cfg.pilot, cfg.camera)
        if len(far) and far[:, 0].max() > near[:, 0].max() + 0.02:
            gained += 1
            # the far dashes continue the line, not a side line 6 cm off
            assert abs(far[0, 1] - near[near[:, 0].argmax(), 1]) < 0.03
    assert gained >= 1
