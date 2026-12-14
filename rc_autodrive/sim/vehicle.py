"""The real car's spec file (vehicle/real_car.yaml) for the simulator.

The spec is the source of truth for what it gives; what it leaves out (null)
stays as in the profile's ``car`` section, and nothing is invented for it.
Only the sim car uses this: the pilot keeps its own model of the car, the
values measured on it (config.paper.yaml), so a gap between the two shows in
the simulator the way it would on the real car.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from rc_autodrive.config import CarConfig


@dataclass(frozen=True)
class VehicleSpec:
    path: Path
    data: dict[str, Any]

    def _get(self, *keys: str) -> Any:
        node: Any = self.data
        for k in keys:
            if not isinstance(node, dict) or node.get(k) is None:
                return None
            node = node[k]
        return node

    @property
    def max_speed_mps(self) -> float | None:
        kmh = self._get("speed", "max_kmh")
        return None if kmh is None else float(kmh) / 3.6

    @property
    def length_m(self) -> float | None:
        v = self._get("body", "length_cm")
        return None if v is None else float(v) / 100.0

    @property
    def width_m(self) -> float | None:
        v = self._get("body", "width_cm")
        return None if v is None else float(v) / 100.0

    def sim_car(self, base: CarConfig) -> CarConfig:
        """The sim car: the spec where it gives a value, ``base`` where it is null."""
        car = base
        if self.max_speed_mps is not None:
            car = replace(car, max_speed_mps=self.max_speed_mps)
        wb = self._get("wheelbase_cm")
        if wb is not None:
            car = replace(car, wheelbase_m=float(wb) / 100.0)
        steer = self._get("steering", "max_angle_deg")
        if steer is not None:
            car = replace(car, max_steer_deg=float(steer))
        return car


def load_vehicle(path: str | Path) -> VehicleSpec:
    p = Path(path)
    return VehicleSpec(p, yaml.safe_load(p.read_text(encoding="utf-8")) or {})
