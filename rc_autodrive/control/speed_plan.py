"""Throttle from the line ahead (SRS FR-17 to FR-19, plus the straight boost).

Full straight speed while the line runs straight, sliding down to the turn
speed as it bends; once slowed, the car speeds up again only after the line
has run straight for a few frames (no flicker). On a long, clear straight it
may add ``boost_pct``; a bend cutting a boost is paid back under turn speed.
"""

from __future__ import annotations

import collections

from rc_autodrive.config import PilotConfig
from rc_autodrive.control.race import RaceSnapshot


class SpeedPlan:
    def __init__(self, cfg: PilotConfig) -> None:
        self._cfg = cfg
        self.straight_frames = 0
        self._boost = 0.0                # % added on a clear straight (boost_pct)
        self._boost_t: float | None = None
        self._straight_t: float | None = None  # when the line last started running straight
        self._brake_until = 0.0          # shedding a cut boost until this time...
        self._brake_pct = 0.0            # ...this many % under turn_speed
        self._reach: collections.deque[float] = collections.deque(maxlen=6)

    def for_bend(self, bend: float, straight: float, sharp: float,
                 race: RaceSnapshot, speed: float) -> float:
        """Straight speed below ``straight``, turn speed above ``sharp``, a slide between (FR-17, FR-18).

        ``speed`` is the throttle now: after a bend it only rises again once
        the line has been straight for straight_hold_frames (FR-19).
        """
        cfg = self._cfg
        frac = (bend - straight) / max(1e-6, sharp - straight)
        frac = max(0.0, min(1.0, frac))
        target = race.straight_speed + (race.turn_speed - race.straight_speed) * frac
        self.straight_frames = self.straight_frames + 1 if bend < straight else 0
        if target > speed and self.straight_frames < cfg.straight_hold_frames and speed > 0:
            target = max(speed, float(race.turn_speed))      # FR-19: no flicker
        return target

    def boost(self, now: float, line_k: float, kappa: float, reach: float, near_left: float) -> float:
        """Extra % on a straight that is clear as far as the camera sees.

        2026-12-13: on long straights the car held straight_speed, chosen for
        the bends. When the line runs straight ``boost_reach_m`` ahead (no bend
        in view) and the car is on it, build up to ``boost_pct`` more over
        ``boost_ramp_s``; the moment a bend comes into view (the visible line
        gets shorter or bends) the boost is gone, before the bend arrives.
        """
        cfg = self._cfg
        last = self._boost_t
        self._boost_t = now
        # Dashes and gaps: the farthest seen point jumps 12 <-> 19 cm on a
        # straight (real run 2026-12-13); the best of the last few frames counts.
        self._reach.append(reach)
        straight = line_k < cfg.curv_straight and kappa < 2.0 * cfg.curv_straight
        if not straight:
            self._straight_t = None
        elif self._straight_t is None:
            self._straight_t = now
        # 2026-12-13: right after a turn the next corner may be just past what
        # the camera sees (12-19 cm), so the straight must last first; and a
        # boost that a bend cuts is paid back under turn_speed, because the car
        # only coasts down and was entering a 90-degree corner at 40.
        settled = self._straight_t is not None and now - self._straight_t >= cfg.boost_settle_s
        clear = (cfg.boost_pct > 0 and straight and settled
                 and max(self._reach) >= cfg.boost_reach_m
                 and abs(near_left) <= cfg.boost_max_offset_m
                 and self.straight_frames >= cfg.straight_hold_frames)
        if not clear:
            if self._boost > 0.0 and not straight and cfg.boost_brake_s > 0:
                self._brake_until = now + cfg.boost_brake_s
                self._brake_pct = self._boost
            self._boost = 0.0
        elif last is not None:
            dt = max(0.0, min(0.2, now - last))
            self._boost = min(cfg.boost_pct, self._boost + cfg.boost_pct * dt / max(1e-3, cfg.boost_ramp_s))
        return self._boost

    def brake(self, now: float, target: float, race: RaceSnapshot) -> float:
        """A boost was just cut by a bend: stay that much under turn speed for boost_brake_s."""
        if now < self._brake_until:
            return min(target, max(0.0, race.turn_speed - self._brake_pct))
        return target
