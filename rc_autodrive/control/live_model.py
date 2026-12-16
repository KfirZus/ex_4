"""How the car really turns right now, learned from the camera while driving.

Real runs 2026-12-15 21:02-21:05 (white board), the camera's turn rate against
the commands sent 0.75 s earlier:

- with the wheel near straight (45-49) the car turned RIGHT at 8-14 deg/s (a
  trim / pull to the right),
- a gentle left command (30-35) then turned it left at 20-90 deg/s, about 2.5x
  what the car model expects, and the turn went on for 0.75 s after the
  command had changed.

The car model (speed curve x wheel angle) was off by a factor that changes
with the battery, and differently per side. So the pilot does not trust it
alone: ``TurnGain`` already measures the real turn rate from the room sliding
sideways in the image; here it is fitted, separately for left and right
commands, as measured = gain x model (least squares with forgetting), and on
near-straight commands the average rate is the pull (bias). The latency
prediction and the steering then use the measured turn response instead of
the model's.
"""

from __future__ import annotations

FORGET = 0.98            # per sample of that side: about the last 2 s of turning count
MIN_RATE = 0.15          # rad/s (~9 deg/s): slower expected turns count as "straight" (for the bias)
MIN_INFO = 0.4           # (rad/s)^2 summed, about 10 frames of a 0.2 rad/s turn, before a side counts
GAIN_RANGE = (0.3, 4.0)
BIAS_FORGET = 0.98
BIAS_MIN_N = 10.0        # straight samples (weighted) before the bias counts
BIAS_MAX = 0.4           # rad/s (23 deg/s): more is not a pull but a bump or a hand


class LiveModel:
    def __init__(self) -> None:
        self._num = [0.0, 0.0]          # [left, right]
        self._den = [0.0, 0.0]
        self._bias_sum = 0.0
        self._bias_n = 0.0

    def update(self, expected_rate: float, measured_rate: float) -> None:
        """One frame: the model's turn rate and the camera's (rad/s, left +)."""
        if abs(expected_rate) < MIN_RATE:
            if abs(measured_rate) < BIAS_MAX:
                self._bias_sum = BIAS_FORGET * self._bias_sum + measured_rate
                self._bias_n = BIAS_FORGET * self._bias_n + 1.0
            return
        side = 0 if expected_rate > 0 else 1
        measured = measured_rate - self.bias
        self._num[side] = FORGET * self._num[side] + measured * expected_rate
        self._den[side] = FORGET * self._den[side] + expected_rate * expected_rate

    def state(self) -> dict[str, list[float] | float]:
        """What it has learned, to save between runs."""
        return {"num": list(self._num), "den": list(self._den), "bias_sum": self._bias_sum, "bias_n": self._bias_n}

    def load(self, d: dict) -> None:  # type: ignore[type-arg]
        """Start from what an earlier run learned (``state()``)."""
        self._num = [float(x) for x in d["num"]][:2]
        self._den = [float(x) for x in d["den"]][:2]
        self._bias_sum, self._bias_n = float(d["bias_sum"]), float(d["bias_n"])

    def gain(self, left: bool) -> float:
        """Real turn rate / the model's for left (True) or right commands; 1 until seen enough."""
        side = 0 if left else 1
        if self._den[side] < MIN_INFO:
            return 1.0
        return max(GAIN_RANGE[0], min(GAIN_RANGE[1], self._num[side] / self._den[side]))

    @property
    def bias(self) -> float:
        """Turn rate (rad/s, left +) with the wheel straight: the car's pull; 0 until measured."""
        if self._bias_n < BIAS_MIN_N:
            return 0.0
        return self._bias_sum / self._bias_n
