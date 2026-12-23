"""Simulation-only timing, leg reference envelope and latched stop logic.

Leg vectors follow the R5j order of four hips, four thighs, four calves.
No device access, privileged simulator state or policy-specific torch code.
"""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Settings:
    leg_step: float = 0.23
    brake_step: float = 0.19
    alpha: float = 0.85
    feedback: float = 1.0
    hard_innovation: float = 0.83
    hard_speed: float = 11.0
    burst_jump: float = 0.45
    burst_speed: float = 6.5
    min_reversals: int = 2
    recovery_step: float = 0.15
    support_delay: float = 0.26
    support_duration: float = 0.44
    support_fraction: float = 1.0
    support_on_stop: bool = False
    max_gap: float = 0.05
    max_state_age: float = 0.028
    yaw_continuity: bool = True
    paired_braking: bool = True

    def __post_init__(self):
        for name in (
            "leg_step",
            "brake_step",
            "alpha",
            "hard_innovation",
            "hard_speed",
            "burst_jump",
            "burst_speed",
            "recovery_step",
            "support_duration",
            "max_gap",
            "max_state_age",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(name)
        if self.alpha > 1 or not 0 <= self.feedback <= 1 or self.min_reversals < 1:
            raise ValueError("invalid reference history or trigger")
        if not 0 <= self.support_fraction <= 1 or not 0 <= self.support_delay <= 2:
            raise ValueError("invalid support transition")


class Cadence:
    """Absolute deadlines. Skip missed slots, never issue back-to-back catch-up steps."""

    def __init__(self, start=0.0, period=0.020, minimum=0.016):
        if not 0 < minimum <= period or not math.isfinite(period):
            raise ValueError("invalid control cadence")
        self.deadline = start
        self.period = period
        self.minimum = minimum
        self.skipped = 0

    def finish(self, began, finished):
        if not (
            math.isfinite(began)
            and math.isfinite(finished)
            and began >= self.deadline - 1.0e-8
            and finished >= began
        ):
            raise ValueError("invalid control timing")
        due = self.deadline + self.period
        if finished > due:
            self.skipped += int((finished - due) / self.period) + 1
            due = finished
        self.deadline = max(due, began + self.minimum)
        return self.deadline


class Supervisor:
    period = 0.020

    def __init__(self, settings):
        self.cfg = settings
        self.reset()

    def reset(self):
        self.reason = None
        self.tripped = None
        self.innovation = 0.0
        self.capped = False
        self.last = None
        self.receipt = None
        self.last_change = np.zeros(12)
        self.events = deque()
        self.time_step = self.period
        self.elapsed = self.period
        self.late = 0
        self.speed = 0.0

    def trip(self, now, reason):
        if self.reason is None:
            self.reason = reason
            self.tripped = now

    def sense(self, now, receipt, qd):
        if np.shape(qd) != (12,) or not np.isfinite([now, receipt]).all() or not np.isfinite(qd).all():
            raise ValueError("invalid gait feedback")
        if self.last is not None and now <= self.last:
            raise ValueError("non-advancing control time")
        if receipt > now + 1.0e-8:
            raise ValueError("future feedback")
        self.elapsed = self.period if self.last is None else now - self.last
        self.time_step = min(self.period, self.elapsed)
        if self.elapsed >= self.cfg.max_gap - 1.0e-9:
            self.trip(now, "control_gap")
        if self.receipt is not None and receipt <= self.receipt:
            self.trip(now, "repeated_feedback")
        elif now - receipt >= self.cfg.max_state_age:
            self.trip(now, "stale_feedback")
        self.late = self.late + 1 if self.elapsed > 0.032 else 0
        if self.late >= 4:
            self.trip(now, "sustained_overrun")
        self.last = now
        self.receipt = receipt
        self.speed = float(np.max(np.abs(qd)))
        if self.speed >= self.cfg.hard_speed:
            self.trip(now, "leg_speed")

    def apply(self, now, prior, requested, braking):
        if self.last != now:
            raise RuntimeError("missing current sensor tick")
        prior = np.asarray(prior, dtype=float)
        requested = np.asarray(requested, dtype=float)
        if any(item.shape != (12,) or not np.all(np.isfinite(item)) for item in (prior, requested)):
            raise ValueError("invalid leg reference")
        delta = requested - prior
        self.innovation = float(np.max(np.abs(delta)))
        if self.innovation >= self.cfg.hard_innovation:
            self.trip(now, "target_jump")
        opposing = (delta * self.last_change < 0.0) & (abs(self.last_change) >= 0.09)
        reversal = np.any(opposing & (abs(delta) >= self.cfg.burst_jump))
        if reversal or (self.innovation >= self.cfg.burst_jump and self.speed >= self.cfg.burst_speed):
            self.events.append(now)
        while self.events and now - self.events[0] > 0.18:
            self.events.popleft()
        if len(self.events) >= self.cfg.min_reversals:
            self.trip(now, "oscillation")
        bound = self.cfg.brake_step if braking else self.cfg.leg_step
        scale = self.time_step / self.period
        if self.reason is not None:
            bound = min(bound, self.cfg.recovery_step)
        delta *= 1.0 - (1.0 - self.cfg.alpha) ** scale
        self.last_change = np.clip(delta, -bound * scale, bound * scale)
        self.capped = bool(np.any(np.abs(self.last_change - (requested - prior)) > 1.0e-8))
        return prior + self.last_change


R5K = Settings(support_on_stop=True, support_delay=0.28, support_duration=0.86, support_fraction=0.60)
