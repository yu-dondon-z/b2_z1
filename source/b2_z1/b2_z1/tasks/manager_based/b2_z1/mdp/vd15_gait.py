"""Measured-contact gait events. Pure torch: also used for offline log replay.

No phase clock, target contacts, or simulator state enters the actor. Contact
means measured vertical force with hysteresis and a consecutive-sample debounce.
Each accepted flight is charged once, at touchdown, for insufficient peak
clearance. Lifting higher than the target earns no additional reward.
"""
import math

import torch


class SwingTracker:
    def __init__(self, num_envs, device, dt, profile):
        self.p, self.dt = dict(profile), float(dt)
        p = self.p
        positive = ("foot_radius_m", "clearance_target_m", "contact_on_n", "contact_off_n",
                    "contact_debounce_s", "minimum_air_s", "meaningful_clearance_m",
                    "overdue_after_s", "overdue_scale_s", "minimum_linear_command_m_s",
                    "minimum_yaw_command_rad_s")
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("VD15 physics dt must be positive and finite")
        if any(not math.isfinite(p[k]) or p[k] <= 0 for k in positive):
            raise ValueError("VD15 gait scales must be positive and finite")
        if (p["contact_off_n"] >= p["contact_on_n"]
                or p["meaningful_clearance_m"] >= p["clearance_target_m"]):
            raise ValueError("VD15 contact/clearance thresholds are not ordered")
        self.debounce = max(1, math.ceil(p["contact_debounce_s"] / self.dt - 1e-9))
        self.minimum_air = max(1, math.ceil(p["minimum_air_s"] / self.dt - 1e-9))
        shape = (num_envs, 4)
        self.contact = torch.zeros(shape, dtype=torch.bool, device=device)
        self.support_seen = torch.zeros_like(self.contact)
        self.pending = torch.zeros_like(self.contact)
        self.transition_count = torch.zeros(shape, dtype=torch.long, device=device)
        self.air_samples = torch.zeros_like(self.transition_count)
        self.peak = torch.zeros(shape, device=device)
        self.age = torch.zeros_like(self.peak)
        self.peer = torch.tensor([1, 0, 3, 2], device=device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for value in (self.contact, self.support_seen, self.pending,
                      self.transition_count, self.air_samples, self.peak, self.age):
            value[ids] = 0

    def step(self, clearance, force_z, active):
        """Return per-foot nonnegative costs and factual event diagnostics.

        Only a >=40ms flight counts for clearance; rhythm exchange additionally
        needs >=5mm clearance, so mere force chatter cannot reset an overdue
        foot. A stopped command resets history rather than demanding stepping.
        """
        if clearance.shape != self.peak.shape or force_z.shape != self.peak.shape:
            raise ValueError("VD15 expects (num_envs, 4) measured foot samples")
        if active.shape != self.peak.shape[:1]:
            raise ValueError("VD15 active mask must have one value per environment")
        self.reset(~active)
        enabled = active[:, None]
        p = self.p
        desired = torch.where(force_z >= p["contact_on_n"], True,
                              torch.where(force_z <= p["contact_off_n"], False, self.contact))
        self.transition_count = torch.where(enabled & (desired != self.contact), self.transition_count + 1, 0)
        contact = torch.where(self.transition_count >= self.debounce, desired, self.contact) & enabled
        landing = (contact & ~self.contact & self.support_seen
                   & (self.air_samples >= self.minimum_air))
        landed_peak = torch.where(landing, self.peak, 0.)
        clearance_cost = torch.where(
            landing, ((p["clearance_target_m"] - self.peak).clamp(min=0.)
                      / p["clearance_target_m"]).square(), 0.)
        meaningful = landing & (self.peak >= p["meaningful_clearance_m"])
        peer_landing = meaningful[:, self.peer]
        repeated = meaningful & self.pending & ~peer_landing
        # Either side may lead. Simultaneous events must not depend on loop order.
        self.pending = ((self.pending & ~peer_landing) | meaningful) & ~(meaningful & peer_landing)
        self.age = torch.where(meaningful, 0., self.age + self.dt) * enabled
        overdue = ((self.age - p["overdue_after_s"]) / p["overdue_scale_s"]).clamp(0., 1.).square()
        airborne = ~contact & self.support_seen & enabled
        self.air_samples = torch.where(airborne, self.air_samples + 1, 0)
        self.peak = torch.where(airborne, torch.maximum(self.peak, clearance.clamp(min=0.)), 0.)
        self.support_seen |= contact
        self.contact = contact
        return {"clearance_cost": clearance_cost, "repeat_cost": repeated.to(clearance.dtype),
                "overdue_cost": overdue, "landing": landing, "meaningful": meaningful,
                "peak_at_landing_m": landed_peak}
