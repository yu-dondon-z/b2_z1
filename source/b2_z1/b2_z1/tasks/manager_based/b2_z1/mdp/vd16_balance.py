"""Pure-torch measured gait balance; no desired contacts or actor features."""
import math

import torch

from .tcp_frame import quat_apply
from .vd15_gait import SwingTracker


def deadzone_cost(error, deadzone, scale):
    return ((error.abs() - deadzone).clamp_min(0.) / scale).square()


def gun_load_lateral_state(position_b, quaternion_b, command_b, profile):
    """Uniform physical tube midpoint, not TCP/link06/whole-robot COM.

    The target midpoint follows the existing commanded tip and gun axis. A
    curved seam may legitimately move the load sideways; zero body-y is NOT
    imposed. Rotating a circular tube about its own axis remains free.
    """
    axis = torch.zeros_like(position_b)
    axis[:, 0] = 1.
    actual_axis = quat_apply(torch.nn.functional.normalize(quaternion_b, dim=-1), axis)
    desired_axis = quat_apply(torch.nn.functional.normalize(command_b[:, 3:7], dim=-1), axis)
    actual = position_b - profile["gun_tip_to_com_m"] * actual_axis
    desired = command_b[:, :3] - profile["gun_tip_to_com_m"] * desired_axis
    residual = actual[:, 1] - desired[:, 1]
    return deadzone_cost(residual, profile["gun_lateral_deadzone_m"],
                         profile["gun_lateral_scale_m"]), actual[:, 1], desired[:, 1]


class BalanceTracker:
    """Finite-memory left/right rate, flight duty and phase-conditioned height.

    Includes front and hind pairs separately, hence detects diagonal-group
    bias without prescribing a trot, four-foot order or stepping frequency.
    Height means use only measured >=40ms, >=5mm flights. Missing phase
    evidence cannot be represented as a fictitious zero-height sample.
    """
    def __init__(self, num_envs, device, dt, profile, gait_profile):
        self.p, self.dt = dict(profile), float(dt)
        for key, value in self.p.items():
            if isinstance(value, (int, float)) and (not math.isfinite(value)
                    or (not key.endswith("weight") and value <= 0.)):
                raise ValueError(f"Invalid VD16 balance parameter {key}")
        self.swing = SwingTracker(num_envs, device, dt, gait_profile)
        self.alpha = -math.expm1(-dt / self.p["memory_s"])
        self.rate = torch.zeros(num_envs, 4, device=device)
        self.duty = torch.zeros_like(self.rate)
        self.height_sum = torch.zeros_like(self.rate)
        self.phase_weight = torch.zeros_like(self.rate)

    def reset(self, env_ids=None):
        self.swing.reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        for value in (self.rate, self.duty, self.height_sum, self.phase_weight):
            value[ids] = 0.

    def step(self, clearance, force_z, base_height, active):
        self.reset(~active)
        events = self.swing.step(clearance, force_z, active)
        meaningful_flight = ((self.swing.air_samples >= self.swing.minimum_air)
                             & (self.swing.peak >= self.swing.p["meaningful_clearance_m"]))
        flight = meaningful_flight.to(clearance.dtype)
        a = self.alpha
        self.rate = (1. - a) * self.rate + a / self.dt * events["meaningful"].to(clearance.dtype)
        self.duty = (1. - a) * self.duty + a * flight
        self.height_sum = (1. - a) * self.height_sum + a * flight * base_height[:, None]
        self.phase_weight = (1. - a) * self.phase_weight + a * flight
        height = self.height_sum / self.phase_weight.clamp_min(1.e-9)
        left, right = [0, 2], [1, 3]
        evidence = (torch.minimum(self.phase_weight[:, left], self.phase_weight[:, right])
                    / self.p["phase_evidence_fraction"]).clamp(0., 1.)
        rate_gap = self.rate[:, left] - self.rate[:, right]
        duty_gap = self.duty[:, left] - self.duty[:, right]
        height_gap = height[:, left] - height[:, right]
        enabled = active.to(clearance.dtype)
        return {
            "rate_cost": deadzone_cost(rate_gap, self.p["rate_deadzone_hz"], self.p["rate_scale_hz"]).mean(-1) * enabled,
            "duty_cost": deadzone_cost(duty_gap, self.p["duty_deadzone"], self.p["duty_scale"]).mean(-1) * enabled,
            "height_cost": (deadzone_cost(height_gap, self.p["height_deadzone_m"], self.p["height_scale_m"])
                            * evidence).mean(-1) * enabled,
            "front_rate_gap_hz": rate_gap[:, 0] * enabled,
            "hind_rate_gap_hz": rate_gap[:, 1] * enabled,
            "front_duty_gap": duty_gap[:, 0] * enabled,
            "front_height_gap_m": height_gap[:, 0] * evidence[:, 0] * enabled,
            "phase_evidence": evidence.min(-1).values * enabled,
        }
