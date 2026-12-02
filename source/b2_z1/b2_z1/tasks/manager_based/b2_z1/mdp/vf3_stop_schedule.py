"""Pure-PyTorch smooth startup / deceleration / zero-speed hold / restart velocity schedule for VF3 TrackStop.

Combines:
  1. Pre-start stationary hold + C2 quintic smoothstep startup ramp (0.0 -> 1.0, matching
     MuJoCo deployment's startup ramp from a dead-still four-foot stance).
  2. Mid-episode C1 cubic smoothstep deceleration (1.0 -> 0.0), four-foot stationary hold,
     and smooth re-acceleration (0.0 -> 1.0) back into curved seam tracking.
"""
from __future__ import annotations

import torch


def cubic_smoothstep(u: torch.Tensor) -> torch.Tensor:
    """C1 smoothstep on [0, 1] with zero slope at both endpoints."""
    x = u.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def quintic_smoothstep(u: torch.Tensor) -> torch.Tensor:
    """C2 smoothstep on [0, 1] with zero velocity and acceleration at both endpoints."""
    x = u.clamp(0.0, 1.0)
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def compute_start_speed_scale(
    time_s: torch.Tensor,
    start_hold_s: torch.Tensor,
    start_ramp_s: torch.Tensor,
) -> torch.Tensor:
    """Compute per-env startup speed scale in [0, 1] with optional initial stationary hold."""
    t = time_s.to(torch.float32)
    ramp = start_ramp_s.clamp_min(1.0e-4)
    u = (t - start_hold_s) / ramp
    return quintic_smoothstep(u)


def compute_stop_speed_scale(
    time_s: torch.Tensor,
    has_stop_cycle: torch.Tensor,
    decel_start_s: torch.Tensor,
    decel_dur_s: torch.Tensor,
    hold_dur_s: torch.Tensor,
    accel_dur_s: torch.Tensor,
) -> torch.Tensor:
    """Compute per-env multiplicative speed scale in [0, 1] for mid-episode stop-and-go cycles.

    Timeline for envs with ``has_stop_cycle == True``:
      - ``t <= decel_start_s``: scale = 1.0 (normal cruise)
      - ``decel_start_s < t < decel_end_s``: cubic smoothstep 1.0 -> 0.0
      - ``decel_end_s <= t <= hold_end_s``: scale = 0.0 (stationary 4-foot stand)
      - ``hold_end_s < t < accel_end_s``: cubic smoothstep 0.0 -> 1.0
      - ``t >= accel_end_s``: scale = 1.0 (resumed cruise)
    """
    t = time_s.to(torch.float32)
    d_dur = decel_dur_s.clamp_min(1.0e-4)
    a_dur = accel_dur_s.clamp_min(1.0e-4)
    h_dur = hold_dur_s.clamp_min(0.0)

    decel_end = decel_start_s + d_dur
    hold_end = decel_end + h_dur
    accel_end = hold_end + a_dur

    dec_u = (t - decel_start_s) / d_dur
    dec_scale = 1.0 - cubic_smoothstep(dec_u)

    acc_u = (t - hold_end) / a_dur
    acc_scale = cubic_smoothstep(acc_u)

    scale = torch.ones_like(t)
    in_decel = (t > decel_start_s) & (t < decel_end)
    in_hold = (t >= decel_end) & (t <= hold_end)
    in_accel = (t > hold_end) & (t < accel_end)

    scale = torch.where(in_decel, dec_scale, scale)
    scale = torch.where(in_hold, torch.zeros_like(scale), scale)
    scale = torch.where(in_accel, acc_scale, scale)
    return torch.where(has_stop_cycle, scale, torch.ones_like(scale))


def compute_start_stop_speed_scale(
    time_s: torch.Tensor,
    start_hold_s: torch.Tensor,
    start_ramp_s: torch.Tensor,
    has_stop_cycle: torch.Tensor,
    decel_start_s: torch.Tensor,
    decel_dur_s: torch.Tensor,
    hold_dur_s: torch.Tensor,
    accel_dur_s: torch.Tensor,
) -> torch.Tensor:
    """Unified startup + mid-episode stop/restart multiplicative speed envelope in [0, 1]."""
    s_start = compute_start_speed_scale(time_s, start_hold_s, start_ramp_s)
    s_stop = compute_stop_speed_scale(
        time_s, has_stop_cycle, decel_start_s, decel_dur_s, hold_dur_s, accel_dur_s
    )
    return s_start * s_stop
