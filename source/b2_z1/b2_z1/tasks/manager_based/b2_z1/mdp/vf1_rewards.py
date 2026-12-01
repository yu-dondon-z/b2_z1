"""Decoupled point-to-line closed-loop rewards with base-stability gating for VF1.

Pure PyTorch math so every reward can be unit-tested on CPU without Isaac Sim.
Evaluates exact current-state point-to-line error via ``command.compute_true_line_error()``
so reward credit assignment has zero 1-step lag relative to post-physics robot state.
"""
from __future__ import annotations

import torch


def _true_state(env, command_name: str) -> dict[str, torch.Tensor]:
    cmd = env.command_manager.get_term(command_name)
    return cmd.compute_true_line_error()


def vf1_base_stability_gate(
    env,
    *,
    asset_name: str = "robot",
    deadzone_rad: float = 0.04,
    scale_rad: float = 0.08,
) -> torch.Tensor:
    """Smooth task-priority gate in (0, 1] suppressing fine arm credit when the chassis tilts.

    Below ``deadzone_rad`` (~2.3 deg normal trotting), gate == 1.0 identically.
    Above ``deadzone_rad``, decays smoothly so chassis stability strictly outranks fine EE credit.
    """
    asset = env.scene[asset_name]
    gz = (-asset.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
    tilt_rad = torch.acos(gz)
    excess = (tilt_rad - float(deadzone_rad)).clamp_min(0.0)
    return torch.exp(-(excess / float(scale_rad)).square())


def vf1_lateral_line_tracking_exp(
    env,
    command_name: str = "ee_target",
    std: float = 0.025,
    use_stability_gate: bool = False,
    gate_deadzone_rad: float = 0.04,
    gate_scale_rad: float = 0.08,
) -> torch.Tensor:
    """Exponential kernel on true horizontal point-to-line distance (unclamped, bias-aware)."""
    state = _true_state(env, command_name)
    lat_err = state["signed_lat_err"]
    rew = torch.exp(-(lat_err.square()) / (float(std) ** 2))
    if use_stability_gate:
        gate = vf1_base_stability_gate(
            env, deadzone_rad=gate_deadzone_rad, scale_rad=gate_scale_rad
        )
        cmd = env.command_manager.get_term(command_name)
        if hasattr(cmd, "metrics"):
            cmd.metrics["vf1_base_stability_gate"] = gate
        rew = rew * gate
    return rew


def vf1_vertical_clearance_tracking_exp(
    env,
    command_name: str = "ee_target",
    std: float = 0.025,
    use_stability_gate: bool = False,
    gate_deadzone_rad: float = 0.04,
    gate_scale_rad: float = 0.08,
) -> torch.Tensor:
    """Independent exponential kernel on vertical gun-tip clearance error above ground seam."""
    state = _true_state(env, command_name)
    z_err = state["ez_w"]
    rew = torch.exp(-(z_err.square()) / (float(std) ** 2))
    if use_stability_gate:
        gate = vf1_base_stability_gate(
            env, deadzone_rad=gate_deadzone_rad, scale_rad=gate_scale_rad
        )
        rew = rew * gate
    return rew


def vf1_longitudinal_zone_penalty(
    env,
    command_name: str = "ee_target",
    x_min_m: float = -1.05,
    x_max_m: float = -0.85,
    scale_m: float = 0.08,
    cost_cap: float = 9.0,
) -> torch.Tensor:
    """Deadzone quadratic penalty keeping TCP x in base_link within [x_min_m, x_max_m].

    Zero penalty inside the comfortable 20 cm longitudinal band so the arm can absorb base
    pitch/surge without fighting a pinned x=-0.95 m setpoint, while preventing drift into
    joint limits or rear-leg collisions.
    """
    state = _true_state(env, command_name)
    tcp_x_b = state["tcp_b"][:, 0]
    below = (float(x_min_m) - tcp_x_b).clamp_min(0.0)
    above = (tcp_x_b - float(x_max_m)).clamp_min(0.0)
    excess = below + above
    return (excess / float(scale_m)).square().clamp_max(float(cost_cap))
