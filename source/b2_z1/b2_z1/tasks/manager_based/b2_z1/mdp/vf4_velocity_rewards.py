"""True-physics tangential constant-speed rewards for VF4 (B2 + ROKAE AR5).

All rewards are pure PyTorch math so every term can be unit-tested on CPU without Isaac Sim.
Rewards strictly evaluate ground-truth post-physics TCP velocity along the true seam tangent
(zero step lag, zero estimator bias leakage into the training objective), while the actor
observes only the noisy/slipped/delayed onboard estimate.
"""
from __future__ import annotations

import torch

from .vf1_rewards import vf1_base_stability_gate


def _speed_state(env, command_name: str) -> dict[str, torch.Tensor]:
    cmd = env.command_manager.get_term(command_name)
    return cmd.compute_true_speed_state()


def vf4_tcp_tan_speed_tracking_exp(
    env,
    command_name: str = "ee_target",
    std: float = 0.035,
    use_stability_gate: bool = True,
    gate_deadzone_rad: float = 0.04,
    gate_scale_rad: float = 0.08,
) -> torch.Tensor:
    """Exponential kernel on true tangential TCP speed error ``v_tcp_tan_true - v_target``."""
    state = _speed_state(env, command_name)
    err = state["v_tcp_tan_true"] - state["v_target"]
    rew = torch.exp(-(err.square()) / (float(std) ** 2))
    if use_stability_gate:
        gate = vf1_base_stability_gate(
            env, deadzone_rad=gate_deadzone_rad, scale_rad=gate_scale_rad
        )
        rew = rew * gate
    return rew


def vf4_tcp_tan_accel_penalty(
    env,
    command_name: str = "ee_target",
    scale_mps2: float = 1.5,
    cost_cap: float = 9.0,
) -> torch.Tensor:
    """Capped quadratic penalty on true tangential TCP acceleration ``|dv_tan/dt|^2``.

    Directly suppresses the 2.29 Hz arm fore-aft pumping while permitting smooth anti-phase
    arm compensation that holds tangential world speed constant during trotting.
    """
    state = _speed_state(env, command_name)
    accel = state["a_tcp_tan_true"]
    return (accel / float(scale_mps2)).square().clamp_max(float(cost_cap))


def vf4_longitudinal_center_penalty(
    env,
    command_name: str = "ee_target",
    x_center_m: float = -0.95,
    deadzone_m: float = 0.04,
    scale_m: float = 0.06,
    cost_cap: float = 9.0,
) -> torch.Tensor:
    """Deadzone quadratic centering penalty keeping TCP x near ``x_center_m`` (+/-deadzone).

    Provides an unrestricted +/-4 cm longitudinal stroke band around -0.95 m (10x wider than
    the +/-4.2 mm stroke required to cancel 2.29 Hz trot surge) while preventing the arm from
    drifting onto the -1.06 m full-extension boundary where vertical-to-longitudinal coupling spikes.
    """
    state = _speed_state(env, command_name)
    offset = (state["tcp_x_b"] - float(x_center_m)).abs()
    excess = (offset - float(deadzone_m)).clamp_min(0.0)
    return (excess / float(scale_m)).square().clamp_max(float(cost_cap))
