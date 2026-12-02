"""Smooth startup, low-speed braking, and four-foot standing stabilization rewards for VF3 TrackStop.

- Four-foot stance, leg stillness, and symmetric standing posture rewards are strictly 0.0
  whenever ``cmd_speed >= 0.05 m/s`` or ``|cmd_wz| >= 0.10 rad/s``, ensuring zero conflict
  with diagonal trot gait rewards during normal 0.20 m/s operation.
- The sharp low-speed velocity kernel (``vf3_stand_zero_vel_exp``, ``std = 0.04 m/s``) is full
  strength at ``<= 0.05 m/s`` and tapers linearly to 0.0 by ``0.16 m/s``, smoothly suppressing
  both startup lurch (0 -> 0.16 m/s) and braking overshoot (0.16 -> 0 m/s) while leaving
  0.20 m/s welding cruise untouched.

Pure PyTorch math so every term can be unit-tested on CPU without launching Isaac Sim.
"""
from __future__ import annotations

import torch


def standing_blend(
    env,
    command_name: str = "base_velocity",
    full_stand_lin_speed: float = 0.02,
    zero_stand_lin_speed: float = 0.05,
    max_yaw_rate: float = 0.10,
) -> torch.Tensor:
    """Smooth activation weight in [0, 1] for four-foot standing stabilization.

    - Returns 0.0 whenever ``lin_speed >= 0.05 m/s`` or ``|wz| >= 0.10 rad/s``.
    - Ramps linearly 0 -> 1 as ``lin_speed`` drops from ``0.05`` down to ``0.02 m/s``
      so swinging feet get a brief touchdown window before stillness penalties peak.
    - Returns 1.0 when ``lin_speed <= 0.02 m/s`` and ``|wz| < 0.10 rad/s``.
    """
    cmd = env.command_manager.get_command(command_name)
    lin_spd = cmd[:, :2].norm(dim=-1)
    yaw_ok = cmd[:, 2].abs() < float(max_yaw_rate)
    span = max(1.0e-6, float(zero_stand_lin_speed - full_stand_lin_speed))
    ramp = ((float(zero_stand_lin_speed) - lin_spd) / span).clamp(0.0, 1.0)
    return torch.where(yaw_ok, ramp, torch.zeros_like(ramp))


def low_speed_vel_blend(
    env,
    command_name: str = "base_velocity",
    full_lin_speed: float = 0.05,
    zero_lin_speed: float = 0.16,
    full_yaw_rate: float = 0.10,
    zero_yaw_rate: float = 0.25,
) -> torch.Tensor:
    """Smooth low-speed activation weight in [0, 1] covering startup and braking transitions.

    - Returns 1.0 for ``lin_speed <= 0.05 m/s`` and ``|wz| <= 0.10 rad/s`` (stand + slow start/stop).
    - Tapers linearly to 0.0 across ``lin_speed in [0.05, 0.16] m/s`` (and ``|wz| in [0.10, 0.25]``).
    - Returns strictly 0.0 at normal 0.20 m/s welding cruise.
    """
    cmd = env.command_manager.get_command(command_name)
    lin_spd = cmd[:, :2].norm(dim=-1)
    yaw_spd = cmd[:, 2].abs()
    lin_span = max(1.0e-6, float(zero_lin_speed - full_lin_speed))
    yaw_span = max(1.0e-6, float(zero_yaw_rate - full_yaw_rate))
    lin_w = ((float(zero_lin_speed) - lin_spd) / lin_span).clamp(0.0, 1.0)
    yaw_w = ((float(zero_yaw_rate) - yaw_spd) / yaw_span).clamp(0.0, 1.0)
    return lin_w * yaw_w


def vf3_stand_zero_vel_exp(
    env,
    asset_cfg,
    command_name: str = "base_velocity",
    std: float = 0.04,
    yaw_scale: float = 0.25,
    full_lin_speed: float = 0.05,
    zero_lin_speed: float = 0.16,
) -> torch.Tensor:
    """Sharp low-speed velocity tracking kernel active across standing, startup, and braking."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    weight = low_speed_vel_blend(
        env,
        command_name=command_name,
        full_lin_speed=full_lin_speed,
        zero_lin_speed=zero_lin_speed,
    )
    v_err_xy = asset.data.root_lin_vel_b[:, :2] - cmd[:, :2]
    w_err_z = asset.data.root_ang_vel_b[:, 2] - cmd[:, 2]
    err_sq = v_err_xy.square().sum(dim=-1) + (float(yaw_scale) * w_err_z).square()
    score = torch.exp(-err_sq / max(1.0e-8, float(std) ** 2))
    return score * weight.to(score.dtype)


def vf3_stand_four_feet_contact(
    env,
    sensor_cfg,
    command_name: str = "base_velocity",
    contact_threshold_n: float = 20.0,
    air_foot_penalty_scale: float = 1.5,
) -> torch.Tensor:
    """Decisive four-foot stance reward when stopped: +1.0 for all 4 grounded, negative for lifted feet.

    Creates a strong margin over in-place stepping (which otherwise exploits AMP's walking prior):
      - All 4 feet grounded (> threshold): +1.0
      - 3 feet grounded (1 lifted): -0.375
      - 2 feet grounded (diagonal stepping): -0.75
    Strictly 0.0 whenever ``cmd_speed >= 0.05 m/s`` or ``|cmd_wz| >= 0.10 rad/s``.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    fz = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]
    grounded = fz > float(contact_threshold_n)
    all4 = grounded.all(dim=-1).to(fz.dtype)
    air_frac = (~grounded).to(fz.dtype).mean(dim=-1)
    score = all4 - float(air_foot_penalty_scale) * air_frac
    return score * standing_blend(env, command_name).to(fz.dtype)


def vf3_stand_leg_joint_vel(
    env,
    asset_cfg,
    command_name: str = "base_velocity",
    cost_cap: float = 25.0,
) -> torch.Tensor:
    """Capped squared leg joint velocity penalty during standing to eliminate in-place stepping."""
    asset = env.scene[asset_cfg.name]
    qd = asset.data.joint_vel[:, asset_cfg.joint_ids]
    cost = qd.square().sum(dim=-1).clamp_max(float(cost_cap))
    return cost * standing_blend(env, command_name).to(cost.dtype)


def vf3_stand_leg_posture(
    env,
    asset_cfg,
    command_name: str = "base_velocity",
    symmetry_weight: float = 1.0,
    cost_cap: float = 4.0,
) -> torch.Tensor:
    """Standing leg posture centering + left-right mirror symmetry penalty.

    Expects ``asset_cfg.joint_ids`` in explicit 12-leg order (``preserve_order=True``):
    ``[FL_hip, FL_thigh, FL_calf, FR_hip, FR_thigh, FR_calf, RL_hip, RL_thigh, RL_calf, RR_hip, RR_thigh, RR_calf]``.
    """
    asset = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    q = asset.data.joint_pos[:, ids]
    q_def = asset.data.default_joint_pos[:, ids]
    center_err = (q - q_def).square().sum(dim=-1)

    # Left-right sagittal mirror symmetry prevents freezing mid-stride with split legs.
    sym_err = (
        (q[:, 0] + q[:, 3]).square()
        + (q[:, 1] - q[:, 4]).square()
        + (q[:, 2] - q[:, 5]).square()
        + (q[:, 6] + q[:, 9]).square()
        + (q[:, 7] - q[:, 10]).square()
        + (q[:, 8] - q[:, 11]).square()
    )
    cost = (center_err + float(symmetry_weight) * sym_err).clamp_max(float(cost_cap))
    return cost * standing_blend(env, command_name).to(cost.dtype)
