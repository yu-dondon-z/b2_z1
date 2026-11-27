"""VE1-isolated gait quality rewards (preventing low-clearance high-frequency shuffling).

Pure PyTorch math so rewards can be unit-tested on CPU without starting Isaac Sim.
"""
from __future__ import annotations

import torch


def _is_moving(env, command_name: str, min_lin_speed: float = 0.05, min_yaw_rate: float = 0.1) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    return (cmd[:, :2].norm(dim=-1) >= min_lin_speed) | (cmd[:, 2].abs() >= min_yaw_rate)


def ve1_feet_air_time(
    env,
    sensor_cfg,
    command_name: str = "base_velocity",
    min_air_s: float = 0.04,
    target_air_s: float = 0.24,
    exponent: float = 1.0,
) -> torch.Tensor:
    """Strictly nonnegative air-time reward on touchdown, normalized by step_dt.

    Gives 0 credit to <40 ms micro-chatter and rises linearly (exponent=1.0) up to
    ``target_air_s=0.24 s``. Because ``(t - 0.04) / t = 1 - 0.04/t`` is strictly
    increasing in ``t``, full ~220-260 ms swings always beat faster half-steps while
    providing a strong, non-vanishing gradient right from 60 ms swings.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    span = max(1e-6, float(target_air_s - min_air_s))
    norm = ((last_air_time - min_air_s) / span).clamp(min=0.0, max=1.0)
    credit = norm if float(exponent) == 1.0 else norm.pow(float(exponent))
    # Divide by step_dt so RewardManager's (* step_dt) yields exact event-level credit.
    per_env = (credit * first_contact.to(credit.dtype)).mean(dim=-1) / float(env.step_dt)
    return per_env * _is_moving(env, command_name).to(credit.dtype)


def ve1_diagonal_trot_sync(
    env,
    sensor_cfg,
    command_name: str = "base_velocity",
    contact_threshold_n: float = 15.0,
    non_diag_penalty: float = 0.5,
) -> torch.Tensor:
    """Single clean trot-structure reward: +1 on diagonal 2-foot swing, -0.5 otherwise.

    Expects ordered [FL_foot, FR_foot, RL_foot, RR_foot] contact bodies. While moving,
    rewards clean diagonal two-foot swing (FL+RR or FR+RL airborne, opposite diagonal
    grounded) and penalizes 4-foot stance pauses, 1-foot hobbling, pacing, or 3+ air
    flight — eliminating the 'ba-dum ... pause' all-4-stance local optimum cleanly.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    fz = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]
    air = fz < float(contact_threshold_n)
    diag_a = air[:, 0] & air[:, 3] & (~air[:, 1]) & (~air[:, 2])
    diag_b = air[:, 1] & air[:, 2] & (~air[:, 0]) & (~air[:, 3])
    clean_diag = diag_a | diag_b
    score = torch.where(clean_diag, torch.ones_like(fz[:, 0]), -float(non_diag_penalty) * torch.ones_like(fz[:, 0]))
    return score * _is_moving(env, command_name).to(fz.dtype)


def ve1_foot_swing_clearance(
    env,
    asset_cfg,
    sensor_cfg,
    command_name: str = "base_velocity",
    target_clearance_m: float = 0.07,
    foot_radius_m: float = 0.032,
    contact_threshold_n: float = 10.0,
) -> torch.Tensor:
    """Continuous swing-phase foot bottom clearance reward (0 when grounded or standing).

    Encourages lifting swinging feet cleanly to ~55-75 mm above ground instead of
    shuffling 5-7 mm off the floor.
    """
    asset = env.scene[asset_cfg.name]
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    foot_z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2]
    env_z = env.scene.env_origins[:, 2:3]
    clearance = (foot_z - env_z - foot_radius_m).clamp_min(0.0)
    in_air = (contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] < contact_threshold_n).to(clearance.dtype)
    # Smoothly saturating credit up to target_clearance_m (70 mm) so feet don't kick excessively high.
    credit = (clearance / target_clearance_m).clamp(min=0.0, max=1.0)
    per_env = (credit * in_air).mean(dim=-1)
    return per_env * _is_moving(env, command_name).to(clearance.dtype)


def ve1_lateral_arm_velocity(env, asset_cfg) -> torch.Tensor:
    """Squared angular velocity on lateral gun-sway joints (joint1, joint7).

    Strongly damps stride-coupled lateral wobbling (~1 rad/s) while barely affecting
    slow Stage 2 periodic gun motion (~0.06 rad/s -> 0.0036 rad^2/s^2).
    """
    asset = env.scene[asset_cfg.name]
    vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    return torch.sum(vel.square(), dim=-1)


def ve1_base_height_penalty(
    env,
    asset_cfg,
    target_height_m: float = 0.53,
    deadzone_m: float = 0.005,
    scale_m: float = 0.02,
    cost_cap: float = 9.0,
) -> torch.Tensor:
    """Capped deadzone squared penalty on base height deviation to suppress vertical bobbing."""
    asset = env.scene[asset_cfg.name]
    height = asset.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    excess = ((height - target_height_m).abs() - deadzone_m).clamp_min(0.0)
    return (excess / scale_m).square().clamp_max(cost_cap)


try:
    from .vd11_rewards import PhysicsRateWorldTCPHighpass as _BaseWorldTCPHighpass
except ImportError:  # pragma: no cover - CPU unit tests without Isaac Lab
    _BaseWorldTCPHighpass = None

if _BaseWorldTCPHighpass is not None:
    class CappedPhysicsRateWorldTCPHighpass(_BaseWorldTCPHighpass):
        """Tight 6 mm 200 Hz world TCP high-pass with an upper cap to prevent vloss spikes."""

        def __init__(self, cfg, env):
            self.cost_cap = float(cfg.params.get("cost_cap", 25.0))
            super().__init__(cfg, env)

        def __call__(self, env, asset_cfg, base_name="base_link", cutoff=3.0,
                     deadzone=0.001, scale=0.006, lateral_weight=3.0,
                     active_after=2.0, cost_cap=25.0):
            return super().__call__(
                env, asset_cfg, base_name=base_name, cutoff=cutoff,
                deadzone=deadzone, scale=scale, lateral_weight=lateral_weight,
                active_after=active_after,
            ).clamp_max(self.cost_cap)
