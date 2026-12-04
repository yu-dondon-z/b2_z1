from __future__ import annotations

import torch
from typing import TYPE_CHECKING
from isaaclab.sensors import ContactSensor
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedEnv
    from isaaclab.assets import Articulation

from isaaclab.utils.math import quat_apply_inverse, quat_conjugate, quat_mul
from .tcp_frame import tcp_pose_b


def amp_foot_pos(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Dataset-ordered foot positions in the base frame, without arm features."""
    asset = env.scene[asset_cfg.name]
    feet_w = asset.data.body_pos_w[:, asset_cfg.body_ids]
    root_quat = asset.data.root_quat_w[:, None, :].expand(-1, feet_w.shape[1], -1)
    return quat_apply_inverse(root_quat, feet_w - asset.data.root_pos_w[:, None, :]).reshape(env.num_envs, -1)


def amp_base_height(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Height above the local flat ground used by the reference motions."""
    asset = env.scene[asset_cfg.name]
    ground_height = env.cfg.commands.base_velocity.ground_height
    return (asset.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2] - ground_height).unsqueeze(-1)

def base_external_force(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """observe external force applied on the base"""
    asset: Articulation = env.scene[asset_cfg.name]
    # shape: (num_envs, 3)
    return asset._external_force_b[:, asset_cfg.body_ids, :].squeeze(1).clone()


def contact(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg):
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    # first_contact = contact_sensor.data.net_forces_w(env.step_dt)[:, sensor_cfg.body_ids]

    contact_force = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(
        dim=-1
    )
    return contact_force

def end_effector_relative_pose(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]

    rel_pos, rel_quat = tcp_pose_b(asset)
    return torch.cat([rel_pos, rel_quat], dim=-1)


def vf1_ee_line_error(
    env: ManagerBasedEnv,
    command_name: str = "ee_target",
) -> torch.Tensor:
    """8D closed-loop PI point-to-line observation in gravity-aligned frame H: [e_perp_h*5 (3), t_xy_h (2), I_perp_h*10 (3)]."""
    cmd = env.command_manager.get_term(command_name)
    return cmd.line_error_obs.clone()


def vf1_privileged_line_state(
    env: ManagerBasedEnv,
    command_name: str = "ee_target",
) -> torch.Tensor:
    """6D privileged critic observation: [true_e_perp_h (3), tcp_bias_b (3)] in meters."""
    cmd = env.command_manager.get_term(command_name)
    return torch.cat((cmd.true_perp_b, cmd.tcp_bias_b), dim=-1)


def vf4_tcp_speed_obs(
    env: ManagerBasedEnv,
    command_name: str = "ee_target",
) -> torch.Tensor:
    """3D onboard tangential TCP velocity closed-loop obs: [e_v_tan*4, I_v_tan*20, x_stroke_rel]."""
    cmd = env.command_manager.get_term(command_name)
    return cmd.vf4_speed_obs.clone()


def vf4_privileged_speed_state(
    env: ManagerBasedEnv,
    command_name: str = "ee_target",
) -> torch.Tensor:
    """2D privileged critic observation: [v_tcp_tan_true, v_tcp_tan_est - v_tcp_tan_true] (m/s)."""
    cmd = env.command_manager.get_term(command_name)
    return cmd.vf4_priv_speed_state.clone()




