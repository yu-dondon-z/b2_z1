"""Existing command tracking, with separate forward/lateral tolerances."""
import math

import torch

from b2_z1.rsl_rl.utils.vd20_alignment_metrics import sample_totals
from .tcp_frame import tcp_pose_b
from .vd19_rewards import projected_axis_yaw_cost


def planar_velocity_kernel(actual, command, forward_std=.2, lateral_std=.04):
    if not all(math.isfinite(x) and x > 0 for x in (forward_std, lateral_std)):
        raise ValueError("Velocity tolerances must be finite and positive")
    error = actual[..., :2]-command[..., :2]
    return torch.exp(-(error[..., 0]/forward_std).square()-(error[..., 1]/lateral_std).square())


def track_planar_velocity_exp(env, asset_cfg, command_name="base_velocity", forward_std=.2, lateral_std=.04):
    return planar_velocity_kernel(env.scene[asset_cfg.name].data.root_lin_vel_b,
                                  env.command_manager.get_command(command_name), forward_std, lateral_std)


def working_alignment_penalty(env, asset_cfg, profile, command_name="ee_target"):
    robot = env.scene[asset_cfg.name]
    position, quaternion = tcp_pose_b(robot)
    command = env.command_manager.get_command(command_name)
    cost, yaw, valid = projected_axis_yaw_cost(quaternion, command[:, 3:7], profile)
    time_s = env.episode_length_buf*env.step_dt
    env._vd20_alignment_sample = sample_totals(
        robot.data.root_lin_vel_b, robot.data.root_ang_vel_b,
        env.command_manager.get_command("base_velocity"),
        (position-command[:, :3]).norm(dim=-1), yaw, valid, time_s, profile)
    return cost*(time_s >= profile["active_after_s"])
