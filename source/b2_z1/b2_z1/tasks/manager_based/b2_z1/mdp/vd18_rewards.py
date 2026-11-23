"""VD18: bounded coarse/fine TCP tracking, using the unchanged actual TCP."""
import math

import torch

from b2_z1.rsl_rl.utils.vd18_tracking_metrics import tracking_sample_totals
from .tcp_frame import tcp_pose_b


def multiscale_position_kernel(error, fine_std=.1, coarse_std=.5, fine_fraction=.5):
    """Both terms peak at one; retain a useful signal at the observed .6 m error."""
    if (not all(math.isfinite(v) for v in (fine_std, coarse_std, fine_fraction))
            or not 0 < fine_std < coarse_std or not 0 < fine_fraction < 1):
        raise ValueError("VD18 requires finite 0 < fine_std < coarse_std and 0 < fine_fraction < 1")
    squared = error.square().sum(dim=-1)
    coarse = torch.exp(-squared / coarse_std**2)
    fine = torch.exp(-squared / fine_std**2)
    return (1. - fine_fraction) * coarse + fine_fraction * fine, coarse, fine


def position_command_error_multiscale(env, command_name, asset_cfg, base_name="base_link",
                                     fine_std=.1, coarse_std=.5, fine_fraction=.5):
    """Calculate before native autoreset; diagnostics do not enter the actor."""
    robot = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    position, _ = tcp_pose_b(robot, base_name)
    error = position - command[:, :3]
    reward, coarse, fine = multiscale_position_kernel(error, fine_std, coarse_std, fine_fraction)
    env._vd18_tracking_sample = tracking_sample_totals(
        robot.data.root_lin_vel_b, env.command_manager.get_command("base_velocity"),
        error.norm(dim=-1), env.episode_length_buf * env.step_dt, coarse, fine)
    return reward
