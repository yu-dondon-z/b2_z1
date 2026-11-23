"""Soft command-relative gun yaw, independent of pitch and lateral position."""
import math

import torch

from b2_z1.rsl_rl.utils.vd19_tracking_metrics import sample_totals
from .tcp_frame import quat_apply, tcp_pose_b


def projected_axis_yaw_cost(actual_quat, desired_quat, profile):
    p = profile
    for name in ("yaw_deadzone_rad", "yaw_scale_rad", "yaw_cost_cap", "minimum_axis_projection"):
        if not math.isfinite(p[name]) or p[name] <= 0:
            raise ValueError(f"Invalid VD19 yaw parameter {name}")
    if p["yaw_deadzone_rad"] >= math.pi or p["minimum_axis_projection"] >= 1.:
        raise ValueError("Invalid VD19 yaw deadzone/projection threshold")
    unit = torch.zeros_like(actual_quat[..., 1:]); unit[..., 0] = 1.
    actual = quat_apply(torch.nn.functional.normalize(actual_quat, dim=-1), unit)
    desired = quat_apply(torch.nn.functional.normalize(desired_quat, dim=-1), unit)
    actual_valid = ((actual_quat.norm(dim=-1) > 1.e-6) & torch.isfinite(actual).all(-1)
                    & (actual[..., :2].norm(dim=-1) >= p["minimum_axis_projection"]))
    desired_valid = ((desired_quat.norm(dim=-1) > 1.e-6) & torch.isfinite(desired).all(-1)
                     & (desired[..., :2].norm(dim=-1) >= p["minimum_axis_projection"]))
    valid = actual_valid & desired_valid
    cross = desired[..., 0]*actual[..., 1] - desired[..., 1]*actual[..., 0]
    dot = (actual[..., :2]*desired[..., :2]).sum(dim=-1)
    # atan2(0,0) has undefined derivatives; missing projection is not a valid
    # zero yaw measurement. Its count remains separate in the telemetry.
    yaw = torch.atan2(torch.where(valid, cross, 0.), torch.where(valid, dot, 1.))
    cost = ((yaw.abs()-p["yaw_deadzone_rad"]).clamp_min(0.)/p["yaw_scale_rad"]).square()
    # Do not let a policy evade the yaw objective by standing the gun
    # vertically. If the command itself is vertical, yaw really is undefined
    # and the original full gun-axis tracking remains responsible for pitch.
    cost = torch.where(valid, cost.clamp_max(p["yaw_cost_cap"]),
                       torch.where(desired_valid, p["yaw_cost_cap"], 0.))
    return cost, yaw, valid


def working_yaw_penalty(env, asset_cfg, profile, command_name="ee_target"):
    robot = env.scene[asset_cfg.name]
    position, quaternion = tcp_pose_b(robot)
    command = env.command_manager.get_command(command_name)
    cost, yaw, valid = projected_axis_yaw_cost(quaternion, command[:, 3:7], profile)
    time_s = env.episode_length_buf * env.step_dt
    env._vd19_tracking_sample = sample_totals(
        robot.data.root_lin_vel_b, env.command_manager.get_command("base_velocity"),
        (position-command[:, :3]).norm(dim=-1), yaw, valid, time_s, profile["yaw_deadzone_rad"])
    return cost * (time_s >= profile["active_after_s"])
