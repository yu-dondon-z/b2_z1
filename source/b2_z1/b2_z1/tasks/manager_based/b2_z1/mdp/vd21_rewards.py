"""Independent forward tracking and episode-local, signed slow lateral error."""
import math

import torch
from isaaclab.managers import ManagerTermBase


def track_forward_vel_x_exp(env, asset_cfg, command_name, std):
    actual_x = env.scene[asset_cfg.name].data.root_lin_vel_b[:, 0]
    command_x = env.command_manager.get_command(command_name)[:, 0]
    return torch.exp(-((actual_x - command_x) / std).square())


class PersistentLateralDrift(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        dt = float(env.step_dt)
        tau = cfg.params["profile"]["lateral_tau_s"]
        if not math.isfinite(dt) or dt <= 0 or not math.isfinite(tau) or tau <= 0:
            raise ValueError("Invalid lateral drift filter time constants")
        self.alpha = -math.expm1(-dt / tau)
        self.average_error_mps = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        self.average_error_mps[slice(None) if env_ids is None else env_ids] = 0.

    def __call__(self, env, asset_cfg, command_name, profile):
        actual_y = env.scene[asset_cfg.name].data.root_lin_vel_b[:, 1]
        command_y = env.command_manager.get_command(command_name)[:, 1]
        self.average_error_mps.lerp_(actual_y - command_y, self.alpha)
        excess = (self.average_error_mps.abs() - profile["lateral_deadzone_mps"]).clamp_min(0.)
        cost = (excess / profile["lateral_scale_mps"]).square().clamp_max(profile["lateral_cost_cap"])
        return cost * (env.episode_length_buf * env.step_dt >= profile["active_after_s"])
