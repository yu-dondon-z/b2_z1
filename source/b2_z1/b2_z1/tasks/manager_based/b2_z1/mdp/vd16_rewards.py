"""VD16 reward-only measurements; no controller, contact or actor mutation."""
import math

import torch
from isaaclab.managers import ManagerTermBase

from .tcp_frame import tcp_pose_b
from .vd11_rewards import _validate_physics_rate
from .vd16_balance import BalanceTracker, deadzone_cost, gun_load_lateral_state


def gun_load_lateral_penalty(env, asset_cfg, profile, command_name="ee_target"):
    position, quaternion = tcp_pose_b(env.scene[asset_cfg.name])
    command = env.command_manager.get_command(command_name)
    cost, actual, desired = gun_load_lateral_state(position, quaternion, command, profile)
    active = env.episode_length_buf * env.step_dt >= profile["active_after_s"]
    env.command_manager.get_term(command_name).metrics.update({
        "vd16_gun_com_y_m": actual,
        "vd16_command_gun_com_y_m": desired,
        "vd16_gun_com_lateral_error_m": (actual - desired).abs(),
    })
    return cost * active


class PhysicsRateGaitBalance(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.dt, self.decimation = _validate_physics_rate(env)
        self.p, self.gp = cfg.params["profile"], cfg.params["gait_profile"]
        self.asset_cfg, self.sensor_cfg = cfg.params["asset_cfg"], cfg.params["sensor_cfg"]
        self.command_name = cfg.params["command_name"]
        self.asset, self.sensor = env.scene[self.asset_cfg.name], env.scene[self.sensor_cfg.name]
        names = tuple(self.gp["foot_names"])
        if (tuple(self.asset.body_names[i] for i in self.asset_cfg.body_ids) != names
                or tuple(self.sensor.body_names[i] for i in self.sensor_cfg.body_ids) != names
                or not math.isclose(float(self.sensor.cfg.update_period), self.dt, abs_tol=1e-12)):
            raise ValueError("VD16 requires ordered real 200Hz FL/FR/RL/RR contacts")
        self.tracker = BalanceTracker(env.num_envs, env.device, self.dt, self.p, self.gp)
        self.total = torch.zeros(env.num_envs, device=env.device)
        self.sample_count = 0
        env._physics_step_callbacks.append(self._sample)

    def reset(self, env_ids=None):
        self.tracker.reset(env_ids)
        self.total[slice(None) if env_ids is None else env_ids] = 0.

    def _sample(self):
        data = self.asset.data
        clearance = (data.body_link_pos_w[:, self.asset_cfg.body_ids, 2]
                     - self._env.scene.env_origins[:, 2:3] - self.gp["foot_radius_m"])
        force_z = self.sensor.data.net_forces_w[:, self.sensor_cfg.body_ids, 2]
        command = self._env.command_manager.get_command(self.command_name)
        moving = ((command[:, :2].norm(dim=-1) >= self.gp["minimum_linear_command_m_s"])
                  | (command[:, 2].abs() >= self.gp["minimum_yaw_command_rad_s"]))
        active = moving & (self._env.episode_length_buf * self._env.step_dt >= self.p["active_after_s"])
        height = data.root_pos_w[:, 2] - self._env.scene.env_origins[:, 2]
        result = self.tracker.step(clearance, force_z, height, active)
        gravity = data.projected_gravity_b
        roll = torch.atan2(-gravity[:, 1], -gravity[:, 2])
        roll_cost = deadzone_cost(roll, self.p["roll_deadzone_rad"], self.p["roll_scale_rad"])
        # Inner/outer legs need not have identical timing in a turn or sidestep.
        straight = torch.exp(-(command[:, 1] / self.p["straight_lateral_scale_m_s"]).square()
                             - (command[:, 2] / self.p["straight_yaw_scale_rad_s"]).square())
        paired = sum(self.p[key + "_weight"] * result[key + "_cost"] for key in ("rate", "duty", "height"))
        self.total += (straight * paired + self.p["roll_weight"] * roll_cost) * active
        metrics = self._env.command_manager.get_term("ee_target").metrics
        metrics.update({"vd16_" + name: value for name, value in result.items()})
        metrics["vd16_base_roll_rad"] = roll
        metrics["vd16_straight_balance_gate"] = straight
        self.sample_count += 1

    def __call__(self, env, asset_cfg, sensor_cfg, profile, gait_profile, command_name="base_velocity"):
        if self.sample_count != self.decimation:
            raise RuntimeError(f"VD16 expected {self.decimation} physics samples, got {self.sample_count}")
        # All costs are time densities, unlike VD15's once-per-touchdown costs.
        result = self.total / self.sample_count
        self.total.zero_()
        self.sample_count = 0
        return result
