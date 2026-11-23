"""VD15 flat-ground gait costs from actual 200 Hz foot response and contact."""
import math

import torch
from isaaclab.managers import ManagerTermBase

from .vd11_rewards import _validate_physics_rate
from .vd15_gait import SwingTracker


class _PhysicsRateGaitTerm(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.dt, self.decimation = _validate_physics_rate(env)
        self.p = cfg.params["profile"]
        self.asset_cfg, self.sensor_cfg = cfg.params["asset_cfg"], cfg.params["sensor_cfg"]
        self.command_name = cfg.params["command_name"]
        self.asset = env.scene[self.asset_cfg.name]
        self.sensor = env.scene[self.sensor_cfg.name]
        names = tuple(self.p["foot_names"])
        if (tuple(self.asset.body_names[i] for i in self.asset_cfg.body_ids) != names
                or tuple(self.sensor.body_names[i] for i in self.sensor_cfg.body_ids) != names):
            raise ValueError("VD15 needs identical, explicit FL/FR/RL/RR body/sensor ordering")
        if not math.isclose(float(self.sensor.cfg.update_period), self.dt, abs_tol=1e-12):
            raise ValueError("VD15 requires a real contact sensor sample every physics step")
        self.tracker = SwingTracker(env.num_envs, env.device, self.dt, self.p)
        self.events = torch.zeros(env.num_envs, device=env.device)
        self.dense = torch.zeros_like(self.events)
        self.landings = torch.zeros_like(self.events)
        self.low_landings = torch.zeros_like(self.events)
        self.peak_sum = torch.zeros_like(self.events)
        self.meaningful_landings = torch.zeros_like(self.events)
        self.repeat_landings = torch.zeros_like(self.events)
        self.sample_count = 0
        env._physics_step_callbacks.append(self._sample)

    def reset(self, env_ids=None):
        self.tracker.reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        for value in (self.events, self.dense, self.landings, self.low_landings,
                      self.peak_sum, self.meaningful_landings, self.repeat_landings):
            value[ids] = 0.

    def _sample(self):
        clearance = (self.asset.data.body_link_pos_w[:, self.asset_cfg.body_ids, 2]
                     - self._env.scene.env_origins[:, 2:3] - self.p["foot_radius_m"])
        force_z = self.sensor.data.net_forces_w[:, self.sensor_cfg.body_ids, 2]
        command = self._env.command_manager.get_command(self.command_name)
        moving = ((command[:, :2].norm(dim=-1) >= self.p["minimum_linear_command_m_s"])
                  | (command[:, 2].abs() >= self.p["minimum_yaw_command_rad_s"]))
        active = moving & (self._env.episode_length_buf * self._env.step_dt >= self.p["active_after_s"])
        result = self.tracker.step(clearance, force_z, active)
        self.events += result[self.event_key].mean(dim=-1)
        self.landings += result["landing"].sum(dim=-1)
        self.low_landings += (result["landing"] & (result["peak_at_landing_m"] < self.p["clearance_target_m"])).sum(dim=-1)
        self.peak_sum += result["peak_at_landing_m"].sum(dim=-1)
        self.meaningful_landings += result["meaningful"].sum(dim=-1)
        self.repeat_landings += result["repeat_cost"].sum(dim=-1)
        if self.include_overdue:
            self.dense += result["overdue_cost"].mean(dim=-1)
        self.sample_count += 1

    def __call__(self, env, asset_cfg, sensor_cfg, profile, command_name="base_velocity"):
        if self.sample_count != self.decimation:
            raise RuntimeError(f"VD15 expected {self.decimation} physics samples, got {self.sample_count}")
        # RewardManager multiplies by step_dt: charge each event exactly once,
        # but integrate the overdue cost as an ordinary time-density penalty.
        result = self.events / float(env.step_dt) + self.dense / self.sample_count
        metrics = env.command_manager.get_term("ee_target").metrics
        if self.include_overdue:
            metrics["vd15_repeat_fraction"] = self.repeat_landings / self.meaningful_landings.clamp(min=1.)
            metrics["vd15_max_foot_age_s"] = self.tracker.age.max(dim=-1).values
        else:
            metrics["vd15_swing_count"] = self.landings.clone()
            metrics["vd15_mean_peak_clearance_m"] = self.peak_sum / self.landings.clamp(min=1.)
            metrics["vd15_low_swing_fraction"] = self.low_landings / self.landings.clamp(min=1.)
        self.events.zero_()
        self.dense.zero_()
        self.sample_count = 0
        return result


class PhysicsRateSwingClearance(_PhysicsRateGaitTerm):
    event_key = "clearance_cost"
    include_overdue = False


class PhysicsRateGaitRhythm(_PhysicsRateGaitTerm):
    event_key = "repeat_cost"
    include_overdue = True
