"""Per-environment automatic Stage 2 curriculum command generators for VF3 (`arm-auto`).

Both command classes read the shared per-environment difficulty tensor
``base_cmd.arm_curriculum_levels`` (integers in ``{0..4}``, updated by
``vf3_arm_auto_levels`` inside ``CurriculumManager.compute`` right before
``CommandManager.reset`` on every episode reset).
"""
from __future__ import annotations

import torch

from ..vf3_arm_curriculum import VF3ArmLevelTable
from .vd22_staged_command import VD22CurveCommand, VD22ToolCommand
from .vd5_geometry import world_position_to_base
from .vd5_startup_command import VD5StartupCurveCommand, interpolate_quaternion
from .vf1_line_command import VF1SeamLineCommand
from .vf1_line_geometry import pack_closed_loop_line_obs, update_leaky_integral
from ..tcp_frame import quat_mul


class VF3AutoArmCurveCommand(VD22CurveCommand):
    """Straight hold/move command generator whose move probability and amplitude track per-env level."""

    def __init__(self, cfg, env):
        profile = getattr(env.cfg, "vf3_stage_profile", None) or env.cfg.vd22_stage_profile
        auto_cfg = profile.get("arm_auto_curriculum")
        if not isinstance(auto_cfg, dict) or not auto_cfg.get("levels"):
            raise ValueError("VF3AutoArmCurveCommand requires vf3_stage_profile['arm_auto_curriculum']['levels'].")
        self.arm_level_table = VF3ArmLevelTable(auto_cfg["levels"], device=env.device)
        self.arm_curriculum_levels = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        super().__init__(cfg, env)
        self.metrics["vf3_arm_level"] = torch.zeros(env.num_envs, device=self.device)

    def _resample_command(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if not ids.numel():
            return
        lv = self.arm_curriculum_levels[ids].clamp(0, self.arm_level_table.num_levels - 1)
        rng = torch.rand(len(ids), 4, device=self.device)

        move_prob = self.arm_level_table.move_prob[lv]
        mode = torch.where(rng[:, 0] < move_prob, torch.ones_like(lv), torch.zeros_like(lv))
        if self.diagnostic_mode is not None:
            mode.fill_(int(self.diagnostic_mode))
        self.exercise_mode[ids] = mode

        amp_lo = self.arm_level_table.lat_amp_lo[lv]
        amp_hi = self.arm_level_table.lat_amp_hi[lv]
        self.exercise_amplitude_m[ids] = (amp_lo + (amp_hi - amp_lo) * rng[:, 1]) * torch.where(
            rng[:, 2] < 0.5, -1.0, 1.0
        )
        p_lo, p_hi = self.profile["laterality_period_s"]
        self.exercise_period_s[ids] = p_lo + (p_hi - p_lo) * rng[:, 3]

        VD5StartupCurveCommand._resample_command(self, ids)
        for index, name in enumerate(self.profile["modes"]):
            self.metrics[f"vd22_{name}_fraction"][ids] = (mode == index).float()
        self.metrics["vf3_arm_level"][ids] = lv.to(torch.float32)


class VF3AutoArmLineCommand(VF1SeamLineCommand):
    """Closed-loop PI line command whose bias, clearance, latency, and noise scale per-env level."""

    def __init__(self, cfg, env):
        profile = getattr(env.cfg, "vf3_stage_profile", None) or env.cfg.vd22_stage_profile
        auto_cfg = profile.get("arm_auto_curriculum")
        if not isinstance(auto_cfg, dict) or not auto_cfg.get("levels"):
            raise ValueError("VF3AutoArmLineCommand requires vf3_stage_profile['arm_auto_curriculum']['levels'].")
        self._auto_table = VF3ArmLevelTable(auto_cfg["levels"], device=env.device)
        gates = auto_cfg.get("gates", {})
        self._auto_warmup_s = float(gates.get("warmup_s", 3.0))

        n = env.num_envs
        dev = env.device
        self._auto_steady_count = torch.zeros(n, dtype=torch.long, device=dev)
        self._auto_lat_sum = torch.zeros(n, dtype=torch.float32, device=dev)
        self._auto_z_sum = torch.zeros(n, dtype=torch.float32, device=dev)
        self._auto_incl_sum = torch.zeros(n, dtype=torch.float32, device=dev)
        self._auto_tool_hit = torch.zeros(n, dtype=torch.bool, device=dev)

        self._tool_contact_body_id: int | None = None
        sensors = getattr(env.scene, "sensors", {})
        if "contact_forces" in sensors:
            body_ids, _ = sensors["contact_forces"].find_bodies("ar5_link7")
            if body_ids:
                self._tool_contact_body_id = int(body_ids[0])

        super().__init__(cfg, env)
        if self._fifo_len < self._auto_table.max_fifo_len:
            raise ValueError(
                f"VF3AutoArmLineCommand FIFO length ({self._fifo_len}) is smaller than "
                f"max level latency FIFO ({self._auto_table.max_fifo_len})."
            )
        self._ensure_metric("vf3_arm_level")

    def reset_auto_accumulators(self, ids: torch.Tensor) -> None:
        self._auto_steady_count[ids] = 0
        self._auto_lat_sum[ids] = 0.0
        self._auto_z_sum[ids] = 0.0
        self._auto_incl_sum[ids] = 0.0
        self._auto_tool_hit[ids] = False

    def _current_levels(self, ids: torch.Tensor) -> torch.Tensor:
        base_cmd = self.env.command_manager.get_term("base_velocity")
        return base_cmd.arm_curriculum_levels[ids].clamp(0, self._auto_table.num_levels - 1)

    def _resample_command(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if ids.numel():
            k = len(ids)
            base_cmd = self.env.command_manager.get_term("base_velocity")
            mode = base_cmd.exercise_mode[ids]
            lv = self._current_levels(ids)
            tbl = self._auto_table

            # 1. Per-env horizontal virtual TCP bias scaled by environment level.
            if self.eval_override_bias_b is not None:
                ov = self.eval_override_bias_b.to(device=self.device, dtype=self.tcp_bias_b.dtype)
                self.tcp_bias_b[ids] = ov.expand(k, 3) if ov.ndim == 1 else ov[ids]
            elif self.eval_clean_sensor:
                self.tcp_bias_b[ids] = 0.0
            else:
                u = torch.rand(k, 2, device=self.device) * 2.0 - 1.0
                self.tcp_bias_b[ids, 0] = u[:, 0] * tbl.bias_x_max[lv]
                self.tcp_bias_b[ids, 1] = u[:, 1] * tbl.bias_y_max[lv]
                self.tcp_bias_b[ids, 2] = 0.0

            # 2. Safe per-env working clearance range (>= 5 mm physical lower bound).
            if self.eval_override_clearance_m is not None:
                self.episode_clearance_m[ids] = float(self.eval_override_clearance_m)
            elif self.eval_clean_sensor:
                hold_clr = float(self._vf1_profile["hold_rim_clearance_m"])
                self.episode_clearance_m[ids] = torch.where(mode == 2, 0.005, hold_clr)
            else:
                r = torch.rand(k, device=self.device)
                h_lo, h_hi = tbl.hold_clr_lo[lv], tbl.hold_clr_hi[lv]
                s_lo, s_hi = tbl.seam_clr_lo[lv], tbl.seam_clr_hi[lv]
                hold_c = h_lo + (h_hi - h_lo) * r
                seam_c = s_lo + (s_hi - s_lo) * r
                self.episode_clearance_m[ids] = torch.where(mode == 2, seam_c, hold_c)

            # 3. Per-env sensing latency sampled uniformly within [lat_min[lv], lat_max[lv]].
            if self.eval_clean_sensor:
                self.episode_latency_steps[ids] = 0
            else:
                l_min = tbl.lat_min[lv]
                l_max = tbl.lat_max[lv]
                span = (l_max - l_min + 1).clamp_min(1)
                offset = (torch.rand(k, device=self.device) * span.to(torch.float32)).to(torch.long)
                self.episode_latency_steps[ids] = (l_min + offset).clamp(0, self._fifo_len - 1)

            self._startup_vf1_init[ids] = False
            self._last_sensor_step[ids] = -1
            self.line_error_integral[ids] = 0.0
            self.reset_auto_accumulators(ids)

        VD22ToolCommand._resample_command(self, env_ids)

    def _set_seam_target(self, env_ids):
        VD22ToolCommand._set_seam_target(self, env_ids)
        state = self.compute_true_line_error(env_ids)
        ids = state["ids"]
        lv = self._current_levels(ids)
        tbl = self._auto_table

        self.true_lat_err[ids] = state["signed_lat_err"]
        self.true_z_err[ids] = state["ez_w"]
        self.true_perp_b[ids] = state["e_perp_b"]
        self.true_tangent_xy_b[ids] = state["t_xy_b"]
        self.true_target_pos_w[ids] = state["target_pos_w"]

        comp_target_w = state["target_pos_w"] - state["bias_w"]
        self._vd5_target_pos_w[ids] = comp_target_w
        self.pose_target_pos_w[ids] = comp_target_w
        self.pose_command[ids, :3] = world_position_to_base(
            comp_target_w, state["base_pos_w"], state["base_quat_w"]
        )
        inv_base_q = state["base_quat_w"] * state["base_quat_w"].new_tensor((1.0, -1.0, -1.0, -1.0))
        start_quat_b = quat_mul(inv_base_q, self._startup_quat_w[ids])
        self.pose_command[ids, 3:] = interpolate_quaternion(
            start_quat_b, state["des_quat_b"], state["frac"]
        )

        meas_perp_w, meas_ez_w, meas_tan_w, meas_valid = self._measure_policy_line_w(state)
        steps = self.env.episode_length_buf[ids]
        is_reset = (steps == 0) | (self._last_sensor_step[ids] < 0) | (steps < self._last_sensor_step[ids])

        if self.eval_clean_sensor:
            obs_eval, _, _, _ = pack_closed_loop_line_obs(
                meas_perp_w,
                meas_ez_w,
                meas_tan_w,
                state["base_quat_w"],
                lat_clamp_m=self._lat_clamp_m,
                z_clamp_m=self._z_clamp_m,
                err_scale=self._err_scale,
            )
            accept = meas_valid | is_reset
            self._obs_fifo[ids] = torch.where(accept[:, None, None], obs_eval[:, None, :], self._obs_fifo[ids])
            self._zoh_obs[ids] = torch.where(accept[:, None], obs_eval, self._zoh_obs[ids])
            self._last_sensor_step[ids] = torch.where(accept, steps, self._last_sensor_step[ids])
        else:
            pos_std = tbl.pos_noise_std[lv]
            tan_std = tbl.tan_noise_std[lv]
            perp_noisy = meas_perp_w + torch.randn_like(meas_perp_w) * pos_std.unsqueeze(-1)
            ez_noisy = meas_ez_w + torch.randn_like(meas_ez_w) * pos_std
            dtheta = torch.randn(len(ids), device=self.device) * tan_std
            c, s = torch.cos(dtheta), torch.sin(dtheta)
            tan_noisy = torch.stack(
                (c * meas_tan_w[:, 0] - s * meas_tan_w[:, 1], s * meas_tan_w[:, 0] + c * meas_tan_w[:, 1]),
                dim=-1,
            )
            fresh_obs, _, _, _ = pack_closed_loop_line_obs(
                perp_noisy,
                ez_noisy,
                tan_noisy,
                state["base_quat_w"],
                lat_clamp_m=self._lat_clamp_m,
                z_clamp_m=self._z_clamp_m,
                err_scale=self._err_scale,
            )

            fifo = self._obs_fifo[ids]
            if self._fifo_len > 1:
                shifted = torch.cat((fresh_obs[:, None, :], fifo[:, :-1, :]), dim=1)
            else:
                shifted = fresh_obs[:, None, :]
            fifo_new = torch.where(is_reset[:, None, None], fresh_obs[:, None, :], shifted)
            self._obs_fifo[ids] = fifo_new

            delay_idx = self.episode_latency_steps[ids].clamp(0, self._fifo_len - 1)
            delayed_obs = fifo_new[torch.arange(len(ids), device=self.device), delay_idx]

            stride = tbl.sensor_stride[lv]
            due = is_reset | ((steps - self._last_sensor_step[ids]) >= stride)
            drop_p = tbl.dropout_prob[lv]
            dropped = (torch.rand(len(ids), device=self.device) < drop_p) & (~is_reset)
            accept = (due & (~dropped) & meas_valid) | is_reset
            self._zoh_obs[ids] = torch.where(accept[:, None], delayed_obs, self._zoh_obs[ids])
            self._last_sensor_step[ids] = torch.where(accept, steps, self._last_sensor_step[ids])

        measured_err_h_m = self._zoh_obs[ids, :3] / self._err_scale
        self.line_error_integral[ids] = update_leaky_integral(
            self.line_error_integral[ids],
            measured_err_h_m,
            float(self.env.step_dt),
            decay=self._integral_decay,
            clamp_ms=self._integral_clamp_ms,
            reset_mask=is_reset,
        )
        self.line_error_obs[ids] = torch.cat(
            (self._zoh_obs[ids], self.line_error_integral[ids] * self._integral_obs_scale),
            dim=-1,
        )

        # Accumulate steady-state tracking errors & tool contact for per-env promotion gating.
        # Skip reset calls: during CommandManager.reset(), episode_length_buf still holds the
        # previous episode's final step until ManagerBasedRLEnv._reset_idx zeroes it afterward.
        lat_abs = state["signed_lat_err"].abs()
        z_abs = state["ez_w"].abs()
        q = state["base_quat_w"]
        cos_incl = (1.0 - 2.0 * (q[:, 1].square() + q[:, 2].square())).clamp(-1.0, 1.0)
        incl_rad = torch.acos(cos_incl)

        active = (~is_reset) & (steps > 0)
        time_s = steps.to(torch.float32) * float(self.env.step_dt)
        steady = active & (time_s >= self._auto_warmup_s)
        self._auto_steady_count[ids] += steady.to(torch.long)
        self._auto_lat_sum[ids] += torch.where(steady, lat_abs, torch.zeros_like(lat_abs))
        self._auto_z_sum[ids] += torch.where(steady, z_abs, torch.zeros_like(z_abs))
        self._auto_incl_sum[ids] += torch.where(steady, incl_rad, torch.zeros_like(incl_rad))

        if self._tool_contact_body_id is not None:
            fz = self.env.scene.sensors["contact_forces"].data.net_forces_w[ids, self._tool_contact_body_id, 2]
            self._auto_tool_hit[ids] |= active & (fz > 5.0)

        self._ensure_metric("vf1_lat_err_abs_m")[ids] = lat_abs
        self._ensure_metric("vf1_z_err_abs_m")[ids] = z_abs
        self._ensure_metric("vf1_line_dist_m")[ids] = torch.hypot(lat_abs, z_abs)
        self._ensure_metric("vf1_tcp_x_b_m")[ids] = state["tcp_b"][:, 0]
        self._ensure_metric("vf1_bias_y_abs_m")[ids] = self.tcp_bias_b[ids, 1].abs()
        self._ensure_metric("vf1_clearance_m")[ids] = self.episode_clearance_m[ids]
        self._ensure_metric("vf1_integral_norm_ms")[ids] = torch.linalg.vector_norm(
            self.line_error_integral[ids], dim=-1
        )
        self._ensure_metric("vf3_arm_level")[ids] = lv.to(torch.float32)
