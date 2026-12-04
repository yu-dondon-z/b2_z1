"""Closed-loop point-to-line command generators for VF1 (B2 + ROKAE AR5).

Computes the orthogonal vector from the effective welding gun tip to the lifted local
weld seam line, with:
  - Per-episode virtual TCP bias randomization (forces genuine closed-loop feedback
    rather than memorizing open-loop joint-to-pose mappings).
  - Safe per-episode working clearance randomization (>= 5 mm physical rim margin).
  - Markerless rear RGB-D sensing simulation (25 Hz ZOH, latency FIFO, Gaussian noise,
    and transient frame-dropout hold).
"""
from __future__ import annotations

import math

import torch
from isaaclab.utils.math import quat_from_euler_xyz, yaw_quat

from b2_z1.assets.vf1_contract import (
    INTEGRAL_CLAMP_MS,
    INTEGRAL_DECAY,
    INTEGRAL_OBS_SCALE,
    LINE_ERROR_OBS_DIM,
    LINE_ERROR_OBS_SCALE,
    LINE_LAT_CLAMP_M,
    LINE_Z_CLAMP_M,
)
from ..tcp_frame import quat_apply, quat_apply_inverse, quat_mul, tcp_pose_w
from ..vd10_geometry import cylinder_tip_height_above_plane
from .vd10_safe_seam_command import SAFE_PITCH_RAD, SEAM_PITCH_RAD
from .vd22_rear_geometry import observe
from .vd22_staged_command import VD22ToolCommand
from .vd5_geometry import world_position_to_base
from .vd5_startup_command import interpolate_quaternion, startup_fraction
from .vf1_line_geometry import (
    fit_local_line_from_visible_points,
    pack_closed_loop_line_obs,
    project_point_to_local_polyline_xy,
    project_point_to_straight_exercise_xy,
    update_leaky_integral,
)


class VF1SeamLineCommand(VD22ToolCommand):
    """Closed-loop point-to-line command manager for VF1 staged AMP+PPO training."""

    def __init__(self, cfg, env):
        self._vf1_profile = (
            getattr(env.cfg, "vf4_stage_profile", None)
            or getattr(env.cfg, "vf3_stage_profile", None)
            or env.cfg.vf1_stage_profile
        )
        self._dist_cfg = self._vf1_profile["closed_loop_disturbance"]
        self._obs_cfg = self._vf1_profile["closed_loop_obs"]
        self._err_scale = float(self._obs_cfg.get("err_scale", LINE_ERROR_OBS_SCALE))
        self._lat_clamp_m = float(self._obs_cfg.get("lat_clamp_m", LINE_LAT_CLAMP_M))
        self._z_clamp_m = float(self._obs_cfg.get("z_clamp_m", LINE_Z_CLAMP_M))
        self._integral_decay = float(self._obs_cfg.get("integral_decay", INTEGRAL_DECAY))
        self._integral_clamp_ms = float(self._obs_cfg.get("integral_clamp_ms", INTEGRAL_CLAMP_MS))
        self._integral_obs_scale = float(self._obs_cfg.get("integral_obs_scale", INTEGRAL_OBS_SCALE))
        self._sensor_stride = max(1, int(self._dist_cfg["sensor_stride"]))
        self._lat_min = max(0, int(self._dist_cfg["latency_steps"][0]))
        self._lat_max = max(self._lat_min, int(self._dist_cfg["latency_steps"][1]))
        self._pos_noise_std = float(self._dist_cfg["pos_noise_std_m"])
        self._tan_noise_std = float(self._dist_cfg["tangent_noise_std_rad"])
        self._dropout_prob = float(self._dist_cfg["dropout_prob"])
        self._fifo_len = self._lat_max + 1
        self._core_dim = 5  # [e_perp_h * scale (3), t_xy_h (2)]

        # Diagnostic / evaluation overrides (default off in training).
        self.eval_clean_sensor: bool = False
        self.eval_override_bias_b: torch.Tensor | None = None
        self.eval_override_clearance_m: float | None = None

        # Pre-allocate VF1 tensors before super().__init__ calls _resample_command.
        dev = env.device
        n = env.num_envs
        self.tcp_bias_b = torch.zeros(n, 3, device=dev)
        self.episode_clearance_m = torch.full((n,), 0.035, device=dev)
        self.episode_latency_steps = torch.zeros(n, dtype=torch.long, device=dev)
        self._startup_tcp_eff_z = torch.zeros(n, device=dev)
        self._startup_lat_shift_xy_w = torch.zeros(n, 2, device=dev)
        self._startup_vf1_init = torch.zeros(n, dtype=torch.bool, device=dev)

        self.true_lat_err = torch.zeros(n, device=dev)
        self.true_z_err = torch.zeros(n, device=dev)
        self.true_perp_b = torch.zeros(n, 3, device=dev)
        self.true_tangent_xy_b = torch.zeros(n, 2, device=dev)
        self.true_tangent_xy_b[:, 0] = 1.0
        self.true_target_pos_w = torch.zeros(n, 3, device=dev)

        self.line_error_integral = torch.zeros(n, 3, device=dev)
        self.line_error_obs = torch.zeros(n, LINE_ERROR_OBS_DIM, device=dev)
        self.line_error_obs[:, 3] = 1.0
        self._obs_fifo = torch.zeros(n, self._fifo_len, self._core_dim, device=dev)
        self._obs_fifo[..., 3] = 1.0
        self._zoh_obs = torch.zeros(n, self._core_dim, device=dev)
        self._zoh_obs[:, 3] = 1.0
        self._last_sensor_step = torch.full((n,), -1, dtype=torch.long, device=dev)
        self._ids = torch.arange(n, device=dev, dtype=torch.long)

        super().__init__(cfg, env)

        for key in (
            "vf1_lat_err_abs_m",
            "vf1_z_err_abs_m",
            "vf1_line_dist_m",
            "vf1_tcp_x_b_m",
            "vf1_bias_y_abs_m",
            "vf1_clearance_m",
            "vf1_integral_norm_ms",
        ):
            self.metrics.setdefault(key, torch.zeros(n, device=dev))

    def _ensure_metric(self, key: str) -> torch.Tensor:
        if key not in self.metrics:
            self.metrics[key] = torch.zeros(self.num_envs, device=self.device)
        return self.metrics[key]

    def _resample_command(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if ids.numel():
            k = len(ids)
            base_cmd = self.env.command_manager.get_term("base_velocity")
            mode = base_cmd.exercise_mode[ids]

            # 1. Per-episode horizontal virtual TCP bias (forces true closed-loop feedback).
            bx_max = float(self._dist_cfg["bias_x_max_m"])
            by_max = float(self._dist_cfg["bias_y_max_m"])
            if self.eval_override_bias_b is not None:
                ov = self.eval_override_bias_b.to(device=self.device, dtype=self.tcp_bias_b.dtype)
                self.tcp_bias_b[ids] = ov.expand(k, 3) if ov.ndim == 1 else ov[ids]
            elif self.eval_clean_sensor:
                self.tcp_bias_b[ids] = 0.0
            else:
                u = torch.rand(k, 2, device=self.device) * 2.0 - 1.0
                self.tcp_bias_b[ids, 0] = u[:, 0] * bx_max
                self.tcp_bias_b[ids, 1] = u[:, 1] * by_max
                # Vertical diversity is provided safely via episode_clearance_m (>= 5 mm).
                self.tcp_bias_b[ids, 2] = 0.0

            # 2. Safe per-episode working clearance (>= 5 mm so physical rod never strikes floor).
            if self.eval_override_clearance_m is not None:
                self.episode_clearance_m[ids] = float(self.eval_override_clearance_m)
            elif self.eval_clean_sensor:
                hold_clr = float(self._vf1_profile["hold_rim_clearance_m"])
                self.episode_clearance_m[ids] = torch.where(mode == 2, 0.005, hold_clr)
            else:
                h_lo, h_hi = self._dist_cfg["hold_clearance_range_m"]
                s_lo, s_hi = self._dist_cfg["seam_clearance_range_m"]
                r = torch.rand(k, device=self.device)
                hold_c = h_lo + (h_hi - h_lo) * r
                seam_c = s_lo + (s_hi - s_lo) * r
                self.episode_clearance_m[ids] = torch.where(mode == 2, seam_c, hold_c)

            # 3. Per-episode sensing latency in control steps.
            if self.eval_clean_sensor or self._lat_max == 0:
                self.episode_latency_steps[ids] = 0
            else:
                self.episode_latency_steps[ids] = torch.randint(
                    self._lat_min, self._lat_max + 1, (k,), device=self.device, dtype=torch.long
                )

            self._startup_vf1_init[ids] = False
            self._last_sensor_step[ids] = -1
            self.line_error_integral[ids] = 0.0

        super()._resample_command(env_ids)

    def _ground_truth_projection_w(
        self,
        ids: torch.Tensor,
        tcp_eff_w: torch.Tensor,
        base_pos_w: torch.Tensor,
        base_quat_w: torch.Tensor,
        mode: torch.Tensor,
        time_s: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Ground-truth closest point & unit tangent on the target line for env `ids`."""
        base_cmd = self.env.command_manager.get_term("base_velocity")
        seam_points_w = base_cmd.curve_points_w[ids]

        # Curved ground seam projection (mode == 2).
        c_seam, t_seam, _, _ = project_point_to_local_polyline_xy(
            seam_points_w, tcp_eff_w[:, :2], base_pos_w[:, :2]
        )

        # Straight hold / sinusoidal move line projection (mode != 2).
        amp = base_cmd.exercise_amplitude_m[ids]
        period = base_cmd.exercise_period_s[ids].clamp_min(1.0e-3)
        lat_offset = torch.where(
            mode == 1, amp * torch.sin(2.0 * math.pi * time_s / period), torch.zeros_like(amp)
        )
        c_ex, t_ex, _, _ = project_point_to_straight_exercise_xy(
            tcp_eff_w[:, :2], base_pos_w, yaw_quat(base_quat_w), lat_offset
        )

        is_seam = mode == 2
        closest_xy_w = torch.where(is_seam[:, None], c_seam, c_ex)
        tangent_xy_w = torch.where(is_seam[:, None], t_seam, t_ex)
        return closest_xy_w, tangent_xy_w

    def _measure_policy_line_w(
        self, state: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sensor measurement of (perp_xy_w, ez_w, tangent_xy_w, valid) fed to the actor."""
        valid = torch.ones_like(state["ez_w"], dtype=torch.bool)
        return state["perp_xy_w"], state["ez_w"], state["tangent_xy_w"], valid

    def compute_true_line_error(
        self, env_ids=None
    ) -> dict[str, torch.Tensor]:
        """Evaluate exact current-state ground-truth point-to-line error (zero step lag)."""
        ids = self._ids if env_ids is None else self._ids[env_ids]
        base_cmd = self.env.command_manager.get_term("base_velocity")
        mode = base_cmd.exercise_mode[ids]
        steps = self.env.episode_length_buf[ids]
        time_s = steps * self.env.step_dt

        root = self.robot.data.body_state_w[ids, self.base_idx, :7]
        base_pos_w, base_quat_w = root[:, :3], root[:, 3:7]
        tcp_all_w, _ = tcp_pose_w(self.robot)
        tcp_w = tcp_all_w[ids]
        bias_w = quat_apply(base_quat_w, self.tcp_bias_b[ids])
        tcp_eff_w = tcp_w + bias_w

        closest_xy_w, tangent_xy_w = self._ground_truth_projection_w(
            ids, tcp_eff_w, base_pos_w, base_quat_w, mode, time_s
        )

        # Capture startup anchor on step 0 so t=0 starts with zero abrupt step impulse.
        capture = (steps == 0) | ~self._startup_vf1_init[ids]
        if capture.any():
            cap_ids = ids[capture]
            self._startup_tcp_eff_z[cap_ids] = tcp_eff_w[capture, 2]
            self._startup_lat_shift_xy_w[cap_ids] = tcp_eff_w[capture, :2] - closest_xy_w[capture]
            self._startup_vf1_init[cap_ids] = True

        frac = startup_fraction(steps, self.env.step_dt, self.cfg.vd5_startup_duration_s)
        shifted_closest_xy_w = closest_xy_w + (1.0 - frac).unsqueeze(-1) * self._startup_lat_shift_xy_w[ids]
        left_xy_w = torch.stack((-tangent_xy_w[:, 1], tangent_xy_w[:, 0]), dim=-1)
        signed_lat_err = ((shifted_closest_xy_w - tcp_eff_w[:, :2]) * left_xy_w).sum(dim=-1)
        perp_xy_w = signed_lat_err.unsqueeze(-1) * left_xy_w
        target_xy_w = tcp_eff_w[:, :2] + perp_xy_w

        # Working height along ground normal (flat world Z + cylinder rim extent + clearance).
        pitch = base_pos_w.new_full(
            (len(ids),), SAFE_PITCH_RAD + self._vd5_ground_blend * (SEAM_PITCH_RAD - SAFE_PITCH_RAD)
        )
        des_quat_b = quat_from_euler_xyz(
            torch.zeros_like(pitch), pitch, torch.full_like(pitch, math.pi)
        )
        aim_w = quat_mul(base_quat_w, des_quat_b)
        unit_x = base_pos_w.new_tensor((1.0, 0.0, 0.0)).expand_as(base_pos_w)
        z_work = base_cmd._ground_height_w[ids] + cylinder_tip_height_above_plane(
            quat_apply(aim_w, unit_x), self.episode_clearance_m[ids]
        )
        z_target = torch.lerp(self._startup_tcp_eff_z[ids], z_work, frac)
        ez_w = z_target - tcp_eff_w[:, 2]

        target_pos_w = torch.cat((target_xy_w, z_target.unsqueeze(-1)), dim=-1)
        obs_clean, _, e_perp_h, t_xy_h = pack_closed_loop_line_obs(
            perp_xy_w,
            ez_w,
            tangent_xy_w,
            base_quat_w,
            lat_clamp_m=self._lat_clamp_m,
            z_clamp_m=self._z_clamp_m,
            err_scale=self._err_scale,
        )
        tcp_b = world_position_to_base(tcp_w, base_pos_w, base_quat_w)
        return dict(
            ids=ids,
            mode=mode,
            base_pos_w=base_pos_w,
            base_quat_w=base_quat_w,
            tcp_w=tcp_w,
            tcp_b=tcp_b,
            tcp_eff_w=tcp_eff_w,
            bias_w=bias_w,
            perp_xy_w=perp_xy_w,
            ez_w=ez_w,
            tangent_xy_w=tangent_xy_w,
            signed_lat_err=signed_lat_err,
            target_pos_w=target_pos_w,
            obs_clean=obs_clean,
            e_perp_b=e_perp_h,
            t_xy_b=t_xy_h,
            frac=frac,
            des_quat_b=des_quat_b,
        )

    def _set_seam_target(self, env_ids):
        # Run inherited startup quaternion initialization first, then overwrite position targets
        # with exact bias-consistent closed-loop orthogonal projections.
        super()._set_seam_target(env_ids)
        state = self.compute_true_line_error(env_ids)
        ids = state["ids"]

        # Store ground-truth closed-loop state (for critic & logging).
        self.true_lat_err[ids] = state["signed_lat_err"]
        self.true_z_err[ids] = state["ez_w"]
        self.true_perp_b[ids] = state["e_perp_b"]
        self.true_tangent_xy_b[ids] = state["t_xy_b"]
        self.true_target_pos_w[ids] = state["target_pos_w"]

        # Compensated nominal TCP target = P_perp - bias, so all inherited flange / gun-load
        # regularizers agree 100% with the exact closed-loop equilibrium (e_perp == 0).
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

        # Build sensor-realistic 5D core obs (FOV visibility + noise + latency FIFO + 25 Hz ZOH + dropout),
        # then append 3D bounded leaky integral of the policy-observed error (8D total).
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
            perp_noisy = meas_perp_w
            ez_noisy = meas_ez_w
            tan_noisy = meas_tan_w
            if self._pos_noise_std > 0.0:
                perp_noisy = perp_noisy + torch.randn_like(perp_noisy) * self._pos_noise_std
                ez_noisy = ez_noisy + torch.randn_like(ez_noisy) * self._pos_noise_std
            if self._tan_noise_std > 0.0:
                dtheta = torch.randn(len(ids), device=self.device) * self._tan_noise_std
                c, s = torch.cos(dtheta), torch.sin(dtheta)
                tan_noisy = torch.stack(
                    (c * tan_noisy[:, 0] - s * tan_noisy[:, 1], s * tan_noisy[:, 0] + c * tan_noisy[:, 1]),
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

            # Shift FIFO for continuing envs; flood FIFO with fresh reset sample on reset.
            fifo = self._obs_fifo[ids]
            if self._fifo_len > 1:
                shifted = torch.cat((fresh_obs[:, None, :], fifo[:, :-1, :]), dim=1)
            else:
                shifted = fresh_obs[:, None, :]
            fifo_new = torch.where(is_reset[:, None, None], fresh_obs[:, None, :], shifted)
            self._obs_fifo[ids] = fifo_new

            delay_idx = self.episode_latency_steps[ids].clamp(0, self._fifo_len - 1)
            delayed_obs = fifo_new[torch.arange(len(ids), device=self.device), delay_idx]

            stride = (
                self._sensor_stride[ids]
                if isinstance(self._sensor_stride, torch.Tensor)
                else self._sensor_stride
            )
            due = is_reset | ((steps - self._last_sensor_step[ids]) >= stride)
            if self._dropout_prob > 0.0:
                dropped = (torch.rand(len(ids), device=self.device) < self._dropout_prob) & (~is_reset)
            else:
                dropped = torch.zeros(len(ids), dtype=torch.bool, device=self.device)
            accept = (due & (~dropped) & meas_valid) | is_reset
            self._zoh_obs[ids] = torch.where(accept[:, None], delayed_obs, self._zoh_obs[ids])
            self._last_sensor_step[ids] = torch.where(accept, steps, self._last_sensor_step[ids])

        # Bounded leaky integral update using the exact policy-observed (delayed/ZOH) error in meters.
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

        # Update diagnostic metrics.
        lat_abs = state["signed_lat_err"].abs()
        z_abs = state["ez_w"].abs()
        self._ensure_metric("vf1_lat_err_abs_m")[ids] = lat_abs
        self._ensure_metric("vf1_z_err_abs_m")[ids] = z_abs
        self._ensure_metric("vf1_line_dist_m")[ids] = torch.hypot(lat_abs, z_abs)
        self._ensure_metric("vf1_tcp_x_b_m")[ids] = state["tcp_b"][:, 0]
        self._ensure_metric("vf1_bias_y_abs_m")[ids] = self.tcp_bias_b[ids, 1].abs()
        self._ensure_metric("vf1_clearance_m")[ids] = self.episode_clearance_m[ids]
        self._ensure_metric("vf1_integral_norm_ms")[ids] = torch.linalg.vector_norm(
            self.line_error_integral[ids], dim=-1
        )


class VF1RearFovLineCommand(VF1SeamLineCommand):
    """Stage 4: rewards/critic use ground truth while actor observes rear-D435i visible local line."""

    def __init__(self, cfg, env):
        self._prefix = torch.linspace(-2.0, -0.02, 100, device=env.device)
        super().__init__(cfg, env)
        self._ensure_metric("vf1_rear_line_valid")

    def _measure_policy_line_w(
        self, state: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ids = state["ids"]
        mode = state["mode"]
        base_pos_w = state["base_pos_w"]
        base_quat_w = state["base_quat_w"]
        tcp_eff_w = state["tcp_eff_w"]

        base_cmd = self.env.command_manager.get_term("base_velocity")
        path = base_cmd.curve_points_w[ids]
        unit = torch.nn.functional.normalize(path[:, 1] - path[:, 0], dim=-1)
        full_path = torch.cat((path[:, :1] + unit[:, None] * self._prefix[None, :, None], path), dim=1)
        body_pts = quat_apply_inverse(base_quat_w[:, None], full_path - base_pos_w[:, None])
        obs_pts_b, seen = observe(body_pts)

        query_b = quat_apply_inverse(base_quat_w, tcp_eff_w - base_pos_w)
        c_b, t_b, d_fov, valid_fov = fit_local_line_from_visible_points(obs_pts_b, seen, query_b[:, :2])

        # Apply the same smooth startup horizontal shift during t in [0, 2s].
        c_3d_b = torch.cat((c_b, query_b[:, 2:3]), dim=-1)
        c_w_xy = (base_pos_w + quat_apply(base_quat_w, c_3d_b))[:, :2]
        shifted_c_w_xy = c_w_xy + (1.0 - state["frac"]).unsqueeze(-1) * self._startup_lat_shift_xy_w[ids]
        t_3d_b = torch.cat((t_b, torch.zeros_like(t_b[:, :1])), dim=-1)
        t_w_xy = quat_apply(base_quat_w, t_3d_b)[:, :2]
        t_w_xy = t_w_xy / torch.linalg.vector_norm(t_w_xy, dim=-1, keepdim=True).clamp_min(1.0e-8)
        left_w_xy = torch.stack((-t_w_xy[:, 1], t_w_xy[:, 0]), dim=-1)
        d_shifted = ((shifted_c_w_xy - tcp_eff_w[:, :2]) * left_w_xy).sum(dim=-1)
        p_w_xy = d_shifted.unsqueeze(-1) * left_w_xy

        is_seam = mode == 2
        use_fov = is_seam & valid_fov
        perp_xy_w = torch.where(use_fov[:, None], p_w_xy, state["perp_xy_w"])
        tan_xy_w = torch.where(use_fov[:, None], t_w_xy, state["tangent_xy_w"])
        valid = torch.where(is_seam, valid_fov, torch.ones_like(valid_fov))
        self._ensure_metric("vf1_rear_line_valid")[ids] = valid.float()
        return perp_xy_w, state["ez_w"], tan_xy_w, valid
