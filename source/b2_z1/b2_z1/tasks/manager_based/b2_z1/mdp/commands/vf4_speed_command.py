"""Multi-rate constant-speed curve & onboard-error-aware TCP velocity commands for VF4.

Models real deployed sensing faithfully:
  - Camera frame refresh runs asynchronously at 10-25 Hz (random per-env stride 2..5 policy
    steps -> 1 image corresponds to multiple policy steps) with 40-120 ms delay, 4% dropout,
    and per-frame visual registration jitter (+/-3.5 mm held across the 2..5 steps).
  - Motion-compensated line error e_perp_h responds at 50 Hz (0..40 ms residual lag matching
    MotionCompensatedVisualController with 200 Hz leg/IMU odometry + arm encoders), while
    seam tangent t_xy_h is explicitly delayed by 40-120 ms and held across 2..5 policy steps.
  - Onboard tangential TCP speed observation (e_v_tan, I_v_tan, x_stroke_rel) runs at full
    50 Hz every step, explicitly corrupting the base leg-odom component with 12 Hz LPF lag,
    foot-slip scale error (0.92..1.06), persistent drift (+/-0.025 m/s), white jitter, and
    rare touchdown spikes, then projecting onto the ZOH-held asynchronous camera tangent.
  - Rewards and asymmetric critic use exact ground-truth post-physics TCP tangential speed.
"""
from __future__ import annotations

import torch
from isaaclab.utils.math import yaw_quat

from b2_z1.assets.vf4_contract import (
    CRUISE_SPEED_SCALE_RANGE,
    ONBOARD_VEL_ERROR_MODEL,
    SPEED_ERR_CLAMP_MPS,
    SPEED_ERR_OBS_SCALE,
    SPEED_INTEGRAL_CLAMP_MS,
    SPEED_INTEGRAL_DECAY,
    SPEED_INTEGRAL_OBS_SCALE,
    STROKE_CENTER_X_M,
    STROKE_HALF_SPAN_M,
    STROKE_OBS_CLAMP,
    VF4_PRIV_SPEED_DIM,
    VF4_SPEED_OBS_DIM,
)
from ..tcp_frame import link_origin_velocity_w, quat_apply_inverse, tcp_velocity_w
from .vf1_line_command import VF1SeamLineCommand
from .vf3_track_stop_command import VF3TrackStopCurveCommand


class VF4SpeedCurveCommand(VF3TrackStopCurveCommand):
    """TrackStop curve command with per-episode cruise speed randomization [0.12, 0.28] m/s."""

    def __init__(self, cfg, env):
        profile = getattr(env.cfg, "vf4_stage_profile", None) or env.cfg.vd22_stage_profile
        lo, hi = profile.get("cruise_speed_scale_range", CRUISE_SPEED_SCALE_RANGE)
        self._cruise_scale_lo = float(lo)
        self._cruise_scale_hi = float(hi)
        self.episode_speed_scale = torch.ones(env.num_envs, dtype=torch.float32, device=env.device)
        super().__init__(cfg, env)
        self.metrics["vf4_target_speed_mps"] = torch.zeros(env.num_envs, device=env.device)

    def _resample_command(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if not ids.numel():
            return
        ov = self.eval_stop_override
        if ov is not None:
            scale = float(ov.get("cruise_speed_scale", 1.0))
            self.episode_speed_scale[ids] = scale
        else:
            r = torch.rand(len(ids), device=self.device)
            self.episode_speed_scale[ids] = self._cruise_scale_lo + (
                self._cruise_scale_hi - self._cruise_scale_lo
            ) * r
        super()._resample_command(ids)

    def _update_command(self, env_ids=None):
        super()._update_command(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        scale = self.episode_speed_scale[ids]
        self.vel_command_b[ids, 0] *= scale
        self.vel_command_b[ids, 2] = (self.vel_command_b[ids, 2] * scale).clamp(*self.cfg.ranges.ang_vel_z)
        if "vf4_target_speed_mps" in self.metrics:
            self.metrics["vf4_target_speed_mps"][ids] = torch.linalg.vector_norm(
                self.vel_command_b[ids, :2], dim=-1
            )


class VF4SpeedLineCommand(VF1SeamLineCommand):
    """Multi-rate camera line command + 50 Hz onboard-error-aware TCP tangential speed feedback."""

    def __init__(self, cfg, env):
        profile = getattr(env.cfg, "vf4_stage_profile", None) or env.cfg.vd22_stage_profile
        err_cfg = profile.get("onboard_vel_error_model", ONBOARD_VEL_ERROR_MODEL)
        obs_cfg = profile["closed_loop_obs"]

        self._v_err_clamp = float(obs_cfg.get("speed_err_clamp_mps", SPEED_ERR_CLAMP_MPS))
        self._v_err_scale = float(obs_cfg.get("speed_err_obs_scale", SPEED_ERR_OBS_SCALE))
        self._v_int_decay = float(obs_cfg.get("speed_integral_decay", SPEED_INTEGRAL_DECAY))
        self._v_int_clamp = float(obs_cfg.get("speed_integral_clamp_ms", SPEED_INTEGRAL_CLAMP_MS))
        self._v_int_scale = float(obs_cfg.get("speed_integral_obs_scale", SPEED_INTEGRAL_OBS_SCALE))
        self._stroke_center = float(obs_cfg.get("stroke_center_x_m", STROKE_CENTER_X_M))
        self._stroke_half = float(obs_cfg.get("stroke_half_span_m", STROKE_HALF_SPAN_M))
        self._stroke_clamp = float(obs_cfg.get("stroke_obs_clamp", STROKE_OBS_CLAMP))

        self._base_lpf_alpha = float(err_cfg["base_lpf_alpha"])
        self._slip_lo, self._slip_hi = float(err_cfg["base_slip_scale_range"][0]), float(err_cfg["base_slip_scale_range"][1])
        self._bias_max = float(err_cfg["base_bias_max_mps"])
        self._base_noise_std = float(err_cfg["base_noise_std_mps"])
        self._spike_prob = float(err_cfg["base_spike_prob"])
        self._spike_max = float(err_cfg["base_spike_max_mps"])
        self._arm_noise_std = float(err_cfg["arm_enc_noise_std_mps"])

        self._cam_stride_lo = max(1, int(err_cfg["camera_stride_range"][0]))
        self._cam_stride_hi = max(self._cam_stride_lo, int(err_cfg["camera_stride_range"][1]))
        self._cam_lat_lo = max(0, int(err_cfg["camera_latency_range"][0]))
        self._cam_lat_hi = max(self._cam_lat_lo, int(err_cfg["camera_latency_range"][1]))
        self._comp_lat_lo = max(0, int(err_cfg["comp_line_latency_range"][0]))
        self._comp_lat_hi = max(self._comp_lat_lo, int(err_cfg["comp_line_latency_range"][1]))
        self._cam_pos_noise = float(err_cfg["camera_pos_noise_std_m"])
        self._cam_tan_noise = float(err_cfg["camera_tan_noise_std_rad"])
        self._cam_dropout = float(err_cfg["camera_dropout_prob"])

        # Optional deterministic override for onboard estimator stress tests.
        self.eval_override_slip_scale: float | None = None
        self.eval_override_vel_bias_mps: float | None = None

        n = env.num_envs
        dev = env.device
        # Async camera ZOH state (1 image = 2..5 policy steps, 40-120 ms delay) for tangent + frame jitter.
        self.episode_camera_stride = torch.full((n,), self._cam_stride_lo, dtype=torch.long, device=dev)
        self.episode_cam_latency = torch.full((n,), self._cam_lat_lo, dtype=torch.long, device=dev)
        self._cam_fifo_len = self._cam_lat_hi + 1
        self._cam_tan_fifo = torch.zeros(n, self._cam_fifo_len, 2, device=dev)
        self._cam_tan_fifo[..., 0] = 1.0
        self._cam_tan_zoh = torch.zeros(n, 2, device=dev)
        self._cam_tan_zoh[:, 0] = 1.0
        self._cam_jitter_zoh = torch.zeros(n, 3, device=dev)
        self._cam_last_frame_step = torch.full((n,), -1, dtype=torch.long, device=dev)

        # Onboard velocity estimator state (updated at full 50 Hz).
        self.episode_slip_scale = torch.ones(n, device=dev)
        self.episode_vel_bias_xy = torch.zeros(n, 2, device=dev)
        self._base_vel_lpf_h = torch.zeros(n, 3, device=dev)
        self.speed_error_integral = torch.zeros(n, device=dev)
        self.vf4_speed_obs = torch.zeros(n, VF4_SPEED_OBS_DIM, device=dev)
        self.vf4_priv_speed_state = torch.zeros(n, VF4_PRIV_SPEED_DIM, device=dev)

        # Separate step trackers: _last_obs_step for _set_seam_target, _prev_v_step for reward accel!
        self._last_obs_step = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.true_tangent_xy_w = torch.zeros(n, 2, device=dev)
        self.true_tangent_xy_w[:, 0] = 1.0
        self.true_v_tcp_tan = torch.zeros(n, device=dev)
        self.est_v_tcp_tan = torch.zeros(n, device=dev)
        self._prev_v_tcp_tan = torch.zeros(n, device=dev)
        self._prev_v_step = torch.full((n,), -1, dtype=torch.long, device=dev)
        self._cached_accel_step = torch.full((n,), -1, dtype=torch.long, device=dev)
        self._cached_accel = torch.zeros(n, device=dev)

        super().__init__(cfg, env)

        # Keep e_perp_h at 50 Hz motion-compensated rate with 0..2 step residual lag,
        # while camera frame jitter and tangent t_xy_h run at explicit 10-25 Hz (2..5 step ZOH + 40-120 ms lag).
        self._sensor_stride = 1
        self._lat_min = self._comp_lat_lo
        self._lat_max = self._comp_lat_hi
        self._pos_noise_std = 0.0015  # 1.5 mm high-rate leg/IMU propagation noise
        self._tan_noise_std = 0.0
        self._dropout_prob = 0.0
        self._fifo_len = self._lat_max + 1
        self._obs_fifo = torch.zeros(n, self._fifo_len, self._core_dim, device=dev)
        self._obs_fifo[..., 3] = 1.0

        for key in (
            "vf4_v_tcp_tan_true_mps",
            "vf4_v_tcp_tan_err_abs_mps",
            "vf4_v_est_err_abs_mps",
            "vf4_a_tcp_tan_abs_mps2",
            "vf4_v_integral_abs_ms",
            "vf4_cam_stride",
        ):
            self.metrics.setdefault(key, torch.zeros(n, device=dev))

    def _resample_command(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if ids.numel():
            k = len(ids)
            if self.eval_clean_sensor:
                self.episode_camera_stride[ids] = 1
                self.episode_cam_latency[ids] = 0
                self.episode_slip_scale[ids] = (
                    1.0 if self.eval_override_slip_scale is None else float(self.eval_override_slip_scale)
                )
                self.episode_vel_bias_xy[ids] = 0.0
                if self.eval_override_vel_bias_mps is not None:
                    self.episode_vel_bias_xy[ids, 0] = float(self.eval_override_vel_bias_mps)
            else:
                self.episode_camera_stride[ids] = torch.randint(
                    self._cam_stride_lo, self._cam_stride_hi + 1, (k,), device=self.device, dtype=torch.long
                )
                self.episode_cam_latency[ids] = torch.randint(
                    self._cam_lat_lo, self._cam_lat_hi + 1, (k,), device=self.device, dtype=torch.long
                )
                r = torch.rand(k, 3, device=self.device)
                self.episode_slip_scale[ids] = self._slip_lo + (self._slip_hi - self._slip_lo) * r[:, 0]
                self.episode_vel_bias_xy[ids] = (r[:, 1:3] * 2.0 - 1.0) * self._bias_max
            self._cam_last_frame_step[ids] = -1
            self._cam_jitter_zoh[ids] = 0.0
            self._base_vel_lpf_h[ids] = 0.0
            self.speed_error_integral[ids] = 0.0
            self._last_obs_step[ids] = -1
            self._prev_v_tcp_tan[ids] = 0.0
            self._prev_v_step[ids] = -1
            self._cached_accel_step[ids] = -1
            self._cached_accel[ids] = 0.0
        super()._resample_command(env_ids)
        if ids.numel() and not self.eval_clean_sensor:
            self.episode_latency_steps[ids] = torch.randint(
                self._comp_lat_lo, self._comp_lat_hi + 1, (len(ids),), device=self.device, dtype=torch.long
            )

    def _set_seam_target(self, env_ids):
        super()._set_seam_target(env_ids)
        ids = self._ids if env_ids is None else self._ids[env_ids]
        state = self.compute_true_line_error(env_ids)
        base_cmd = self.env.command_manager.get_term("base_velocity")
        steps = self.env.episode_length_buf[ids]
        dt = float(self.env.step_dt)
        is_reset = (steps == 0) | (self._last_obs_step[ids] < 0) | (steps < self._last_obs_step[ids])
        is_new_step = is_reset | (steps > self._last_obs_step[ids])
        self._last_obs_step[ids] = steps

        tan_w = state["tangent_xy_w"]
        self.true_tangent_xy_w[ids] = tan_w
        tan_h_true = state["t_xy_b"]

        # 1. Asynchronous 10-25 Hz camera simulation (1 image = 2..5 policy steps, 40-120 ms delay):
        #    updates held seam tangent t_xy_h and per-frame visual registration jitter (+/-3.5 mm).
        if self.eval_clean_sensor:
            self._cam_tan_zoh[ids] = tan_h_true
            self._cam_jitter_zoh[ids] = 0.0
            self._cam_last_frame_step[ids] = steps
        else:
            dtheta = torch.randn(len(ids), device=self.device) * self._cam_tan_noise
            c_th, s_th = torch.cos(dtheta), torch.sin(dtheta)
            tan_h_noisy = torch.stack(
                (c_th * tan_h_true[:, 0] - s_th * tan_h_true[:, 1], s_th * tan_h_true[:, 0] + c_th * tan_h_true[:, 1]),
                dim=-1,
            )
            fifo = self._cam_tan_fifo[ids]
            shifted = (
                torch.cat((tan_h_noisy[:, None, :], fifo[:, :-1, :]), dim=1)
                if self._cam_fifo_len > 1
                else tan_h_noisy[:, None, :]
            )
            fifo_new = torch.where(is_reset[:, None, None], tan_h_noisy[:, None, :], shifted)
            fifo_new = torch.where(is_new_step[:, None, None], fifo_new, fifo)
            self._cam_tan_fifo[ids] = fifo_new

            delay_idx = self.episode_cam_latency[ids].clamp(0, self._cam_fifo_len - 1)
            delayed_tan = fifo_new[torch.arange(len(ids), device=self.device), delay_idx]

            cam_due = is_reset | ((steps - self._cam_last_frame_step[ids]) >= self.episode_camera_stride[ids])
            dropped = (torch.rand(len(ids), device=self.device) < self._cam_dropout) & (~is_reset)
            cam_accept = (cam_due & (~dropped)) | is_reset
            self._cam_tan_zoh[ids] = torch.where(cam_accept[:, None], delayed_tan, self._cam_tan_zoh[ids])
            new_jitter = torch.randn(len(ids), 3, device=self.device) * self._cam_pos_noise
            new_jitter = torch.where(is_reset[:, None], torch.zeros_like(new_jitter), new_jitter)
            self._cam_jitter_zoh[ids] = torch.where(cam_accept[:, None], new_jitter, self._cam_jitter_zoh[ids])
            self._cam_last_frame_step[ids] = torch.where(cam_accept, steps, self._cam_last_frame_step[ids])

            # Inject the ZOH-held 10-25 Hz camera tangent and per-frame visual offset into line_error_obs!
            self.line_error_obs[ids, 3:5] = self._cam_tan_zoh[ids]
            # Add bounded per-frame registration jitter onto e_perp_h (scaled by _err_scale).
            err_xy = (
                self.line_error_obs[ids, :2] + self._cam_jitter_zoh[ids, :2] * self._err_scale
            ).clamp(-self._lat_clamp_m * self._err_scale, self._lat_clamp_m * self._err_scale)
            err_z = (
                self.line_error_obs[ids, 2] + self._cam_jitter_zoh[ids, 2] * self._err_scale
            ).clamp(-self._z_clamp_m * self._err_scale, self._z_clamp_m * self._err_scale)
            self.line_error_obs[ids, :2] = err_xy
            self.line_error_obs[ids, 2] = err_z

        # 2. Exact post-physics true velocities (world frame).
        v_tcp_w_all, _ = tcp_velocity_w(self.robot)
        v_base_w_all, _ = link_origin_velocity_w(self.robot, self.base_idx)
        v_tcp_w = v_tcp_w_all[ids]
        v_base_w = v_base_w_all[ids]
        v_armrot_w = v_tcp_w - v_base_w

        v_tcp_tan_true = (v_tcp_w[:, :2] * tan_w).sum(dim=-1)
        self.true_v_tcp_tan[ids] = v_tcp_tan_true

        # Rotate true base & arm+gyro velocities into gravity-aligned horizontal frame H.
        yaw_q = yaw_quat(state["base_quat_w"])
        v_base_h = quat_apply_inverse(yaw_q, v_base_w)
        v_armrot_h = quat_apply_inverse(yaw_q, v_armrot_w)

        # 3. 50 Hz onboard velocity estimator with explicit foot-slip, drift, LPF lag, and touchdown spikes.
        alpha = self._base_lpf_alpha
        if self.eval_clean_sensor and self.eval_override_slip_scale is None and self.eval_override_vel_bias_mps is None:
            v_base_est_xy = v_base_h[:, :2]
            v_armrot_est_xy = v_armrot_h[:, :2]
            self._base_vel_lpf_h[ids] = v_base_h
        else:
            lpf_next = (1.0 - alpha) * self._base_vel_lpf_h[ids] + alpha * v_base_h
            lpf_next = torch.where(is_reset[:, None], v_base_h, lpf_next)
            lpf_next = torch.where(is_new_step[:, None], lpf_next, self._base_vel_lpf_h[ids])
            self._base_vel_lpf_h[ids] = lpf_next

            v_base_est_xy = self.episode_slip_scale[ids, None] * lpf_next[:, :2] + self.episode_vel_bias_xy[ids]
            v_armrot_est_xy = v_armrot_h[:, :2]
            if not self.eval_clean_sensor:
                if self._base_noise_std > 0.0:
                    v_base_est_xy = v_base_est_xy + torch.randn_like(v_base_est_xy) * self._base_noise_std
                if self._spike_prob > 0.0 and self._spike_max > 0.0:
                    sp_mask = (torch.rand(len(ids), device=self.device) < self._spike_prob) & (~is_reset)
                    sp_val = (torch.rand(len(ids), 2, device=self.device) * 2.0 - 1.0) * self._spike_max
                    v_base_est_xy = v_base_est_xy + sp_mask[:, None].to(v_base_est_xy.dtype) * sp_val
                if self._arm_noise_std > 0.0:
                    v_armrot_est_xy = v_armrot_est_xy + torch.randn_like(v_armrot_est_xy) * self._arm_noise_std

        # Project 50 Hz onboard velocity estimate onto the ASYNCHRONOUS ZOH-held camera tangent t_xy_h!
        t_xy_h_obs = self._cam_tan_zoh[ids]
        t_norm = torch.linalg.vector_norm(t_xy_h_obs, dim=-1, keepdim=True).clamp_min(1.0e-6)
        t_xy_h_unit = t_xy_h_obs / t_norm
        v_tcp_tan_est = ((v_base_est_xy + v_armrot_est_xy) * t_xy_h_unit).sum(dim=-1)
        self.est_v_tcp_tan[ids] = v_tcp_tan_est

        v_target = torch.linalg.vector_norm(base_cmd.vel_command_b[ids, :2], dim=-1)
        e_v_clamped = (v_target - v_tcp_tan_est).clamp(-self._v_err_clamp, self._v_err_clamp)
        new_int = (self._v_int_decay * self.speed_error_integral[ids] + dt * e_v_clamped).clamp(
            -self._v_int_clamp, self._v_int_clamp
        )
        new_int = torch.where(is_reset, torch.zeros_like(new_int), new_int)
        self.speed_error_integral[ids] = torch.where(is_new_step, new_int, self.speed_error_integral[ids])

        # Normalized longitudinal stroke position from clean encoder FK (bias-free, real-sensor exact).
        x_stroke_rel = ((state["tcp_b"][:, 0] - self._stroke_center) / self._stroke_half).clamp(
            -self._stroke_clamp, self._stroke_clamp
        )
        self.vf4_speed_obs[ids] = torch.stack(
            (
                e_v_clamped * self._v_err_scale,
                self.speed_error_integral[ids] * self._v_int_scale,
                x_stroke_rel,
            ),
            dim=-1,
        )
        self.vf4_priv_speed_state[ids] = torch.stack(
            (v_tcp_tan_true, v_tcp_tan_est - v_tcp_tan_true), dim=-1
        )

        # Log diagnostics.
        self._ensure_metric("vf4_v_tcp_tan_true_mps")[ids] = v_tcp_tan_true
        self._ensure_metric("vf4_v_tcp_tan_err_abs_mps")[ids] = (v_tcp_tan_true - v_target).abs()
        self._ensure_metric("vf4_v_est_err_abs_mps")[ids] = (v_tcp_tan_est - v_tcp_tan_true).abs()
        self._ensure_metric("vf4_v_integral_abs_ms")[ids] = self.speed_error_integral[ids].abs()
        self._ensure_metric("vf4_cam_stride")[ids] = self.episode_camera_stride[ids].to(torch.float32)

    def compute_true_speed_state(self, env_ids=None) -> dict[str, torch.Tensor]:
        """Evaluate exact current-state ground-truth tangential TCP speed & accel (zero step lag)."""
        ids = self._ids if env_ids is None else self._ids[env_ids]
        state = self.compute_true_line_error(env_ids)
        base_cmd = self.env.command_manager.get_term("base_velocity")
        v_target = torch.linalg.vector_norm(base_cmd.vel_command_b[ids, :2], dim=-1)

        v_tcp_w_all, _ = tcp_velocity_w(self.robot)
        v_tcp_tan_true = (v_tcp_w_all[ids, :2] * state["tangent_xy_w"]).sum(dim=-1)

        steps = self.env.episode_length_buf[ids]
        dt = float(self.env.step_dt)
        same_step = steps == self._cached_accel_step[ids]
        is_first = (steps <= 1) | (self._prev_v_step[ids] < 0) | (steps < self._prev_v_step[ids])
        dt_steps = (steps - self._prev_v_step[ids]).clamp_min(1).to(torch.float32) * dt
        fresh_accel = torch.where(
            is_first,
            torch.zeros_like(v_tcp_tan_true),
            (v_tcp_tan_true - self._prev_v_tcp_tan[ids]) / dt_steps,
        )
        accel = torch.where(same_step, self._cached_accel[ids], fresh_accel)

        need_update = ~same_step
        if need_update.any():
            upd_ids = ids[need_update]
            self._cached_accel[upd_ids] = accel[need_update]
            self._cached_accel_step[upd_ids] = steps[need_update]
            self._prev_v_tcp_tan[upd_ids] = v_tcp_tan_true[need_update]
            self._prev_v_step[upd_ids] = steps[need_update]
            self._ensure_metric("vf4_a_tcp_tan_abs_mps2")[upd_ids] = accel[need_update].abs()

        return dict(
            ids=ids,
            v_tcp_tan_true=v_tcp_tan_true,
            v_target=v_target,
            a_tcp_tan_true=accel,
            tcp_x_b=state["tcp_b"][:, 0],
        )
