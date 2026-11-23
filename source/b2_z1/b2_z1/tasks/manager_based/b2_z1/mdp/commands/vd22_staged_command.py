"""Whole-body exercises before full seam tracking, with the original startup."""
import torch
from isaaclab.utils.math import yaw_quat

from ...b2_z1_vd13_env_cfg import VD13SafeSeamCommand
from ..tcp_frame import quat_apply, quat_mul
from ..vd10_geometry import cylinder_tip_height_above_plane
from .vd5_geometry import world_position_to_base
from .vd5_startup_command import VD5StartupCurveCommand
from .vd22_geometry import episode_modes, exercise_positions_b_xy


class VD22CurveCommand(VD5StartupCurveCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.profile = env.cfg.vd22_stage_profile
        self.exercise_mode = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.exercise_amplitude_m = torch.zeros(self.num_envs, device=self.device)
        self.exercise_period_s = torch.ones_like(self.exercise_amplitude_m)
        self.diagnostic_mode = None
        for mode in self.profile["modes"]:
            self.metrics[f"vd22_{mode}_fraction"] = torch.zeros_like(self.exercise_amplitude_m)

    def _resample_command(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if not ids.numel():
            return
        # A single per-episode draw is shared by the front path and TCP command.
        rng = torch.rand(len(ids), 4, device=self.device)
        mode = episode_modes(rng[:, 0], self.profile["probabilities"])
        if self.diagnostic_mode is not None:
            mode.fill_(self.diagnostic_mode)
        self.exercise_mode[ids] = mode
        low, high = self.profile["laterality_amplitude_m"]
        self.exercise_amplitude_m[ids] = (low + (high - low) * rng[:, 1]) * torch.where(rng[:, 2] < .5, -1., 1.)
        low, high = self.profile["laterality_period_s"]
        self.exercise_period_s[ids] = low + (high - low) * rng[:, 3]
        super()._resample_command(ids)
        # The original geometry already generates only straight lines in stages
        # 1/2. The tracking stage retains straight paths for rehearsal episodes.
        if self.profile["stage"] == "track":
            straight = ids[mode != 2]
            if straight.numel():
                pos = self.robot.data.body_pos_w[straight, self.base_idx]
                yaw = yaw_quat(self.robot.data.body_quat_w[straight, self.base_idx])
                forward = quat_apply(yaw, pos.new_tensor((1., 0., 0.)).expand_as(pos))
                dist = self.curve_path_length[straight, None, None] * self._samples
                points = pos[:, None, :] + dist * forward[:, None, :]
                points[..., 2] = self._ground_height_w[straight, None]
                self.curve_points_w[straight] = points
                self.curve_turn_angles[straight] = 0.
                self.curve_turn_angle[straight] = 0.
                self.curve_turn_count[straight] = 0
                self.metrics["turn_angle"][straight] = 0.
                self.metrics["turn_count"][straight] = 0.
                self._update_command(straight)
        for index, name in enumerate(self.profile["modes"]):
            self.metrics[f"vd22_{name}_fraction"][ids] = (mode == index).float()


class VD22ToolCommand(VD13SafeSeamCommand):
    def _set_seam_target(self, env_ids):
        super()._set_seam_target(env_ids)
        base = self.env.command_manager.get_term("base_velocity")
        mode = base.exercise_mode[env_ids]
        time_s = self.env.episode_length_buf[env_ids] * self.env.step_dt
        root = self.robot.data.body_state_w[env_ids, self.base_idx, :7]
        pos_w, quat_w = root[:, :3], root[:, 3:7]
        offset = exercise_positions_b_xy(mode, time_s, base.exercise_amplitude_m[env_ids],
                                         base.exercise_period_s[env_ids], self.trailing_distance)
        candidate = pos_w + quat_apply(yaw_quat(quat_w), offset)
        aim_w = quat_mul(quat_w, self.pose_target[env_ids, 3:])
        forward = candidate.new_tensor((1., 0., 0.)).expand_as(candidate)
        candidate[:, 2] = base._ground_height_w[env_ids] + cylinder_tip_height_above_plane(
            quat_apply(aim_w, forward), base.profile["hold_rim_clearance_m"])
        start = self._startup_pos_w[env_ids]
        frac = self.metrics["startup_fraction"][env_ids, None]
        exercise_w = torch.lerp(start, candidate, frac)
        final_w = torch.where((mode != 2)[:, None], exercise_w, self._vd5_target_pos_w[env_ids])
        self._vd5_target_pos_w[env_ids] = final_w
        self.pose_target_pos_w[env_ids] = final_w
        self.pose_command[env_ids, :3] = world_position_to_base(final_w, pos_w, quat_w)
