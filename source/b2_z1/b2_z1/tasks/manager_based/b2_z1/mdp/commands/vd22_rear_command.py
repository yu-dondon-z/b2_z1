"""Rear FOV-only replacement for the VD22 seam teacher, simulation only."""
import torch
from ..tcp_frame import quat_apply, quat_apply_inverse
from .vd22_staged_command import VD22ToolCommand
from .vd22_rear_geometry import observe, direct_target


class VD22RearFovCommand(VD22ToolCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._frame_step = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
        self._valid = torch.zeros_like(self._frame_step, dtype=torch.bool)
        self._ground = torch.zeros_like(self._vd5_target_pos_w)
        self._hold = torch.zeros_like(self.pose_command)
        self._ids = torch.arange(self.num_envs, device=self.device)
        self._prefix = torch.linspace(-2., -.02, 100, device=self.device)
        self._stride = round(.04/env.step_dt)
        if self._stride < 1 or abs(self._stride*env.step_dt-.04)>1.e-7:
            raise ValueError("The 25 Hz rear capture period must fit the policy clock")
        self.metrics["rear_direct_support"] = torch.zeros_like(self._ground[:,0])

    def _resample_command(self, env_ids):
        if len(env_ids):
            self._frame_step[env_ids] = -1
            self._valid[env_ids] = False
        super()._resample_command(env_ids)

    def _sample_ground_target(self, env_ids, points_w, base_w):
        ids = self._ids[env_ids]
        step = self.env.episode_length_buf[ids]
        last = self._frame_step[ids]
        fresh = (last < 0) | (step < last) | (step-last >= self._stride)
        k = ids[fresh]
        if k.numel():
            path = points_w[fresh]
            # Scene geometry: the straight lead-in continues behind the reset
            # pose, as on the MuJoCo road. Never extend a *measurement*.
            unit = torch.nn.functional.normalize(path[:,1]-path[:,0], dim=-1)
            path = torch.cat((path[:,:1]+unit[:,None]*self._prefix[None,:,None],path),1)
            pos = base_w[fresh]
            q = self.robot.data.body_quat_w[k,self.base_idx]
            body = quat_apply_inverse(q[:,None], path-pos[:,None])
            points, visible = observe(body)
            ground = self.env.command_manager.get_term("base_velocity")._ground_height_w[k]
            vertical = torch.zeros_like(pos)
            vertical[:,2] = ground-pos[:,2]
            target, ok = direct_target(points, visible, quat_apply_inverse(q,vertical), self.trailing_distance)
            self._ground[k] = pos+quat_apply(q,target)
            self._valid[k] = ok
            self._frame_step[k] = step[fresh]
        return self._ground[ids]

    def _set_seam_target(self, env_ids):
        super()._set_seam_target(env_ids)
        ids = self._ids[env_ids]
        valid = self._valid[ids]
        pose = self.pose_command[ids]
        reset = self.env.episode_length_buf[ids] == 0
        # At reset the inherited startup command equals measured TCP. After
        # loss freeze the last issued base-relative pose, never freshen a frame.
        keep = valid | reset
        self._hold[ids] = torch.where(keep[:,None], pose, self._hold[ids])
        self.pose_command[ids] = self._hold[ids]
        root = self.robot.data.body_state_w[ids,self.base_idx,:7]
        w = root[:,:3]+quat_apply(root[:,3:],self._hold[ids,:3])
        self.pose_target_pos_w[ids] = self._vd5_target_pos_w[ids] = w
        self.env.command_manager.get_term("base_velocity").vel_command_b[ids] *= valid[:,None]
        self.metrics["rear_direct_support"][ids] = valid.float()
