"""Left/right policy consistency for VE1's B2 + seven-axis ROKAE AR5 right arm.

Soft mirror-consistency constraint on the twelve B2 leg outputs while reflecting
all 73 policy observations (3+7+3+3 + 3*19) and 19 actions in PhysX articulation order.
Only torch is required so symmetry can be unit-tested without starting Isaac Sim.
"""
from __future__ import annotations

import torch

from .tcp_frame import VE1_TCP_POS_IN_LINK7, VE1_TCP_QUAT_IN_LINK7, quat_apply, quat_mul

# Actual PhysX articulation order for b2_ar5_ve1.urdf (12 B2 legs + 7 AR5 arm joints).
JOINT_NAMES = (
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
    "joint1",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "joint2",
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
    "joint3", "joint4", "joint5", "joint6", "joint7",
)
LEG_ACTION_INDICES = (0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13)
# Swap FL<->FR and RL<->RR for hip/thigh/calf; arm joints stay at their own indices.
_JOINT_PERMUTATION = (1, 0, 3, 2, 4, 6, 5, 8, 7, 9, 11, 10, 13, 12, 14, 15, 16, 17, 18)
# Reflection across XZ sagittal plane (y -> -y):
# - X-axis joints (hip, joint7): sign -1
# - Y-axis joints (thigh, calf, joint2, joint4, joint6): sign +1
# - Z-axis joints (joint1, joint3, joint5): sign -1
_JOINT_SIGNS = (-1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, 1, -1, 1, -1)
_POLICY_TERMS = (
    "velocity_commands", "target_commands", "base_ang_vel", "projected_gravity",
    "joint_pos_rel", "joint_vel_rel", "actions",
)
_POLICY_DIMS = ((3,), (7,), (3,), (3,), (19,), (19,), (19,))


def mirror_joints(values: torch.Tensor) -> torch.Tensor:
    """Swap corresponding legs and reflect joint axes (including 7-DOF AR5)."""
    if values.shape[-1] != 19:
        raise ValueError("VE1 joint/action mirror requires 19 values.")
    return values[..., list(_JOINT_PERMUTATION)] * values.new_tensor(_JOINT_SIGNS)


def mirror_tcp_pose(
    position: torch.Tensor,
    quaternion: torch.Tensor,
    *,
    tcp_pos=VE1_TCP_POS_IN_LINK7,
    tcp_quat=VE1_TCP_QUAT_IN_LINK7,
):
    """Reflect ar5_link7 across XZ, then reapply the fixed link7->TCP offset."""
    if position.shape[-1] != 3 or quaternion.shape[-1] != 4:
        raise ValueError("TCP mirror requires XYZ and a wxyz quaternion.")
    rotation = quaternion.new_tensor(tcp_quat).expand_as(quaternion)
    conjugate = quaternion.new_tensor((1, -1, -1, -1))
    flange_q = quat_mul(quaternion, rotation * conjugate)
    offset = position.new_tensor(tcp_pos).expand_as(position)
    flange_p = position - quat_apply(flange_q, offset)
    mirrored_flange_q = flange_q * quaternion.new_tensor((1, -1, 1, -1))
    mirrored_q = quat_mul(mirrored_flange_q, rotation)
    mirrored_q = torch.where(
        (mirrored_q * quaternion).sum(dim=-1, keepdim=True) < 0, -mirrored_q, mirrored_q
    )
    mirrored_p = flange_p * position.new_tensor((1, -1, 1)) + quat_apply(mirrored_flange_q, offset)
    return mirrored_p, mirrored_q


def _validate_environment(env) -> None:
    """Verify 19-DOF joint order, 73-D policy layout, and mirror-symmetric defaults once."""
    if env is None:
        return
    unwrapped = env.unwrapped
    if getattr(unwrapped, "_ve1_leg_symmetry_validated", False):
        return
    robot = unwrapped.scene["robot"]
    if not str(robot.cfg.spawn.asset_path).endswith("b2_ar5_ve1.urdf"):
        raise ValueError("VE1 symmetry requires the b2_ar5_ve1.urdf asset.")
    if tuple(robot.joint_names) != JOINT_NAMES:
        raise ValueError(f"VE1 symmetry joint order mismatch: {tuple(robot.joint_names)}")
    manager = unwrapped.observation_manager
    if tuple(manager.active_terms["policy"]) != _POLICY_TERMS or tuple(
        tuple(dim) for dim in manager.group_obs_term_dim["policy"]
    ) != _POLICY_DIMS:
        raise ValueError("VE1 symmetry requires the verified 73-dimensional policy observation layout.")
    action_manager = unwrapped.action_manager
    if list(action_manager.active_terms) != ["JointPositionAction"]:
        raise ValueError("VE1 symmetry requires one JointPositionAction term.")
    action = action_manager.get_term("JointPositionAction")
    if tuple(action._joint_names) != JOINT_NAMES or not action.cfg.use_default_offset:
        raise ValueError("VE1 symmetry requires default-offset actions in articulation order.")
    for name in ("default_joint_pos", "default_joint_vel"):
        default = getattr(robot.data, name)
        if not torch.allclose(default, mirror_joints(default), atol=1e-6, rtol=0):
            raise ValueError(f"VE1 symmetry requires mirror-symmetric {name}.")
    scale = torch.as_tensor(action._scale, device=robot.device)
    if scale.ndim and not torch.allclose(scale, scale[..., list(_JOINT_PERMUTATION)]):
        raise ValueError("VE1 symmetry requires equal scales for mirrored joints.")
    unwrapped._ve1_leg_symmetry_validated = True


def ve1_left_right(obs=None, actions=None, env=None, obs_type="policy"):
    """Return original + mirrored batches in the RSL-RL symmetry API."""
    if obs_type != "policy":
        raise ValueError("VE1 leg consistency does not support critic/data augmentation.")
    _validate_environment(env)
    augmented_obs = augmented_actions = None
    if obs is not None:
        if obs.ndim != 2 or obs.shape[-1] != 73:
            raise ValueError("VE1 symmetry requires a batch of 73-dimensional policy observations.")
        mirrored = obs.clone()
        mirrored[:, :3] = obs[:, :3] * obs.new_tensor((1, -1, -1))
        mirrored[:, 3:6], mirrored[:, 6:10] = mirror_tcp_pose(obs[:, 3:6], obs[:, 6:10])
        mirrored[:, 10:13] = obs[:, 10:13] * obs.new_tensor((-1, 1, -1))
        mirrored[:, 13:16] = obs[:, 13:16] * obs.new_tensor((1, -1, 1))
        for start in (16, 35, 54):
            mirrored[:, start : start + 19] = mirror_joints(obs[:, start : start + 19])
        augmented_obs = torch.cat((obs, mirrored), dim=0)
    if actions is not None:
        if actions.ndim != 2 or actions.shape[-1] != 19:
            raise ValueError("VE1 symmetry requires a batch of 19-dimensional actions.")
        augmented_actions = torch.cat((actions, mirror_joints(actions)), dim=0)
    return augmented_obs, augmented_actions
