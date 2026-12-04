"""Left/right mirror consistency for VF4 77-D constant-speed policy observations.

Reflects all 77 policy observations (74D VF1/VF3 + 3D VF4 longitudinal speed obs) and 19
actions across the XZ sagittal plane (y -> -y). All 3 VF4 tangential speed scalars
``[e_v_tan, I_v_tan, x_stroke_rel]`` are strictly even (+1 sign) under y -> -y.
"""
from __future__ import annotations

import torch

from .ve1_symmetry import JOINT_NAMES, LEG_ACTION_INDICES, mirror_joints
from .vf1_symmetry import mirror_line_error

_POLICY_TERMS = (
    "velocity_commands",
    "ee_line_error",
    "base_ang_vel",
    "projected_gravity",
    "joint_pos_rel",
    "joint_vel_rel",
    "actions",
    "vf4_tcp_speed",
)
_POLICY_DIMS = ((3,), (8,), (3,), (3,), (19,), (19,), (19,), (3,))


def _validate_environment(env) -> None:
    if env is None:
        return
    unwrapped = env.unwrapped
    if getattr(unwrapped, "_vf4_leg_symmetry_validated", False):
        return
    robot = unwrapped.scene["robot"]
    if not str(robot.cfg.spawn.asset_path).endswith("b2_ar5_ve1.urdf"):
        raise ValueError("VF4 symmetry requires the b2_ar5_ve1.urdf asset.")
    if tuple(robot.joint_names) != JOINT_NAMES:
        raise ValueError(f"VF4 symmetry joint order mismatch: {tuple(robot.joint_names)}")
    manager = unwrapped.observation_manager
    if tuple(manager.active_terms["policy"]) != _POLICY_TERMS or tuple(
        tuple(dim) for dim in manager.group_obs_term_dim["policy"]
    ) != _POLICY_DIMS:
        raise ValueError(
            "VF4 symmetry requires the verified 77-dimensional constant-speed policy layout, "
            f"got terms={tuple(manager.active_terms['policy'])}, "
            f"dims={tuple(tuple(d) for d in manager.group_obs_term_dim['policy'])}"
        )
    unwrapped._vf4_leg_symmetry_validated = True


def vf4_left_right(obs=None, actions=None, env=None, obs_type="policy"):
    """Return original + mirrored batches in the RSL-RL symmetry API for 77-D VF4 obs."""
    if obs_type != "policy":
        raise ValueError("VF4 leg consistency does not support critic/data augmentation.")
    _validate_environment(env)
    augmented_obs = augmented_actions = None
    if obs is not None:
        if obs.ndim != 2 or obs.shape[-1] != 77:
            raise ValueError("VF4 symmetry requires a batch of 77-dimensional policy observations.")
        mirrored = obs.clone()
        mirrored[:, :3] = obs[:, :3] * obs.new_tensor((1.0, -1.0, -1.0))
        mirrored[:, 3:11] = mirror_line_error(obs[:, 3:11])
        mirrored[:, 11:14] = obs[:, 11:14] * obs.new_tensor((-1.0, 1.0, -1.0))
        mirrored[:, 14:17] = obs[:, 14:17] * obs.new_tensor((1.0, -1.0, 1.0))
        for start in (17, 36, 55):
            mirrored[:, start : start + 19] = mirror_joints(obs[:, start : start + 19])
        # [74:77] = [e_v_tan, I_v_tan, x_stroke_rel] are strictly even (+1, +1, +1) under y -> -y.
        mirrored[:, 74:77] = obs[:, 74:77]
        augmented_obs = torch.cat((obs, mirrored), dim=0)
    if actions is not None:
        if actions.ndim != 2 or actions.shape[-1] != 19:
            raise ValueError("VF4 symmetry requires a batch of 19-dimensional actions.")
        augmented_actions = torch.cat((actions, mirror_joints(actions)), dim=0)
    return augmented_obs, augmented_actions


__all__ = ["JOINT_NAMES", "LEG_ACTION_INDICES", "mirror_joints", "mirror_line_error", "vf4_left_right"]
