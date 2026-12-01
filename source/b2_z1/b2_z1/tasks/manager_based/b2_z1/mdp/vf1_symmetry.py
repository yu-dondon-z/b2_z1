"""Left/right mirror consistency for VF1 closed-loop 74-D policy observations.

Reflects all 74 policy observations (3 + 8 + 3 + 3 + 3*19) and 19 actions in PhysX
articulation order across the XZ sagittal plane (y -> -y). Only torch is required so
symmetry can be unit-tested on CPU without starting Isaac Sim.
"""
from __future__ import annotations

import torch

from .ve1_symmetry import JOINT_NAMES, LEG_ACTION_INDICES, mirror_joints

_POLICY_TERMS = (
    "velocity_commands",
    "ee_line_error",
    "base_ang_vel",
    "projected_gravity",
    "joint_pos_rel",
    "joint_vel_rel",
    "actions",
)
_POLICY_DIMS = ((3,), (8,), (3,), (3,), (19,), (19,), (19,))


def mirror_line_error(line_obs: torch.Tensor) -> torch.Tensor:
    """Reflect 8D closed-loop PI line observation [ex, ey, ez, tx, ty, Ix, Iy, Iz] across XZ (y -> -y)."""
    if line_obs.shape[-1] != 8:
        raise ValueError("VF1 line_error mirror requires 8 values: [ex, ey, ez, tx, ty, Ix, Iy, Iz].")
    return line_obs * line_obs.new_tensor((1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0))


def _validate_environment(env) -> None:
    """Verify 19-DOF joint order, 74-D VF1 policy layout, and mirror-symmetric defaults once."""
    if env is None:
        return
    unwrapped = env.unwrapped
    if getattr(unwrapped, "_vf1_leg_symmetry_validated", False):
        return
    robot = unwrapped.scene["robot"]
    if not str(robot.cfg.spawn.asset_path).endswith("b2_ar5_ve1.urdf"):
        raise ValueError("VF1 symmetry requires the b2_ar5_ve1.urdf asset.")
    if tuple(robot.joint_names) != JOINT_NAMES:
        raise ValueError(f"VF1 symmetry joint order mismatch: {tuple(robot.joint_names)}")
    manager = unwrapped.observation_manager
    if tuple(manager.active_terms["policy"]) != _POLICY_TERMS or tuple(
        tuple(dim) for dim in manager.group_obs_term_dim["policy"]
    ) != _POLICY_DIMS:
        raise ValueError(
            "VF1 symmetry requires the verified 74-dimensional closed-loop policy observation layout, "
            f"got terms={tuple(manager.active_terms['policy'])}, "
            f"dims={tuple(tuple(d) for d in manager.group_obs_term_dim['policy'])}"
        )
    action_manager = unwrapped.action_manager
    if list(action_manager.active_terms) != ["JointPositionAction"]:
        raise ValueError("VF1 symmetry requires one JointPositionAction term.")
    action = action_manager.get_term("JointPositionAction")
    if tuple(action._joint_names) != JOINT_NAMES or not action.cfg.use_default_offset:
        raise ValueError("VF1 symmetry requires default-offset actions in articulation order.")
    for name in ("default_joint_pos", "default_joint_vel"):
        default = getattr(robot.data, name)
        if not torch.allclose(default, mirror_joints(default), atol=1e-6, rtol=0):
            raise ValueError(f"VF1 symmetry requires mirror-symmetric {name}.")
    scale = torch.as_tensor(action._scale, device=robot.device)
    if scale.ndim and not torch.allclose(scale, scale[..., list(
        (1, 0, 3, 2, 4, 6, 5, 8, 7, 9, 11, 10, 13, 12, 14, 15, 16, 17, 18)
    )]):
        raise ValueError("VF1 symmetry requires equal scales for mirrored joints.")
    unwrapped._vf1_leg_symmetry_validated = True


def vf1_left_right(obs=None, actions=None, env=None, obs_type="policy"):
    """Return original + mirrored batches in the RSL-RL symmetry API."""
    if obs_type != "policy":
        raise ValueError("VF1 leg consistency does not support critic/data augmentation.")
    _validate_environment(env)
    augmented_obs = augmented_actions = None
    if obs is not None:
        if obs.ndim != 2 or obs.shape[-1] != 74:
            raise ValueError("VF1 symmetry requires a batch of 74-dimensional policy observations.")
        mirrored = obs.clone()
        mirrored[:, :3] = obs[:, :3] * obs.new_tensor((1.0, -1.0, -1.0))
        mirrored[:, 3:11] = mirror_line_error(obs[:, 3:11])
        mirrored[:, 11:14] = obs[:, 11:14] * obs.new_tensor((-1.0, 1.0, -1.0))
        mirrored[:, 14:17] = obs[:, 14:17] * obs.new_tensor((1.0, -1.0, 1.0))
        for start in (17, 36, 55):
            mirrored[:, start : start + 19] = mirror_joints(obs[:, start : start + 19])
        augmented_obs = torch.cat((obs, mirrored), dim=0)
    if actions is not None:
        if actions.ndim != 2 or actions.shape[-1] != 19:
            raise ValueError("VF1 symmetry requires a batch of 19-dimensional actions.")
        augmented_actions = torch.cat((actions, mirror_joints(actions)), dim=0)
    return augmented_obs, augmented_actions


__all__ = ["JOINT_NAMES", "LEG_ACTION_INDICES", "mirror_joints", "mirror_line_error", "vf1_left_right"]
