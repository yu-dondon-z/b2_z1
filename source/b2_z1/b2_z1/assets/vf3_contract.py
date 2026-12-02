"""Stage, split-actor, Sim2Sim flatness, and contact DR contracts for VF3.

VF3 keeps VF2's verified 74-D PI closed-loop point-to-line interface in gravity-aligned
yaw-only frame H, and fixes the MuJoCo Sim2Sim chassis sway / vx-surging feedback loop via:
  1. Physically decoupled dual-branch actor (``AMP_SplitLegArmActorCritic``):
       - Leg MLP (66 -> 12): velocity_commands(3) + proprioception(63), strictly excluding
         the 8-D ground-referenced ``ee_line_error`` slice ``[3:11]``.
       - Arm MLP (74 -> 7): full 74-D policy observations including PI ``ee_line_error``.
  2. Real foot-ground restitution domain randomization (fixes inherited ground
     ``restitution_combine_mode='multiply'`` x ``0.0 = 0.0`` by switching to ``'max'``
     with ``restitution_range=(0.0, 0.20)``).
  3. Tighter chassis-flatness regularization (vertical velocity, tilt, pitch/roll rate,
     nominal base height) to keep the quadruped flat under bouncier Sim2Sim foot contacts.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from b2_z1.rsl_rl.modules.amp_split_actor_critic import (
    VF3_ARM_ACTION_INDICES,
    VF3_LEG_ACTION_INDICES,
    VF3_LEG_OBS_INDICES,
    VF3_LINE_ERROR_SLICE,
)

from . import vf1_contract

EXPERIMENT = "b2_ar5_vf3_split_closed_loop_amp"
ACTOR_CLASS_NAME = "AMP_SplitLegArmActorCritic"
MODES = vf1_contract.MODES
LOCKED_REDUNDANT_JOINTS = vf1_contract.LOCKED_REDUNDANT_JOINTS

# Automatic per-env Stage 2 curriculum levels (exact 5-tier progression from small25 to full75).
ARM_AUTO_LEVEL_KEYS: tuple[str, ...] = (
    "arm_small25",
    "arm_mid25",
    "arm_full25",
    "arm_full50",
    "arm_full75",
)
ARM_AUTO_GATES: dict[str, float | int | bool] = {
    "warmup_s": 3.0,
    "min_eval_steps": 50,
    "max_lat_err_m": 0.012,
    "max_z_err_m": 0.015,
    "max_inclination_rad": 0.08,
    "downgrade_on_early_termination": True,
}

STAGES = {
    **vf1_contract.STAGES,
    "arm_auto": dict(
        vf1_contract.STAGES["arm_full75"],
        auto_level_keys=list(ARM_AUTO_LEVEL_KEYS),
    ),
}

POLICY_OBS_DIM = vf1_contract.POLICY_OBS_DIM
CRITIC_OBS_DIM = vf1_contract.CRITIC_OBS_DIM
LEG_OBS_DIM = len(VF3_LEG_OBS_INDICES)  # 66
ARM_OBS_DIM = POLICY_OBS_DIM            # 74
LEG_OBS_INDICES = VF3_LEG_OBS_INDICES
LEG_ACTION_INDICES = VF3_LEG_ACTION_INDICES
ARM_ACTION_INDICES = VF3_ARM_ACTION_INDICES
EXCLUDED_LEG_OBS_SLICE = VF3_LINE_ERROR_SLICE

# Tighter Sim2Sim chassis-flatness weights (relative to VF2: -2.0, -18.0, -1.2, -3.0).
BASE_HEIGHT_TARGET_M = vf1_contract.BASE_HEIGHT_TARGET_M
BASE_HEIGHT_DEADZONE_M = vf1_contract.BASE_HEIGHT_DEADZONE_M
BASE_HEIGHT_SCALE_M = vf1_contract.BASE_HEIGHT_SCALE_M
BASE_HEIGHT_WEIGHT = -3.0
BASE_LIN_VEL_Z_WEIGHT = -24.0
BASE_ANG_VEL_XY_WEIGHT = -1.8
BASE_TILT_DEADZONE_RAD = vf1_contract.BASE_TILT_DEADZONE_RAD
BASE_TILT_SCALE_RAD = vf1_contract.BASE_TILT_SCALE_RAD
BASE_TILT_WEIGHT = -4.5

# Active PhysX foot-ground restitution DR (bridges stiff PhysX -> compliant MuJoCo contact).
TERRAIN_RESTITUTION_COMBINE_MODE = "max"
TERRAIN_RESTITUTION = 0.0
FOOT_RESTITUTION_RANGE = (0.0, 0.20)


def speed_profile() -> dict:
    """Reuse VE1/VF1's proven joint XY speed tracking profile under isolated VF3 marker."""
    return dict(vf1_contract.speed_profile(), objective="vf3_joint_xy")


def geometry_profile(urdf_path: str | Path) -> dict:
    """VF3 shares VE1/VF1's exact b2_ar5_ve1.urdf whole-rod clearance contract."""
    return vf1_contract.geometry_profile(urdf_path)


def stage_profile(stage_key: str) -> dict:
    if stage_key not in STAGES:
        raise ValueError(f"Unknown VF3 stage: {stage_key!r}. Valid: {sorted(STAGES)}")
    if stage_key == "arm_auto":
        profile = vf1_contract.stage_profile("arm_full75")
        profile["stage_key"] = "arm_auto"
        profile["arm_auto_curriculum"] = {
            "enabled": True,
            "level_keys": list(ARM_AUTO_LEVEL_KEYS),
            "levels": [dict(vf1_contract.STAGES[k], level_key=k) for k in ARM_AUTO_LEVEL_KEYS],
            "gates": dict(ARM_AUTO_GATES),
        }
    else:
        profile = vf1_contract.stage_profile(stage_key)
    profile["series"] = "VF3"
    profile["actor_architecture"] = {
        "class_name": ACTOR_CLASS_NAME,
        "leg_obs_dim": LEG_OBS_DIM,
        "arm_obs_dim": ARM_OBS_DIM,
        "leg_obs_indices": list(LEG_OBS_INDICES),
        "leg_action_indices": list(LEG_ACTION_INDICES),
        "arm_action_indices": list(ARM_ACTION_INDICES),
        "excluded_leg_obs_slice": list(EXCLUDED_LEG_OBS_SLICE),
    }
    profile["base_vertical_profile"] = {
        "target_height_m": BASE_HEIGHT_TARGET_M,
        "deadzone_m": BASE_HEIGHT_DEADZONE_M,
        "scale_m": BASE_HEIGHT_SCALE_M,
        "weight": BASE_HEIGHT_WEIGHT,
        "lin_vel_z_weight": BASE_LIN_VEL_Z_WEIGHT,
        "ang_vel_xy_weight": BASE_ANG_VEL_XY_WEIGHT,
        "tilt_deadzone_rad": BASE_TILT_DEADZONE_RAD,
        "tilt_scale_rad": BASE_TILT_SCALE_RAD,
        "tilt_weight": BASE_TILT_WEIGHT,
    }
    profile["sim2sim_contact_dr"] = {
        "terrain_restitution_combine_mode": TERRAIN_RESTITUTION_COMBINE_MODE,
        "terrain_restitution": TERRAIN_RESTITUTION,
        "foot_restitution_range": list(FOOT_RESTITUTION_RANGE),
    }
    return profile


def validate_environment(cfg) -> None:
    profile = getattr(cfg, "vf3_stage_profile", None)
    if not isinstance(profile, dict) or "stage_key" not in profile:
        raise ValueError("VF3 environment is missing vf3_stage_profile.")
    expected = stage_profile(profile["stage_key"])
    if profile != expected:
        raise ValueError("VF3 stage_profile differs from declared contract.")
    asset_path = Path(cfg.scene.robot.spawn.asset_path)
    if asset_path.name != "b2_ar5_ve1.urdf":
        raise ValueError(f"VF3 requires b2_ar5_ve1.urdf, got {asset_path}")
    urdf_sha = hashlib.sha256(asset_path.read_bytes()).hexdigest()
    if cfg.vd12_geometry_profile.get("urdf_sha256") != urdf_sha:
        raise ValueError("VF3 geometry profile URDF SHA256 mismatch.")
    if getattr(cfg, "vf3_speed_profile", None) != speed_profile():
        raise ValueError("VF3 requires vf3_joint_xy speed profile.")
    for removed in vf1_contract.REWARD_LITE_REMOVED:
        if getattr(cfg.rewards, removed, None) is not None:
            raise ValueError(f"VF3 reward-lite must remove {removed}.")
    scale = cfg.actions.JointPositionAction.scale
    if not isinstance(scale, dict) or scale.get("joint[35]") != 0.0:
        raise ValueError("VF3 must lock redundant joints joint3 and joint5 with action scale 0.0.")
    if getattr(cfg.observations.policy, "target_commands", None) is not None:
        raise ValueError("VF3 policy observations must replace open-loop target_commands with ee_line_error.")
    if getattr(cfg.observations.policy, "ee_line_error", None) is None:
        raise ValueError("VF3 policy observations must include closed-loop ee_line_error.")
    for req_term in (
        "vf1_lat_tracking_fine",
        "vf1_lat_tracking_coarse",
        "vf1_z_tracking_fine",
        "vf1_z_tracking_coarse",
        "vf1_longitudinal_zone",
    ):
        if getattr(cfg.rewards, req_term, None) is None:
            raise ValueError(f"VF3 requires decoupled closed-loop reward term {req_term!r}.")
    # Verify VF3 Sim2Sim flatness weights and real restitution DR.
    if cfg.rewards.base_linear_velocity.weight != BASE_LIN_VEL_Z_WEIGHT:
        raise ValueError("VF3 base_linear_velocity weight mismatch.")
    if cfg.rewards.base_angular_velocity.weight != BASE_ANG_VEL_XY_WEIGHT:
        raise ValueError("VF3 base_angular_velocity weight mismatch.")
    if cfg.rewards.base_tilt.weight != BASE_TILT_WEIGHT:
        raise ValueError("VF3 base_tilt weight mismatch.")
    if cfg.rewards.ve1_base_height.weight != BASE_HEIGHT_WEIGHT:
        raise ValueError("VF3 ve1_base_height weight mismatch.")
    terrain_mat = cfg.scene.terrain.physics_material
    if terrain_mat.restitution_combine_mode != TERRAIN_RESTITUTION_COMBINE_MODE:
        raise ValueError(
            f"VF3 requires terrain restitution_combine_mode={TERRAIN_RESTITUTION_COMBINE_MODE!r}, "
            f"got {terrain_mat.restitution_combine_mode!r}."
        )
    if tuple(cfg.events.physics_material.params["restitution_range"]) != FOOT_RESTITUTION_RANGE:
        raise ValueError(
            f"VF3 requires foot restitution_range={FOOT_RESTITUTION_RANGE}, "
            f"got {cfg.events.physics_material.params['restitution_range']}."
        )
    if profile["stage_key"] == "arm_auto":
        if getattr(cfg.curriculum, "vf3_arm_levels", None) is None:
            raise ValueError("VF3 arm_auto requires curriculum.vf3_arm_levels.")
        if cfg.commands.base_velocity.class_type.__name__ != "VF3AutoArmCurveCommand":
            raise ValueError("VF3 arm_auto requires VF3AutoArmCurveCommand for base_velocity.")
        if cfg.commands.ee_target.class_type.__name__ != "VF3AutoArmLineCommand":
            raise ValueError("VF3 arm_auto requires VF3AutoArmLineCommand for ee_target.")
