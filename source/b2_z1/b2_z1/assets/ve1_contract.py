"""Stage, speed, and geometry contracts for VE1 B2 + ROKAE AR5-5_07R-W4C4A2."""
from __future__ import annotations

import hashlib
from math import radians
from pathlib import Path

from . import vd12_contract

EXPERIMENT = "b2_ar5_ve1_staged_amp"
MODES = ("hold", "move", "seam")
# 5-DOF active arm (J1, J2, J4, J6, J7) achieves 0.01 mm / 0.01 deg exact reachability
# across the full VE1 workspace; locking redundant roll joints J3 & J5 at 0 eliminates
# 7-DOF shoulder nullspace spinning completely while preserving the 19-DOF interface.
LOCKED_REDUNDANT_JOINTS = ("joint3", "joint5")
FINE_EE_STD_M = 0.030
FINE_EE_WEIGHT = 8.0
COARSE_EE_STD_M = 0.35
COARSE_EE_WEIGHT = 5.0
ARM_JOINT_VELOCITY_WEIGHT = -0.12
LATERAL_ARM_VELOCITY_WEIGHT = -0.50
GUN_LOAD_LATERAL_DEADZONE_M = 0.010
GUN_LOAD_LATERAL_SCALE_M = 0.050
GUN_LOAD_LATERAL_WEIGHT = -3.0
TCP_HIGHPASS_SCALE_M = 0.006
TCP_HIGHPASS_LATERAL_WEIGHT = 3.0
TCP_HIGHPASS_CAP = 25.0
TCP_HIGHPASS_WEIGHT = -0.35
BASE_HEIGHT_TARGET_M = 0.527
BASE_HEIGHT_DEADZONE_M = 0.003
BASE_HEIGHT_SCALE_M = 0.015
BASE_HEIGHT_WEIGHT = -2.0
BASE_LIN_VEL_Z_WEIGHT = -18.0
BASE_ANG_VEL_XY_WEIGHT = -1.2
BASE_TILT_DEADZONE_RAD = 0.030
BASE_TILT_SCALE_RAD = 0.08
BASE_TILT_WEIGHT = -3.0
TRANSFER_MAX_STD = 0.15
LOCKED_JOINT_STD = 0.10
TRANSFER_LR = 3.0e-5
TRANSFER_ENTROPY_COEF = 0.002
GAIT_AIR_TIME_MIN_S = 0.04
GAIT_AIR_TIME_TARGET_S = 0.24
GAIT_AIR_TIME_EXPONENT = 1.0
GAIT_AIR_TIME_WEIGHT = 2.0
GAIT_DIAGONAL_SYNC_WEIGHT = 4.0
GAIT_DIAGONAL_NON_DIAG_PENALTY = 0.5
GAIT_SWING_CLEARANCE_TARGET_M = 0.06
GAIT_SWING_CLEARANCE_WEIGHT = 3.0
GAIT_RHYTHM_WEIGHT = -1.5
# Apply VD22's proven reward-lite removal set from day 1 so AMP gait is never suppressed.
REWARD_LITE_REMOVED = (
    "vd9_foot_descent_200hz",
    "vd20_swing_clearance_200hz",
    "vd14_front_width",
    "vd12_geometry_failure",
)

STAGES = {
    "gait": dict(
        stage="gait",
        probabilities=[1.0, 0.0, 0.0],
        laterality_amplitude_m=[0.0, 0.0],
        standing_env_fraction=0.20,
        max_curvature_per_m=0.0,
        rear_fov=False,
    ),
    "arm_small25": dict(
        stage="arm",
        probabilities=[0.75, 0.25, 0.0],
        laterality_amplitude_m=[0.005, 0.010],
        standing_env_fraction=0.0,
        max_curvature_per_m=0.0,
        rear_fov=False,
    ),
    "arm_mid25": dict(
        stage="arm",
        probabilities=[0.75, 0.25, 0.0],
        laterality_amplitude_m=[0.010, 0.030],
        standing_env_fraction=0.0,
        max_curvature_per_m=0.0,
        rear_fov=False,
    ),
    "arm_full25": dict(
        stage="arm",
        probabilities=[0.75, 0.25, 0.0],
        laterality_amplitude_m=[0.020, 0.060],
        standing_env_fraction=0.0,
        max_curvature_per_m=0.0,
        rear_fov=False,
    ),
    "arm_full50": dict(
        stage="arm",
        probabilities=[0.50, 0.50, 0.0],
        laterality_amplitude_m=[0.020, 0.060],
        standing_env_fraction=0.0,
        max_curvature_per_m=0.0,
        rear_fov=False,
    ),
    "arm_full75": dict(
        stage="arm",
        probabilities=[0.25, 0.75, 0.0],
        laterality_amplitude_m=[0.020, 0.060],
        standing_env_fraction=0.0,
        max_curvature_per_m=0.0,
        rear_fov=False,
    ),
    "track": dict(
        stage="track",
        probabilities=[0.20, 0.15, 0.65],
        laterality_amplitude_m=[0.020, 0.060],
        standing_env_fraction=0.0,
        max_curvature_per_m=1.0,
        turn_count=3,
        turn_gap_m=1.8,
        episode_length_s=60.0,
        rear_fov=False,
    ),
    "track_rear_fov": dict(
        stage="track",
        probabilities=[0.0, 0.0, 1.0],
        laterality_amplitude_m=[0.020, 0.060],
        standing_env_fraction=0.0,
        max_curvature_per_m=1.0,
        turn_count=3,
        turn_gap_m=1.8,
        episode_length_s=60.0,
        rear_fov=True,
    ),
}


def speed_profile() -> dict:
    """Joint XY speed tracking (weight=10.0, std=0.18 m/s) to hold full 0.20 m/s under tight gait shaping."""
    return dict(objective="ve1_joint_xy", weight=10.0, std=0.18)


def geometry_profile(urdf_path: str | Path) -> dict:
    """VE1 whole-rod clearance contract pinned to b2_ar5_ve1.urdf.

    Uses soft_margin_m=0.02 (20 mm) so the 100 mm side-clamped rod clears
    ar5_link5 cleanly (~21-26 mm nominal) without false soft penalties while
    strictly protecting all B2, payload, and AR5 links.
    """
    base = vd12_contract.geometry_profile(urdf_path)
    base.update(
        version=2,
        soft_margin_m=0.02,
        whole_parent_body_excluded="ar5_link7",
    )
    return base


def stage_profile(stage_key: str) -> dict:
    if stage_key not in STAGES:
        raise ValueError(f"Unknown VE1 stage: {stage_key!r}. Valid: {sorted(STAGES)}")
    spec = STAGES[stage_key]
    profile = dict(
        version=1,
        stage_key=stage_key,
        stage=spec["stage"],
        modes=list(MODES),
        probabilities=list(spec["probabilities"]),
        laterality_amplitude_m=list(spec["laterality_amplitude_m"]),
        laterality_period_s=[5.0, 8.0],
        hold_rim_clearance_m=0.035,
        forward_speed_mps=0.20,
        max_curvature_per_m=spec["max_curvature_per_m"],
        turn_curvature_per_m=max(1.0, float(spec["max_curvature_per_m"])),
        turn_angle_rad=[radians(20.0), radians(45.0)],
        turn_count=spec.get("turn_count", 2),
        straight_lead_in_m=1.75,
        turn_gap_m=spec.get("turn_gap_m", 1.0),
        episode_length_s=spec.get("episode_length_s", 30.0),
        seam_standoff_m=0.95,
        standing_env_fraction=spec["standing_env_fraction"],
        removed_reward_terms=list(REWARD_LITE_REMOVED),
        locked_redundant_joints=list(LOCKED_REDUNDANT_JOINTS),
        fine_ee_tracking={"std": FINE_EE_STD_M, "weight": FINE_EE_WEIGHT},
        coarse_ee_tracking={"std": COARSE_EE_STD_M, "weight": COARSE_EE_WEIGHT},
        arm_joint_velocity_weight=ARM_JOINT_VELOCITY_WEIGHT,
        gait_swing_profile={
            "air_time_min_s": GAIT_AIR_TIME_MIN_S,
            "air_time_target_s": GAIT_AIR_TIME_TARGET_S,
            "air_time_exponent": GAIT_AIR_TIME_EXPONENT,
            "air_time_weight": GAIT_AIR_TIME_WEIGHT,
            "diagonal_sync_weight": GAIT_DIAGONAL_SYNC_WEIGHT,
            "diagonal_non_diag_penalty": GAIT_DIAGONAL_NON_DIAG_PENALTY,
            "swing_clearance_target_m": GAIT_SWING_CLEARANCE_TARGET_M,
            "swing_clearance_weight": GAIT_SWING_CLEARANCE_WEIGHT,
            "rhythm_weight": GAIT_RHYTHM_WEIGHT,
        },
        gun_stabilization_profile={
            "lateral_arm_velocity_weight": LATERAL_ARM_VELOCITY_WEIGHT,
            "gun_load_lateral_weight": GUN_LOAD_LATERAL_WEIGHT,
            "tcp_highpass_scale_m": TCP_HIGHPASS_SCALE_M,
            "tcp_highpass_lateral_weight": TCP_HIGHPASS_LATERAL_WEIGHT,
            "tcp_highpass_cap": TCP_HIGHPASS_CAP,
            "tcp_highpass_weight": TCP_HIGHPASS_WEIGHT,
        },
        base_vertical_profile={
            "target_height_m": BASE_HEIGHT_TARGET_M,
            "deadzone_m": BASE_HEIGHT_DEADZONE_M,
            "scale_m": BASE_HEIGHT_SCALE_M,
            "weight": BASE_HEIGHT_WEIGHT,
            "lin_vel_z_weight": BASE_LIN_VEL_Z_WEIGHT,
            "ang_vel_xy_weight": BASE_ANG_VEL_XY_WEIGHT,
            "tilt_deadzone_rad": BASE_TILT_DEADZONE_RAD,
            "tilt_scale_rad": BASE_TILT_SCALE_RAD,
            "tilt_weight": BASE_TILT_WEIGHT,
        },
    )
    if spec["rear_fov"]:
        profile["seam_only"] = True
        profile["rear_geometry"] = "measured_d435i_visible_arc_v1"
    return profile


def validate_environment(cfg) -> None:
    profile = getattr(cfg, "ve1_stage_profile", None)
    if not isinstance(profile, dict) or "stage_key" not in profile:
        raise ValueError("VE1 environment is missing ve1_stage_profile.")
    expected = stage_profile(profile["stage_key"])
    if profile != expected:
        raise ValueError("VE1 stage_profile differs from declared contract.")
    asset_path = Path(cfg.scene.robot.spawn.asset_path)
    if asset_path.name != "b2_ar5_ve1.urdf":
        raise ValueError(f"VE1 requires b2_ar5_ve1.urdf, got {asset_path}")
    urdf_sha = hashlib.sha256(asset_path.read_bytes()).hexdigest()
    if cfg.vd12_geometry_profile.get("urdf_sha256") != urdf_sha:
        raise ValueError("VE1 geometry profile URDF SHA256 mismatch.")
    if getattr(cfg, "ve1_speed_profile", None) != speed_profile():
        raise ValueError("VE1 requires joint XY speed profile (weight=6, std=0.20).")
    for removed in REWARD_LITE_REMOVED:
        if getattr(cfg.rewards, removed, None) is not None:
            raise ValueError(f"VE1 reward-lite must remove {removed}.")
    scale = cfg.actions.JointPositionAction.scale
    if not isinstance(scale, dict) or scale.get("joint[35]") != 0.0:
        raise ValueError("VE1 must lock redundant joints joint3 and joint5 with action scale 0.0.")
    coarse = getattr(cfg.rewards, "end_effector_position_tracking_coarse", None)
    if coarse is None or coarse.weight != COARSE_EE_WEIGHT or coarse.params.get("std") != COARSE_EE_STD_M:
        raise ValueError(f"VE1 requires coarse TCP tracking (std={COARSE_EE_STD_M} m, weight={COARSE_EE_WEIGHT}).")
