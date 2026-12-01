"""Stage, observation, reward, disturbance, and geometry contracts for VF1.

VF1 replaces VE1's open-loop 7D base-frame TCP pose command with an 8D closed-loop
PI point-to-line observation in gravity-aligned horizontal yaw-only base frame H:
  - ee_line_perp_vec_h (3D): clamped orthogonal vector from effective gun tip to the
    lifted local weld seam line, scaled by LINE_ERROR_OBS_SCALE (5.0).
  - seam_tangent_xy_h (2D): horizontal unit forward tangent of the local seam line.
  - ee_line_integral_h (3D): bounded leaky integral of policy-observed line error
    I_t = clip(0.98 * I_{t-1} + dt * e_perp_h, +/-0.08 m*s), scaled by 10.0.

Physical robot asset remains VE1's verified 19-DOF Unitree B2 + ROKAE AR5-5_07R-W4C4A2
with 1.1 m hollow welding rod (b2_ar5_ve1.urdf, locked redundant joints joint3/joint5).
"""
from __future__ import annotations

import hashlib
from math import radians
from pathlib import Path

from . import ve1_contract

EXPERIMENT = "b2_ar5_vf1_closed_loop_amp"
MODES = ve1_contract.MODES
LOCKED_REDUNDANT_JOINTS = ve1_contract.LOCKED_REDUNDANT_JOINTS

# Closed-loop policy/critic observation layout (19 DOF B2 + AR5).
# ee_line_error (8D) = [e_perp_h * 5.0 (3), t_xy_h (2), I_perp_h * 10.0 (3)] in gravity-aligned yaw-only frame H.
POLICY_OBS_DIM = 74  # vel(3) + ee_line_error(8) + ang_vel(3) + grav(3) + 3*19
CRITIC_OBS_DIM = 112  # policy(74) + base_lin_vel(3) + effort(19) + ext_force(3) + ee_pose(7) + priv_line(6)
LINE_ERROR_OBS_DIM = 8
PRIVILEGED_LINE_OBS_DIM = 6
LINE_ERROR_OBS_SCALE = 5.0
LINE_LAT_CLAMP_M = 0.15
LINE_Z_CLAMP_M = 0.25
INTEGRAL_DECAY = 0.98
INTEGRAL_CLAMP_MS = 0.08
INTEGRAL_OBS_SCALE = 10.0

# Decoupled point-to-line rewards: lateral alignment, independent height clearance,
# task-prioritized base-stability gating on fine tracking, and a deadzone longitudinal box.
FINE_LAT_STD_M = 0.025
FINE_LAT_WEIGHT = 6.0
COARSE_LAT_STD_M = 0.25
COARSE_LAT_WEIGHT = 3.0
FINE_Z_STD_M = 0.025
FINE_Z_WEIGHT = 4.0
COARSE_Z_STD_M = 0.35
COARSE_Z_WEIGHT = 3.0
BASE_STABILITY_GATE_DEADZONE_RAD = 0.04
BASE_STABILITY_GATE_SCALE_RAD = 0.08

LONGITUDINAL_X_MIN_M = -1.05
LONGITUDINAL_X_MAX_M = -0.85
LONGITUDINAL_SCALE_M = 0.08
LONGITUDINAL_CAP = 9.0
LONGITUDINAL_WEIGHT = -2.0

# Inherited proven VE1 gait, stabilization, and transfer constants.
ARM_JOINT_VELOCITY_WEIGHT = ve1_contract.ARM_JOINT_VELOCITY_WEIGHT
LATERAL_ARM_VELOCITY_WEIGHT = ve1_contract.LATERAL_ARM_VELOCITY_WEIGHT
GUN_LOAD_LATERAL_DEADZONE_M = ve1_contract.GUN_LOAD_LATERAL_DEADZONE_M
GUN_LOAD_LATERAL_SCALE_M = ve1_contract.GUN_LOAD_LATERAL_SCALE_M
GUN_LOAD_LATERAL_WEIGHT = ve1_contract.GUN_LOAD_LATERAL_WEIGHT
TCP_HIGHPASS_SCALE_M = ve1_contract.TCP_HIGHPASS_SCALE_M
TCP_HIGHPASS_LATERAL_WEIGHT = ve1_contract.TCP_HIGHPASS_LATERAL_WEIGHT
TCP_HIGHPASS_CAP = ve1_contract.TCP_HIGHPASS_CAP
TCP_HIGHPASS_WEIGHT = ve1_contract.TCP_HIGHPASS_WEIGHT
BASE_HEIGHT_TARGET_M = ve1_contract.BASE_HEIGHT_TARGET_M
BASE_HEIGHT_DEADZONE_M = ve1_contract.BASE_HEIGHT_DEADZONE_M
BASE_HEIGHT_SCALE_M = ve1_contract.BASE_HEIGHT_SCALE_M
BASE_HEIGHT_WEIGHT = ve1_contract.BASE_HEIGHT_WEIGHT
BASE_LIN_VEL_Z_WEIGHT = ve1_contract.BASE_LIN_VEL_Z_WEIGHT
BASE_ANG_VEL_XY_WEIGHT = ve1_contract.BASE_ANG_VEL_XY_WEIGHT
BASE_TILT_DEADZONE_RAD = ve1_contract.BASE_TILT_DEADZONE_RAD
BASE_TILT_SCALE_RAD = ve1_contract.BASE_TILT_SCALE_RAD
BASE_TILT_WEIGHT = ve1_contract.BASE_TILT_WEIGHT
TRANSFER_MAX_STD = ve1_contract.TRANSFER_MAX_STD
LOCKED_JOINT_STD = ve1_contract.LOCKED_JOINT_STD
TRANSFER_LR = ve1_contract.TRANSFER_LR
TRANSFER_ENTROPY_COEF = ve1_contract.TRANSFER_ENTROPY_COEF
GAIT_AIR_TIME_MIN_S = ve1_contract.GAIT_AIR_TIME_MIN_S
GAIT_AIR_TIME_TARGET_S = ve1_contract.GAIT_AIR_TIME_TARGET_S
GAIT_AIR_TIME_EXPONENT = ve1_contract.GAIT_AIR_TIME_EXPONENT
GAIT_AIR_TIME_WEIGHT = ve1_contract.GAIT_AIR_TIME_WEIGHT
GAIT_DIAGONAL_SYNC_WEIGHT = ve1_contract.GAIT_DIAGONAL_SYNC_WEIGHT
GAIT_DIAGONAL_NON_DIAG_PENALTY = ve1_contract.GAIT_DIAGONAL_NON_DIAG_PENALTY
GAIT_SWING_CLEARANCE_TARGET_M = ve1_contract.GAIT_SWING_CLEARANCE_TARGET_M
GAIT_SWING_CLEARANCE_WEIGHT = ve1_contract.GAIT_SWING_CLEARANCE_WEIGHT
GAIT_RHYTHM_WEIGHT = ve1_contract.GAIT_RHYTHM_WEIGHT
REWARD_LITE_REMOVED = ve1_contract.REWARD_LITE_REMOVED

# Nominal VE1 working 7D pose in base_link for exact proportional + bias-folded VE1 -> VF1 transfer.
# Safe mid-clearance z=-0.42 m (~110 mm above floor) keeps iteration-0 spawn completely floor-safe
# while reaching exact 5 mm welding height at e_z = -0.09 m (well inside the +/-0.25 m Z clamp).
VE1_NOMINAL_POSE_COMMAND_B = (
    -0.95,
    0.0,
    -0.42,
    0.0,
    -0.5315235017799165,
    0.0,
    0.847043544958354,
)

# Staged closed-loop curriculum: progressively expands per-episode virtual TCP bias,
# working clearance range (always >= 5 mm physically so rod never commands into floor),
# curve curvature, and markerless rear RGB-D sensing imperfections (25 Hz ZOH, latency, noise).
STAGES = {
    "gait": dict(
        stage="gait",
        probabilities=[1.0, 0.0, 0.0],
        laterality_amplitude_m=[0.0, 0.0],
        standing_env_fraction=0.20,
        max_curvature_per_m=0.0,
        rear_fov=False,
        bias_x_max_m=0.0,
        bias_y_max_m=0.0,
        hold_clearance_range_m=[0.035, 0.035],
        seam_clearance_range_m=[0.005, 0.005],
        sensor_stride=1,
        latency_steps=[0, 0],
        pos_noise_std_m=0.0,
        tangent_noise_std_rad=0.0,
        dropout_prob=0.0,
    ),
    "arm_small25": dict(
        stage="arm",
        probabilities=[0.75, 0.25, 0.0],
        laterality_amplitude_m=[0.005, 0.015],
        standing_env_fraction=0.0,
        max_curvature_per_m=0.0,
        rear_fov=False,
        bias_x_max_m=0.015,
        bias_y_max_m=0.015,
        hold_clearance_range_m=[0.025, 0.050],
        seam_clearance_range_m=[0.005, 0.035],
        sensor_stride=1,
        latency_steps=[0, 0],
        pos_noise_std_m=0.001,
        tangent_noise_std_rad=0.01,
        dropout_prob=0.0,
    ),
    "arm_mid25": dict(
        stage="arm",
        probabilities=[0.75, 0.25, 0.0],
        laterality_amplitude_m=[0.010, 0.030],
        standing_env_fraction=0.0,
        max_curvature_per_m=0.0,
        rear_fov=False,
        bias_x_max_m=0.025,
        bias_y_max_m=0.030,
        hold_clearance_range_m=[0.015, 0.060],
        seam_clearance_range_m=[0.005, 0.055],
        sensor_stride=1,
        latency_steps=[0, 1],
        pos_noise_std_m=0.002,
        tangent_noise_std_rad=0.015,
        dropout_prob=0.0,
    ),
    "arm_full25": dict(
        stage="arm",
        probabilities=[0.75, 0.25, 0.0],
        laterality_amplitude_m=[0.020, 0.060],
        standing_env_fraction=0.0,
        max_curvature_per_m=0.0,
        rear_fov=False,
        bias_x_max_m=0.035,
        bias_y_max_m=0.050,
        hold_clearance_range_m=[0.010, 0.065],
        seam_clearance_range_m=[0.005, 0.065],
        sensor_stride=2,
        latency_steps=[0, 2],
        pos_noise_std_m=0.003,
        tangent_noise_std_rad=0.02,
        dropout_prob=0.02,
    ),
    "arm_full50": dict(
        stage="arm",
        probabilities=[0.50, 0.50, 0.0],
        laterality_amplitude_m=[0.020, 0.060],
        standing_env_fraction=0.0,
        max_curvature_per_m=0.0,
        rear_fov=False,
        bias_x_max_m=0.035,
        bias_y_max_m=0.050,
        hold_clearance_range_m=[0.010, 0.065],
        seam_clearance_range_m=[0.005, 0.065],
        sensor_stride=2,
        latency_steps=[0, 2],
        pos_noise_std_m=0.003,
        tangent_noise_std_rad=0.02,
        dropout_prob=0.02,
    ),
    "arm_full75": dict(
        stage="arm",
        probabilities=[0.25, 0.75, 0.0],
        laterality_amplitude_m=[0.020, 0.060],
        standing_env_fraction=0.0,
        max_curvature_per_m=0.0,
        rear_fov=False,
        bias_x_max_m=0.035,
        bias_y_max_m=0.050,
        hold_clearance_range_m=[0.010, 0.065],
        seam_clearance_range_m=[0.005, 0.065],
        sensor_stride=2,
        latency_steps=[0, 2],
        pos_noise_std_m=0.003,
        tangent_noise_std_rad=0.02,
        dropout_prob=0.02,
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
        bias_x_max_m=0.040,
        bias_y_max_m=0.050,
        hold_clearance_range_m=[0.015, 0.070],
        seam_clearance_range_m=[0.005, 0.065],
        sensor_stride=2,
        latency_steps=[1, 3],
        pos_noise_std_m=0.004,
        tangent_noise_std_rad=0.03,
        dropout_prob=0.03,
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
        bias_x_max_m=0.040,
        bias_y_max_m=0.050,
        hold_clearance_range_m=[0.015, 0.070],
        seam_clearance_range_m=[0.005, 0.065],
        sensor_stride=2,
        latency_steps=[2, 5],
        pos_noise_std_m=0.006,
        tangent_noise_std_rad=0.05,
        dropout_prob=0.06,
    ),
}


def speed_profile() -> dict:
    """Reuse VE1's proven joint XY speed tracking profile."""
    return dict(ve1_contract.speed_profile(), objective="vf1_joint_xy")


def geometry_profile(urdf_path: str | Path) -> dict:
    """VF1 shares VE1's exact b2_ar5_ve1.urdf whole-rod clearance contract."""
    return ve1_contract.geometry_profile(urdf_path)


def stage_profile(stage_key: str) -> dict:
    if stage_key not in STAGES:
        raise ValueError(f"Unknown VF1 stage: {stage_key!r}. Valid: {sorted(STAGES)}")
    spec = STAGES[stage_key]
    if spec["hold_clearance_range_m"][0] < 0.005 or spec["seam_clearance_range_m"][0] < 0.005:
        raise ValueError("VF1 physical clearance lower bound must stay >= 5 mm to prevent floor strikes.")
    profile = dict(
        version=1,
        series="VF1",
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
        closed_loop_obs={
            "frame": "gravity_aligned_yaw_only_H",
            "policy_dim": POLICY_OBS_DIM,
            "critic_dim": CRITIC_OBS_DIM,
            "line_error_dim": LINE_ERROR_OBS_DIM,
            "privileged_line_dim": PRIVILEGED_LINE_OBS_DIM,
            "err_scale": LINE_ERROR_OBS_SCALE,
            "lat_clamp_m": LINE_LAT_CLAMP_M,
            "z_clamp_m": LINE_Z_CLAMP_M,
            "integral_decay": INTEGRAL_DECAY,
            "integral_clamp_ms": INTEGRAL_CLAMP_MS,
            "integral_obs_scale": INTEGRAL_OBS_SCALE,
        },
        closed_loop_rewards={
            "fine_lat_std_m": FINE_LAT_STD_M,
            "fine_lat_weight": FINE_LAT_WEIGHT,
            "coarse_lat_std_m": COARSE_LAT_STD_M,
            "coarse_lat_weight": COARSE_LAT_WEIGHT,
            "fine_z_std_m": FINE_Z_STD_M,
            "fine_z_weight": FINE_Z_WEIGHT,
            "coarse_z_std_m": COARSE_Z_STD_M,
            "coarse_z_weight": COARSE_Z_WEIGHT,
            "base_stability_gate_deadzone_rad": BASE_STABILITY_GATE_DEADZONE_RAD,
            "base_stability_gate_scale_rad": BASE_STABILITY_GATE_SCALE_RAD,
            "longitudinal_x_range_m": [LONGITUDINAL_X_MIN_M, LONGITUDINAL_X_MAX_M],
            "longitudinal_scale_m": LONGITUDINAL_SCALE_M,
            "longitudinal_cap": LONGITUDINAL_CAP,
            "longitudinal_weight": LONGITUDINAL_WEIGHT,
        },
        closed_loop_disturbance={
            "bias_x_max_m": float(spec["bias_x_max_m"]),
            "bias_y_max_m": float(spec["bias_y_max_m"]),
            "hold_clearance_range_m": list(spec["hold_clearance_range_m"]),
            "seam_clearance_range_m": list(spec["seam_clearance_range_m"]),
            "sensor_stride": int(spec["sensor_stride"]),
            "latency_steps": list(spec["latency_steps"]),
            "pos_noise_std_m": float(spec["pos_noise_std_m"]),
            "tangent_noise_std_rad": float(spec["tangent_noise_std_rad"]),
            "dropout_prob": float(spec["dropout_prob"]),
        },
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
        profile["rear_geometry"] = "vf1_markerless_d435i_local_line_v1"
    return profile


def validate_environment(cfg) -> None:
    profile = getattr(cfg, "vf1_stage_profile", None)
    if not isinstance(profile, dict) or "stage_key" not in profile:
        raise ValueError("VF1 environment is missing vf1_stage_profile.")
    expected = stage_profile(profile["stage_key"])
    if profile != expected:
        raise ValueError("VF1 stage_profile differs from declared contract.")
    asset_path = Path(cfg.scene.robot.spawn.asset_path)
    if asset_path.name != "b2_ar5_ve1.urdf":
        raise ValueError(f"VF1 requires b2_ar5_ve1.urdf, got {asset_path}")
    urdf_sha = hashlib.sha256(asset_path.read_bytes()).hexdigest()
    if cfg.vd12_geometry_profile.get("urdf_sha256") != urdf_sha:
        raise ValueError("VF1 geometry profile URDF SHA256 mismatch.")
    if getattr(cfg, "vf1_speed_profile", None) != speed_profile():
        raise ValueError("VF1 requires vf1_joint_xy speed profile.")
    for removed in REWARD_LITE_REMOVED:
        if getattr(cfg.rewards, removed, None) is not None:
            raise ValueError(f"VF1 reward-lite must remove {removed}.")
    scale = cfg.actions.JointPositionAction.scale
    if not isinstance(scale, dict) or scale.get("joint[35]") != 0.0:
        raise ValueError("VF1 must lock redundant joints joint3 and joint5 with action scale 0.0.")
    if getattr(cfg.observations.policy, "target_commands", None) is not None:
        raise ValueError("VF1 policy observations must replace open-loop target_commands with ee_line_error.")
    if getattr(cfg.observations.policy, "ee_line_error", None) is None:
        raise ValueError("VF1 policy observations must include closed-loop ee_line_error.")
    for req_term in ("vf1_lat_tracking_fine", "vf1_lat_tracking_coarse", "vf1_z_tracking_fine",
                     "vf1_z_tracking_coarse", "vf1_longitudinal_zone"):
        if getattr(cfg.rewards, req_term, None) is None:
            raise ValueError(f"VF1 requires decoupled closed-loop reward term {req_term!r}.")
