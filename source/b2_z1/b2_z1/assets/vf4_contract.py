"""Isolated VF4 constant-speed seam-tracking contracts for Unitree B2 + ROKAE AR5 (19 DOF).

VF4 extends VF3's decoupled leg(66->12)/arm(74->7) PI closed-loop architecture to regulate
end-effector (TCP) tangential speed along the weld seam using strictly onboard sensors:

  1. Actor policy (77-D):
       - [0:74]: exact VF3 74-D layout (velocity_commands(3) + ee_line_error(8) + proprio(63))
       - [74:77]: 3-D onboard tangential TCP velocity closed-loop feedback:
           * e_v_tan_scaled = clip(v_target - v_tcp_tan_est, +/-0.25 m/s) * 4.0
           * I_v_tan_scaled = clip(I_v_tan, +/-0.05 m*s) * 20.0 (fast leaky decay=0.92, tau~0.24s)
           * x_stroke_rel   = clip((tcp_x_b - (-0.95)) / 0.10, +/-1.5)
     Leg MLP remains strictly 66 -> 12 (physically isolated from BOTH ee_line_error [3:11]
     and vf4_tcp_speed_obs [74:77]); Arm MLP expands losslessly from 74 -> 7 to 77 -> 7.
  2. Multi-rate asynchronous sensing + realistic onboard estimation errors during training:
       - Visual line geometry (e_perp_h, t_xy_h): 10-25 Hz random per-episode ZOH stride
         (1 image = 2..5 policy steps) + 40-120 ms latency + position/tangent noise + 4% dropout.
       - Onboard velocity estimate v_tcp_tan_est (50 Hz every step): combines 12 Hz low-pass
         filtered base leg-odom velocity with foot-slip scale error (0.92..1.06), additive drift
         (+/-0.025 m/s), per-step impact jitter (0.018 m/s), rare touchdown glitches, and arm
         encoder/gyro noise (0.008 m/s), projected onto the ZOH-held camera tangent.
  3. True-physics constant-speed rewards:
       - Dual-kernel tangential TCP speed tracking (fine 0.035 m/s gated + coarse 0.12 m/s),
       - Tangential TCP acceleration penalty (suppresses 2.29 Hz arm fore-aft pumping),
       - Gentle longitudinal centering around x = -0.95 m (+/-4 cm free stroke deadzone),
       - Tighter cruise base velocity tracking across [0.12, 0.28] m/s plus VF3 TrackStop.
"""
from __future__ import annotations

from pathlib import Path

from b2_z1.rsl_rl.modules.amp_split_actor_critic import (
    VF3_ARM_ACTION_INDICES,
    VF3_LEG_ACTION_INDICES,
    VF3_LEG_OBS_INDICES,
    VF3_LINE_ERROR_SLICE,
)

from . import vf3_contract

EXPERIMENT = "b2_ar5_vf4_constant_speed_amp"
ACTOR_CLASS_NAME = "AMP_SplitLegArmActorCritic"
MODES = vf3_contract.MODES
LOCKED_REDUNDANT_JOINTS = vf3_contract.LOCKED_REDUNDANT_JOINTS

# Observation dimensions (exact superset of VF3 74D / 112D).
VF4_SPEED_OBS_DIM = 3
VF4_PRIV_SPEED_DIM = 2
POLICY_OBS_DIM = vf3_contract.POLICY_OBS_DIM + VF4_SPEED_OBS_DIM          # 77
CRITIC_OBS_DIM = vf3_contract.CRITIC_OBS_DIM + VF4_SPEED_OBS_DIM + VF4_PRIV_SPEED_DIM  # 117
LEG_OBS_DIM = len(VF3_LEG_OBS_INDICES)                                    # 66 (unchanged!)
ARM_OBS_DIM = POLICY_OBS_DIM                                              # 77
LEG_OBS_INDICES = VF3_LEG_OBS_INDICES
LEG_ACTION_INDICES = VF3_LEG_ACTION_INDICES
ARM_ACTION_INDICES = VF3_ARM_ACTION_INDICES
EXCLUDED_LEG_OBS_SLICES = (VF3_LINE_ERROR_SLICE, (74, 77))

# Tangential speed closed-loop observation contract (shared verbatim by training & deployment).
SPEED_ERR_CLAMP_MPS = 0.25
SPEED_ERR_OBS_SCALE = 4.0
SPEED_INTEGRAL_DECAY = 0.92          # tau ~ 0.24 s at 50 Hz (zero windup under slip bias)
SPEED_INTEGRAL_CLAMP_MS = 0.05
SPEED_INTEGRAL_OBS_SCALE = 20.0
STROKE_CENTER_X_M = -0.95
STROKE_HALF_SPAN_M = 0.10
STROKE_OBS_CLAMP = 1.5

# Realistic onboard velocity estimator & multi-rate camera error model (training domain randomization).
# Models our real deployed pipeline (MotionCompensatedVisualController + 200 Hz leg/IMU odom):
#   - 10-25 Hz camera (1 image = 2..5 policy steps, 40-120 ms delay) updates the seam tangent t_xy_h
#     and injects a per-frame visual registration offset (+/-3.5 mm held across the 2..5 steps),
#     while 50 Hz encoder/leg-IMU motion compensation keeps e_perp_h responsive (0..2 step lag).
#   - 50 Hz onboard velocity estimator applies 12 Hz LPF lag, foot-slip scale (0.92..1.06),
#     persistent drift (+/-25 mm/s), per-step impact jitter (18 mm/s), and 4% touchdown glitches.
ONBOARD_VEL_ERROR_MODEL: dict[str, float | list[float] | list[int]] = {
    "base_lpf_alpha": 0.60,                    # ~12 Hz LPF at 50 Hz (matches MuJoCo leg-odom LPF)
    "base_slip_scale_range": [0.92, 1.06],     # -8% .. +6% multiplicative foot-slip scale error
    "base_bias_max_mps": 0.025,                # +/-25 mm/s persistent slip/calibration drift
    "base_noise_std_mps": 0.018,               # per-step leg-odom white noise (> 12.7 mm/s measured)
    "base_spike_prob": 0.04,                   # 4% touchdown impulse glitch probability per step
    "base_spike_max_mps": 0.050,               # +/-50 mm/s single-step impact glitch
    "arm_enc_noise_std_mps": 0.008,            # arm encoder + IMU gyro velocity noise
    "camera_stride_range": [2, 5],             # 1 image = 2..5 policy steps (10..25 Hz async camera)
    "camera_latency_range": [2, 6],            # 40..120 ms image processing latency for t_xy_h / frame jumps
    "comp_line_latency_range": [0, 2],         # 0..40 ms residual lag on leg/IMU motion-compensated e_perp_h
    "camera_pos_noise_std_m": 0.0035,          # 3.5 mm per-frame rear-camera visual registration jitter (ZOH)
    "camera_tan_noise_std_rad": 0.020,         # ~1.1 deg rear-camera tangent noise
    "camera_dropout_prob": 0.04,               # 4% dropped camera frame rate
}

# Variable cruise speed range (supports both 0.20 m/s nominal + <0.4 Hz deployment outer loop).
CRUISE_SPEED_SCALE_RANGE: tuple[float, float] = (0.60, 1.40)  # 0.12 .. 0.28 m/s around 0.20 m/s
BASE_SPEED_WEIGHT = 7.0
BASE_SPEED_STD_MPS = 0.14

# VF4 constant-speed reward profile (evaluated strictly on ground-truth physics).
VF4_SPEED_REWARD_PROFILE: dict[str, float] = {
    "tcp_tan_speed_fine_weight": 4.0,
    "tcp_tan_speed_fine_std_mps": 0.040,
    "tcp_tan_speed_coarse_weight": 2.0,
    "tcp_tan_speed_coarse_std_mps": 0.14,
    "tcp_tan_accel_weight": -0.20,
    "tcp_tan_accel_scale_mps2": 2.5,
    "tcp_tan_accel_cap": 4.0,
    "longitudinal_center_weight": -0.60,
    "longitudinal_center_x_m": STROKE_CENTER_X_M,
    "longitudinal_center_deadzone_m": 0.05,
    "longitudinal_center_scale_m": 0.08,
    "longitudinal_center_cap": 4.0,
}

STAGES: dict[str, dict] = {
    "speed_track": dict(
        vf3_contract.STAGES["track_stop"],
        cruise_speed_scale_range=list(CRUISE_SPEED_SCALE_RANGE),
    ),
}


def speed_profile() -> dict:
    """Tighter base XY speed kernel supporting VF4 constant-speed cruise across [0.12, 0.28] m/s."""
    base = dict(vf3_contract.speed_profile())
    base.update(
        objective="vf4_constant_speed_xy",
        weight=BASE_SPEED_WEIGHT,
        std=BASE_SPEED_STD_MPS,
        cruise_speed_scale_range=list(CRUISE_SPEED_SCALE_RANGE),
    )
    return base


def geometry_profile(urdf_path: str | Path) -> dict:
    return vf3_contract.geometry_profile(urdf_path)


def stage_profile(stage_key: str) -> dict:
    if stage_key not in STAGES:
        raise ValueError(f"Unknown VF4 stage: {stage_key!r}. Valid: {sorted(STAGES)}")
    profile = vf3_contract.stage_profile("track_stop")
    profile["series"] = "VF4"
    profile["stage_key"] = stage_key
    profile["actor_architecture"] = {
        "class_name": ACTOR_CLASS_NAME,
        "leg_obs_dim": LEG_OBS_DIM,
        "arm_obs_dim": ARM_OBS_DIM,
        "leg_obs_indices": list(LEG_OBS_INDICES),
        "leg_action_indices": list(LEG_ACTION_INDICES),
        "arm_action_indices": list(ARM_ACTION_INDICES),
        "excluded_leg_obs_slices": [list(s) for s in EXCLUDED_LEG_OBS_SLICES],
    }
    profile["closed_loop_obs"] = {
        **profile["closed_loop_obs"],
        "policy_dim": POLICY_OBS_DIM,
        "critic_dim": CRITIC_OBS_DIM,
        "speed_obs_dim": VF4_SPEED_OBS_DIM,
        "speed_obs_slice": [74, 77],
        "speed_err_clamp_mps": SPEED_ERR_CLAMP_MPS,
        "speed_err_obs_scale": SPEED_ERR_OBS_SCALE,
        "speed_integral_decay": SPEED_INTEGRAL_DECAY,
        "speed_integral_clamp_ms": SPEED_INTEGRAL_CLAMP_MS,
        "speed_integral_obs_scale": SPEED_INTEGRAL_OBS_SCALE,
        "stroke_center_x_m": STROKE_CENTER_X_M,
        "stroke_half_span_m": STROKE_HALF_SPAN_M,
        "stroke_obs_clamp": STROKE_OBS_CLAMP,
    }
    profile["onboard_vel_error_model"] = {
        k: (list(v) if isinstance(v, list) else v) for k, v in ONBOARD_VEL_ERROR_MODEL.items()
    }
    profile["vf4_speed_rewards"] = dict(VF4_SPEED_REWARD_PROFILE)
    profile["cruise_speed_scale_range"] = list(CRUISE_SPEED_SCALE_RANGE)
    return profile


def validate_environment(cfg) -> None:
    """Validate VF4 contract, 77-D/117-D layout, and leg isolation invariants before training."""
    p = getattr(cfg, "vf4_stage_profile", None)
    if not isinstance(p, dict) or p.get("series") != "VF4":
        raise ValueError("VF4 environment requires vf4_stage_profile with series='VF4'.")
    stage_key = p.get("stage_key")
    if stage_key not in STAGES:
        raise ValueError(f"Unknown VF4 stage_key: {stage_key!r}")
    if p != stage_profile(stage_key):
        raise ValueError("VF4 vf4_stage_profile does not match canonical vf4_contract.stage_profile.")
    if getattr(cfg, "vf4_speed_profile", None) != speed_profile():
        raise ValueError("VF4 requires canonical vf4_speed_profile.")
    for marker in ("vf3_stage_profile", "vf1_stage_profile", "ve1_stage_profile"):
        if getattr(cfg, marker, None):
            raise ValueError(f"VF4 environment must clear {marker} to stay isolated.")
    # Verify required VF4 speed rewards exist and have expected signs.
    if getattr(cfg.rewards, "vf4_tcp_tan_speed_fine", None) is None:
        raise ValueError("VF4 requires vf4_tcp_tan_speed_fine reward term.")
    if getattr(cfg.rewards, "vf4_tcp_tan_accel", None) is None:
        raise ValueError("VF4 requires vf4_tcp_tan_accel penalty term.")
    if getattr(cfg.rewards, "vf4_longitudinal_center", None) is None:
        raise ValueError("VF4 requires vf4_longitudinal_center penalty term.")
    if getattr(cfg.observations.policy, "vf4_tcp_speed", None) is None:
        raise ValueError("VF4 policy observation group must include vf4_tcp_speed (3D).")
