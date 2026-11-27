"""Isolated VE1 staged training environments for Unitree B2 + ROKAE AR5-5_07R-W4C4A2 (19 DOF)."""
from __future__ import annotations

from isaaclab.envs.mdp.rewards import track_lin_vel_xy_exp
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
import isaaclab.sim as sim_utils
from isaaclab.utils import configclass

from b2_z1.assets.unitree import B2_AR5_VE1_CFG
from b2_z1.assets.vd15_contract import gait_profile as vd15_gait_profile
from b2_z1.assets.vd16_contract import balance_profile as vd16_balance_profile
from b2_z1.assets.ve1_contract import (
    ARM_JOINT_VELOCITY_WEIGHT,
    BASE_ANG_VEL_XY_WEIGHT,
    BASE_HEIGHT_DEADZONE_M,
    BASE_HEIGHT_SCALE_M,
    BASE_HEIGHT_TARGET_M,
    BASE_HEIGHT_WEIGHT,
    BASE_LIN_VEL_Z_WEIGHT,
    BASE_TILT_DEADZONE_RAD,
    BASE_TILT_SCALE_RAD,
    BASE_TILT_WEIGHT,
    COARSE_EE_STD_M,
    COARSE_EE_WEIGHT,
    FINE_EE_STD_M,
    FINE_EE_WEIGHT,
    GAIT_AIR_TIME_EXPONENT,
    GAIT_AIR_TIME_MIN_S,
    GAIT_AIR_TIME_TARGET_S,
    GAIT_AIR_TIME_WEIGHT,
    GAIT_DIAGONAL_NON_DIAG_PENALTY,
    GAIT_DIAGONAL_SYNC_WEIGHT,
    GAIT_RHYTHM_WEIGHT,
    GAIT_SWING_CLEARANCE_TARGET_M,
    GAIT_SWING_CLEARANCE_WEIGHT,
    GUN_LOAD_LATERAL_DEADZONE_M,
    GUN_LOAD_LATERAL_SCALE_M,
    GUN_LOAD_LATERAL_WEIGHT,
    LATERAL_ARM_VELOCITY_WEIGHT,
    REWARD_LITE_REMOVED,
    TCP_HIGHPASS_CAP,
    TCP_HIGHPASS_LATERAL_WEIGHT,
    TCP_HIGHPASS_SCALE_M,
    TCP_HIGHPASS_WEIGHT,
    geometry_profile as ve1_geometry_profile,
    speed_profile as ve1_speed_profile,
    stage_profile as ve1_stage_profile,
)
from .b2_z1_vd22_env_cfg import B2Z1VD22GaitEnvCfg
from .mdp.commands.vd22_staged_command import VD22CurveCommand, VD22ToolCommand
from .mdp.vd15_rewards import PhysicsRateGaitRhythm
from .mdp.vd16_rewards import gun_load_lateral_penalty
from .mdp.ve1_rewards import (
    CappedPhysicsRateWorldTCPHighpass,
    ve1_base_height_penalty,
    ve1_diagonal_trot_sync,
    ve1_feet_air_time,
    ve1_foot_swing_clearance,
    ve1_lateral_arm_velocity,
)

ARM_JOINTS_7 = [f"joint{i}" for i in range(1, 8)]
B2_FOOT_NAMES = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]


def _configure_ve1(cfg, stage_key: str) -> None:
    # 1. Switch articulation to VE1 B2 + ROKAE AR5-5_07R-W4C4A2 (19 DOF) and lock
    # redundant roll joints (joint3, joint5) to 0 rad via zero action scale so only
    # the 5 orthogonal working arm DOFs (J1, J2, J4, J6, J7) move.
    cfg.scene.robot = B2_AR5_VE1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    cfg.vd5_nominal_base_height_m = float(cfg.scene.robot.init_state.pos[2])
    cfg.actions.JointPositionAction = cfg.actions.JointPositionAction.replace(
        scale={
            ".*_hip_joint": 0.25,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
            "joint[12467]": 0.25,
            "joint[35]": 0.0,
        },
    )

    # 2. Remap all Z1 6-DOF / link06 references to AR5 7-DOF / ar5_link7.
    cfg.events.reset_arm_joints = cfg.events.reset_arm_joints.replace(
        params={**cfg.events.reset_arm_joints.params, "asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS_7)},
    )
    cfg.rewards.end_effector_position_tracking_exp = cfg.rewards.end_effector_position_tracking_exp.replace(
        weight=FINE_EE_WEIGHT,
        params={
            **cfg.rewards.end_effector_position_tracking_exp.params,
            "asset_cfg": SceneEntityCfg("robot", body_names="ar5_link7"),
            "std": FINE_EE_STD_M,
        },
    )
    # Coarse TCP tracking basin bridges the 0.54 m high-clearance spawn down to the 0.05 m
    # working height where the fine std=0.03 m kernel otherwise has vanishing gradient.
    cfg.rewards.end_effector_position_tracking_coarse = cfg.rewards.end_effector_position_tracking_exp.replace(
        weight=COARSE_EE_WEIGHT,
        params={**cfg.rewards.end_effector_position_tracking_exp.params, "std": COARSE_EE_STD_M},
    )
    cfg.rewards.end_effector_orientation_error = cfg.rewards.end_effector_orientation_error.replace(
        params={**cfg.rewards.end_effector_orientation_error.params, "asset_cfg": SceneEntityCfg("robot", body_names="ar5_link7")},
    )
    for flange_term in ("flange_position_residual", "flange_linear_velocity_residual", "flange_angular_velocity_residual"):
        term = getattr(cfg.rewards, flange_term, None)
        if term is not None:
            setattr(cfg.rewards, flange_term, term.replace(params={**term.params, "flange_name": "ar5_link7"}))
    cfg.rewards.arm_joint_velocity = cfg.rewards.arm_joint_velocity.replace(
        weight=ARM_JOINT_VELOCITY_WEIGHT,
        params={
            **cfg.rewards.arm_joint_velocity.params,
            "asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS_7),
            "expected_num_joints": 7,
        },
    )
    # Tight 6 mm 200 Hz world TCP high-pass with lateral emphasis (3x) and upper cap (25)
    # so >6 mm lateral gun sway is firmly damped without ever triggering vloss explosions.
    if getattr(cfg.rewards, "vd11_world_tcp_highpass_200hz", None) is not None:
        cfg.rewards.vd11_world_tcp_highpass_200hz = RewTerm(
            func=CappedPhysicsRateWorldTCPHighpass,
            weight=TCP_HIGHPASS_WEIGHT,
            params={
                **cfg.rewards.vd11_world_tcp_highpass_200hz.params,
                "scale": TCP_HIGHPASS_SCALE_M,
                "lateral_weight": TCP_HIGHPASS_LATERAL_WEIGHT,
                "cost_cap": TCP_HIGHPASS_CAP,
            },
        )
    # Stronger angular-velocity damping specifically on lateral sway axes (joint1, joint7)
    # to eliminate stride-coupled gun wagging while keeping Stage 2 slow periodic sweeps free.
    cfg.rewards.ve1_lateral_arm_velocity = RewTerm(
        func=ve1_lateral_arm_velocity,
        weight=LATERAL_ARM_VELOCITY_WEIGHT,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["joint1", "joint7"])},
    )
    # Explicit 1.1 m rod lateral-COM alignment relative to commanded gun axis (locks gun
    # to center in Stage 1 hold and follows commanded lateral seam in Stage 2/3).
    ve1_gun_p = dict(
        vd16_balance_profile(),
        gun_lateral_deadzone_m=GUN_LOAD_LATERAL_DEADZONE_M,
        gun_lateral_scale_m=GUN_LOAD_LATERAL_SCALE_M,
        gun_lateral_weight=GUN_LOAD_LATERAL_WEIGHT,
    )
    cfg.rewards.ve1_gun_load_lateral = RewTerm(
        func=gun_load_lateral_penalty,
        weight=GUN_LOAD_LATERAL_WEIGHT,
        params={"asset_cfg": SceneEntityCfg("robot"), "profile": ve1_gun_p, "command_name": "ee_target"},
    )
    # Suppress low-frequency vertical body bobbing and pitch/roll sway so the chassis
    # tracks the ~3 mm flat AMP b2_forward profile while holding the 35 mm rim clearance.
    cfg.rewards.base_linear_velocity = cfg.rewards.base_linear_velocity.replace(weight=BASE_LIN_VEL_Z_WEIGHT)
    cfg.rewards.base_angular_velocity = cfg.rewards.base_angular_velocity.replace(weight=BASE_ANG_VEL_XY_WEIGHT)
    if getattr(cfg.rewards, "base_tilt", None) is not None:
        cfg.rewards.base_tilt = cfg.rewards.base_tilt.replace(
            weight=BASE_TILT_WEIGHT,
            params={
                **cfg.rewards.base_tilt.params,
                "deadzone": BASE_TILT_DEADZONE_RAD,
                "scale": BASE_TILT_SCALE_RAD,
            },
        )
    cfg.rewards.ve1_base_height = RewTerm(
        func=ve1_base_height_penalty,
        weight=BASE_HEIGHT_WEIGHT,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "target_height_m": BASE_HEIGHT_TARGET_M,
            "deadzone_m": BASE_HEIGHT_DEADZONE_M,
            "scale_m": BASE_HEIGHT_SCALE_M,
        },
    )
    cfg.rewards.arm_deviation = cfg.rewards.arm_deviation.replace(
        params={**cfg.rewards.arm_deviation.params, "asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS_7)},
    )
    cfg.rewards.undesired_contacts = cfg.rewards.undesired_contacts.replace(
        params={**cfg.rewards.undesired_contacts.params, "sensor_cfg": SceneEntityCfg("contact_forces", body_names="ar5_link7")},
    )
    cfg.rewards.tool_support_force = cfg.rewards.tool_support_force.replace(
        params={**cfg.rewards.tool_support_force.params, "sensor_cfg": SceneEntityCfg("contact_forces", body_names="ar5_link7")},
    )
    cfg.terminations.base_contact = cfg.terminations.base_contact.replace(
        params={
            **cfg.terminations.base_contact.params,
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["base_link", ".*_hip", ".*_thigh", ".*_calf", "ar5_link[1-6]"],
            ),
        },
    )
    cfg.terminations.tool_support = cfg.terminations.tool_support.replace(
        params={**cfg.terminations.tool_support.params, "sensor_cfg": SceneEntityCfg("contact_forces", body_names="ar5_link7")},
    )

    # 3. Apply VE1 whole-rod clearance contract (pinned to b2_ar5_ve1.urdf, 20 mm soft margin).
    cfg.vd12_geometry_profile = ve1_geometry_profile(cfg.scene.robot.spawn.asset_path)

    # 4. Apply VD22's proven reward-lite + joint XY speed objective (weight=6.0, std=0.20 m/s).
    for removed in REWARD_LITE_REMOVED:
        setattr(cfg.rewards, removed, None)
    speed = cfg.ve1_speed_profile = ve1_speed_profile()
    cfg.rewards.vd21_forward_velocity = None
    cfg.rewards.vd21_lateral_drift = None
    cfg.rewards.track_lin_vel_xy = RewTerm(
        func=track_lin_vel_xy_exp,
        weight=speed["weight"],
        params={"command_name": "base_velocity", "std": speed["std"]},
    )
    # Simplified non-conflicting gait stack: diagonal 2-foot trot sync (+1 diag / -0.5 stall),
    # linear nonnegative air-time (pulls 60 ms -> 200-240 ms), swing height, and light repeat guard.
    # Removed noisy multi-term PhysicsRateGaitBalance which trapped the policy in 78% all-4 stance.
    cfg.rewards.ve1_feet_air_time = RewTerm(
        func=ve1_feet_air_time,
        weight=GAIT_AIR_TIME_WEIGHT,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=B2_FOOT_NAMES, preserve_order=True),
            "command_name": "base_velocity",
            "min_air_s": GAIT_AIR_TIME_MIN_S,
            "target_air_s": GAIT_AIR_TIME_TARGET_S,
            "exponent": GAIT_AIR_TIME_EXPONENT,
        },
    )
    cfg.rewards.ve1_diagonal_trot_sync = RewTerm(
        func=ve1_diagonal_trot_sync,
        weight=GAIT_DIAGONAL_SYNC_WEIGHT,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=B2_FOOT_NAMES, preserve_order=True),
            "command_name": "base_velocity",
            "non_diag_penalty": GAIT_DIAGONAL_NON_DIAG_PENALTY,
        },
    )
    cfg.rewards.ve1_foot_swing_clearance = RewTerm(
        func=ve1_foot_swing_clearance,
        weight=GAIT_SWING_CLEARANCE_WEIGHT,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=B2_FOOT_NAMES, preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=B2_FOOT_NAMES, preserve_order=True),
            "command_name": "base_velocity",
            "target_clearance_m": GAIT_SWING_CLEARANCE_TARGET_M,
        },
    )
    ve1_rhythm_p = dict(vd15_gait_profile(), rhythm_weight=GAIT_RHYTHM_WEIGHT)
    cfg.rewards.ve1_gait_rhythm_200hz = RewTerm(
        func=PhysicsRateGaitRhythm,
        weight=GAIT_RHYTHM_WEIGHT,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=B2_FOOT_NAMES, preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=B2_FOOT_NAMES, preserve_order=True),
            "profile": ve1_rhythm_p,
            "command_name": "base_velocity",
        },
    )

    # 5. Configure stage command distribution (reusing VD22CurveCommand / VD22ToolCommand / VD22RearFovCommand).
    p = cfg.ve1_stage_profile = ve1_stage_profile(stage_key)
    # Keep vd22_stage_profile synced because VD22CurveCommand reads env.cfg.vd22_stage_profile.
    cfg.vd22_stage_profile = p
    cfg.vd22_speed_profile = speed
    cfg.episode_length_s = float(p["episode_length_s"])
    path_duration = cfg.episode_length_s + 1.0
    level = 0.1 if p["stage"] == "track" else 0.0
    base = cfg.commands.base_velocity
    base.class_type = VD22CurveCommand
    base.resampling_time_range = (path_duration, path_duration)
    base.trajectory_num_points = 256 if p["stage"] == "track" else 192
    base.forward_speed = p["forward_speed_mps"]
    base.max_curvature = p["max_curvature_per_m"]
    base.turn_curvature = p["turn_curvature_per_m"]
    base.turn_count_range = (p["turn_count"],) * 2
    base.turn_angle_range = tuple(p["turn_angle_rad"])
    base.turn_start_distance = p["straight_lead_in_m"]
    base.turn_gap_distance = p["turn_gap_m"]
    base.trajectory_curve_offset_scale = base.limit_trajectory_curve_offset_scale = level
    base.curriculum_enabled = False
    base.rel_standing_envs = p["standing_env_fraction"]
    # High-contrast glowing orange-red ground-truth seam strip (active when debug_vis=True in GUI).
    base.ground_curve_width = 0.055
    base.ground_curve_thickness = 0.006
    base.ground_curve_z_offset = 0.004
    base.ground_curve_visualizer_cfg = base.ground_curve_visualizer_cfg.replace(
        markers={
            "ground_curve": sim_utils.CuboidCfg(
                size=(1.0, 1.0, 1.0),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(1.0, 0.18, 0.02),
                    emissive_color=(0.75, 0.12, 0.0),
                    roughness=0.25,
                ),
            )
        }
    )

    ee = cfg.commands.ee_target
    if "rear_geometry" in p:
        from .mdp.commands.vd22_rear_command import VD22RearFovCommand
        ee.class_type = VD22RearFovCommand
    else:
        ee.class_type = VD22ToolCommand
    ee.vd5_seam_trailing_distance = p["seam_standoff_m"]
    ee.vd5_ground_transition_steps = 0
    cfg.curriculum.curve_curvature_cmd_levels = None
    cfg.curriculum.pos_cmd_levels = None

    # Clear inherited Z1-only contract markers so VE1 stays cleanly isolated from VD13-22 guards.
    cfg.vd13_mount_profile = {}
    cfg.vd14_posture_profile = {}
    cfg.vd20_alignment_profile = {}
    cfg.vd21_speed_profile = {}


@configclass
class B2AR5VE1BaseEnvCfg(B2Z1VD22GaitEnvCfg):
    ve1_stage_profile: dict = {}
    ve1_speed_profile: dict = {}
    _ve1_stage_key: str = "gait"

    def __post_init__(self):
        super().__post_init__()
        _configure_ve1(self, self._ve1_stage_key)


@configclass
class B2AR5VE1GaitEnvCfg(B2AR5VE1BaseEnvCfg):
    _ve1_stage_key: str = "gait"


@configclass
class B2AR5VE1ArmSmall25EnvCfg(B2AR5VE1BaseEnvCfg):
    _ve1_stage_key: str = "arm_small25"


@configclass
class B2AR5VE1ArmMid25EnvCfg(B2AR5VE1BaseEnvCfg):
    _ve1_stage_key: str = "arm_mid25"


@configclass
class B2AR5VE1ArmFull25EnvCfg(B2AR5VE1BaseEnvCfg):
    _ve1_stage_key: str = "arm_full25"


@configclass
class B2AR5VE1ArmFull50EnvCfg(B2AR5VE1BaseEnvCfg):
    _ve1_stage_key: str = "arm_full50"


@configclass
class B2AR5VE1ArmFull75EnvCfg(B2AR5VE1BaseEnvCfg):
    _ve1_stage_key: str = "arm_full75"


@configclass
class B2AR5VE1TrackEnvCfg(B2AR5VE1BaseEnvCfg):
    _ve1_stage_key: str = "track"


@configclass
class B2AR5VE1TrackRearFovEnvCfg(B2AR5VE1BaseEnvCfg):
    _ve1_stage_key: str = "track_rear_fov"
