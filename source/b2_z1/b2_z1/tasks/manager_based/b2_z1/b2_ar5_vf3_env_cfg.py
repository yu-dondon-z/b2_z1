"""Isolated VF3 decoupled leg/arm closed-loop staged environments for Unitree B2 + ROKAE AR5."""
from __future__ import annotations

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from b2_z1.assets.vf3_contract import (
    ARM_AUTO_GATES,
    BASE_ANG_VEL_XY_WEIGHT,
    BASE_HEIGHT_WEIGHT,
    BASE_LIN_VEL_Z_WEIGHT,
    BASE_TILT_WEIGHT,
    FOOT_RESTITUTION_RANGE,
    TERRAIN_RESTITUTION,
    TERRAIN_RESTITUTION_COMBINE_MODE,
    TRACK_STOP_REWARD_PROFILE,
    TRACK_STOP_RSI_PROB,
    TRACK_STOP_STANDING_ENV_FRACTION,
    geometry_profile as vf3_geometry_profile,
    speed_profile as vf3_speed_profile,
    stage_profile as vf3_stage_profile,
)

from .b2_ar5_ve1_env_cfg import B2_FOOT_NAMES
from .b2_ar5_vf1_env_cfg import _configure_vf1
from .b2_z1_vd22_env_cfg import B2Z1VD22GaitEnvCfg
from .mdp.commands.vf3_auto_arm_command import VF3AutoArmCurveCommand, VF3AutoArmLineCommand
from .mdp.commands.vf3_track_stop_command import VF3TrackStopCurveCommand
from .mdp.vf3_arm_curriculum import vf3_arm_auto_levels
from .mdp.vf3_stop_rewards import (
    vf3_stand_four_feet_contact,
    vf3_stand_leg_joint_vel,
    vf3_stand_leg_posture,
    vf3_stand_zero_vel_exp,
)

B2_LEG_JOINTS_ORDERED = [
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
]


def _configure_vf3(cfg, stage_key: str) -> None:
    # 1. Reuse VF1/VF2's verified 74-D PI closed-loop observations, decoupled point-to-line
    # rewards, stability-gated fine tracking, and 19-DOF B2 + AR5 geometry/gait setup.
    if stage_key == "arm_auto":
        base_stage_key = "arm_full75"
    elif stage_key == "track_stop":
        base_stage_key = "track"
    else:
        base_stage_key = stage_key
    _configure_vf1(cfg, base_stage_key)

    # 2. Install isolated VF3 stage, speed, and geometry contracts (clear VF1/VE1 markers).
    p = cfg.vf3_stage_profile = vf3_stage_profile(stage_key)
    speed = cfg.vf3_speed_profile = vf3_speed_profile()
    cfg.vd22_stage_profile = p
    cfg.vd22_speed_profile = speed
    cfg.vd12_geometry_profile = vf3_geometry_profile(cfg.scene.robot.spawn.asset_path)
    cfg.vf1_stage_profile = {}
    cfg.vf1_speed_profile = {}
    cfg.ve1_stage_profile = {}
    cfg.ve1_speed_profile = {}

    # 3. Tighten chassis-flatness regularization to suppress trot bobbing and pitch/roll sway.
    cfg.rewards.base_linear_velocity = cfg.rewards.base_linear_velocity.replace(weight=BASE_LIN_VEL_Z_WEIGHT)
    cfg.rewards.base_angular_velocity = cfg.rewards.base_angular_velocity.replace(weight=BASE_ANG_VEL_XY_WEIGHT)
    cfg.rewards.base_tilt = cfg.rewards.base_tilt.replace(weight=BASE_TILT_WEIGHT)
    cfg.rewards.ve1_base_height = cfg.rewards.ve1_base_height.replace(weight=BASE_HEIGHT_WEIGHT)

    # 4. Activate genuine foot-ground restitution domain randomization (fixes inherited
    # ground restitution_combine_mode='multiply' * 0.0 == 0.0) to bridge PhysX -> MuJoCo contact.
    cfg.scene.terrain.physics_material = cfg.scene.terrain.physics_material.replace(
        restitution_combine_mode=TERRAIN_RESTITUTION_COMBINE_MODE,
        restitution=TERRAIN_RESTITUTION,
    )
    cfg.events.physics_material = cfg.events.physics_material.replace(
        params={
            **cfg.events.physics_material.params,
            "restitution_range": FOOT_RESTITUTION_RANGE,
        },
    )

    # 5. For `arm_auto`, install per-environment terrain-style automatic Stage 2 curriculum.
    if stage_key == "arm_auto":
        cfg.commands.base_velocity.class_type = VF3AutoArmCurveCommand
        cfg.commands.ee_target.class_type = VF3AutoArmLineCommand
        cfg.curriculum.vf3_arm_levels = CurrTerm(
            func=vf3_arm_auto_levels,
            params={
                "max_lat_err_m": float(ARM_AUTO_GATES["max_lat_err_m"]),
                "max_z_err_m": float(ARM_AUTO_GATES["max_z_err_m"]),
                "max_inclination_rad": float(ARM_AUTO_GATES["max_inclination_rad"]),
                "min_eval_steps": int(ARM_AUTO_GATES["min_eval_steps"]),
                "downgrade_on_early_termination": bool(ARM_AUTO_GATES["downgrade_on_early_termination"]),
            },
        )

    # 6. For `track_stop`, install dynamic 0 -> 0.20 -> 0 -> 0.20 startup/decel/standing schedule,
    # 75% stationary four-foot resets (RSI=0.25), and low-speed / zero-speed stabilization rewards.
    if stage_key == "track_stop":
        sr = TRACK_STOP_REWARD_PROFILE
        cfg.reference_state_initialization_prob = float(TRACK_STOP_RSI_PROB)
        cfg.commands.base_velocity.class_type = VF3TrackStopCurveCommand
        cfg.commands.base_velocity.rel_standing_envs = float(TRACK_STOP_STANDING_ENV_FRACTION)
        cfg.rewards.vf3_stand_zero_vel = RewTerm(
            func=vf3_stand_zero_vel_exp,
            weight=float(sr["stand_zero_vel_weight"]),
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "command_name": "base_velocity",
                "std": float(sr["stand_zero_vel_std_mps"]),
                "yaw_scale": float(sr["stand_zero_vel_yaw_scale"]),
                "full_lin_speed": float(sr["stand_zero_vel_full_lin_speed"]),
                "zero_lin_speed": float(sr["stand_zero_vel_zero_lin_speed"]),
            },
        )
        cfg.rewards.vf3_stand_four_feet = RewTerm(
            func=vf3_stand_four_feet_contact,
            weight=float(sr["stand_four_feet_weight"]),
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=B2_FOOT_NAMES, preserve_order=True),
                "command_name": "base_velocity",
                "contact_threshold_n": float(sr["stand_contact_threshold_n"]),
                "air_foot_penalty_scale": float(sr["stand_air_foot_penalty_scale"]),
            },
        )
        cfg.rewards.vf3_stand_leg_vel = RewTerm(
            func=vf3_stand_leg_joint_vel,
            weight=float(sr["stand_leg_vel_weight"]),
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=B2_LEG_JOINTS_ORDERED, preserve_order=True),
                "command_name": "base_velocity",
                "cost_cap": float(sr["stand_leg_vel_cap"]),
            },
        )
        cfg.rewards.vf3_stand_leg_posture = RewTerm(
            func=vf3_stand_leg_posture,
            weight=float(sr["stand_leg_posture_weight"]),
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=B2_LEG_JOINTS_ORDERED, preserve_order=True),
                "command_name": "base_velocity",
                "symmetry_weight": float(sr["stand_leg_posture_sym_weight"]),
                "cost_cap": float(sr["stand_leg_posture_cap"]),
            },
        )


@configclass
class B2AR5VF3BaseEnvCfg(B2Z1VD22GaitEnvCfg):
    ve1_stage_profile: dict = {}
    ve1_speed_profile: dict = {}
    vf1_stage_profile: dict = {}
    vf1_speed_profile: dict = {}
    vf3_stage_profile: dict = {}
    vf3_speed_profile: dict = {}
    _vf3_stage_key: str = "gait"

    def __post_init__(self):
        super().__post_init__()
        _configure_vf3(self, self._vf3_stage_key)


@configclass
class B2AR5VF3GaitEnvCfg(B2AR5VF3BaseEnvCfg):
    _vf3_stage_key: str = "gait"


@configclass
class B2AR5VF3ArmSmall25EnvCfg(B2AR5VF3BaseEnvCfg):
    _vf3_stage_key: str = "arm_small25"


@configclass
class B2AR5VF3ArmMid25EnvCfg(B2AR5VF3BaseEnvCfg):
    _vf3_stage_key: str = "arm_mid25"


@configclass
class B2AR5VF3ArmFull25EnvCfg(B2AR5VF3BaseEnvCfg):
    _vf3_stage_key: str = "arm_full25"


@configclass
class B2AR5VF3ArmFull50EnvCfg(B2AR5VF3BaseEnvCfg):
    _vf3_stage_key: str = "arm_full50"


@configclass
class B2AR5VF3ArmFull75EnvCfg(B2AR5VF3BaseEnvCfg):
    _vf3_stage_key: str = "arm_full75"


@configclass
class B2AR5VF3ArmAutoEnvCfg(B2AR5VF3BaseEnvCfg):
    _vf3_stage_key: str = "arm_auto"


@configclass
class B2AR5VF3TrackEnvCfg(B2AR5VF3BaseEnvCfg):
    _vf3_stage_key: str = "track"


@configclass
class B2AR5VF3TrackStopEnvCfg(B2AR5VF3BaseEnvCfg):
    _vf3_stage_key: str = "track_stop"


@configclass
class B2AR5VF3TrackRearFovEnvCfg(B2AR5VF3BaseEnvCfg):
    _vf3_stage_key: str = "track_rear_fov"
