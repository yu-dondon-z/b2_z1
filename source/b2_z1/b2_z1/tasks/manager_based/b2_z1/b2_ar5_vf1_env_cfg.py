"""Isolated VF1 closed-loop point-to-line staged environments for Unitree B2 + ROKAE AR5."""
from __future__ import annotations

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from b2_z1.assets.vf1_contract import (
    BASE_STABILITY_GATE_DEADZONE_RAD,
    BASE_STABILITY_GATE_SCALE_RAD,
    COARSE_LAT_STD_M,
    COARSE_LAT_WEIGHT,
    COARSE_Z_STD_M,
    COARSE_Z_WEIGHT,
    FINE_LAT_STD_M,
    FINE_LAT_WEIGHT,
    FINE_Z_STD_M,
    FINE_Z_WEIGHT,
    LONGITUDINAL_CAP,
    LONGITUDINAL_SCALE_M,
    LONGITUDINAL_WEIGHT,
    LONGITUDINAL_X_MAX_M,
    LONGITUDINAL_X_MIN_M,
    geometry_profile as vf1_geometry_profile,
    speed_profile as vf1_speed_profile,
    stage_profile as vf1_stage_profile,
)
from . import mdp
from .b2_ar5_ve1_env_cfg import _configure_ve1
from .b2_z1_vd22_env_cfg import B2Z1VD22GaitEnvCfg
from .mdp.commands.vf1_line_command import VF1RearFovLineCommand, VF1SeamLineCommand
from .mdp.observations import vf1_ee_line_error, vf1_privileged_line_state
from .mdp.vf1_rewards import (
    vf1_lateral_line_tracking_exp,
    vf1_longitudinal_zone_penalty,
    vf1_vertical_clearance_tracking_exp,
)


@configclass
class VF1PolicyCfg(ObsGroup):
    """74-D closed-loop policy observations (replaces 7D open-loop target_commands with 8D PI ee_line_error)."""

    velocity_commands = ObsTerm(
        func=mdp.generated_commands,
        clip=(-100, 100),
        params={"command_name": "base_velocity"},
    )
    ee_line_error = ObsTerm(
        func=vf1_ee_line_error,
        clip=(-100, 100),
        params={"command_name": "ee_target"},
    )
    base_ang_vel = ObsTerm(
        func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100), noise=Unoise(n_min=-0.2, n_max=0.2)
    )
    projected_gravity = ObsTerm(
        func=mdp.projected_gravity, clip=(-100, 100), noise=Unoise(n_min=-0.05, n_max=0.05)
    )
    joint_pos_rel = ObsTerm(
        func=mdp.joint_pos_rel, clip=(-100, 100), noise=Unoise(n_min=-0.01, n_max=0.01)
    )
    joint_vel_rel = ObsTerm(
        func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100), noise=Unoise(n_min=-1.5, n_max=1.5)
    )
    actions = ObsTerm(func=mdp.last_action, clip=(-100, 100))

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class VF1CriticCfg(VF1PolicyCfg):
    """112-D asymmetric critic observations (74D policy + 32D robot priv + 6D true line/bias state)."""

    base_lin_vel = ObsTerm(
        func=mdp.base_lin_vel, clip=(-100, 100), noise=Unoise(n_min=-0.1, n_max=0.1)
    )
    joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100, 100))
    base_external_force = ObsTerm(
        func=mdp.base_external_force,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="base_link")},
        scale=0.1,
        clip=(-100, 100),
    )
    ee_link0_rel_pose = ObsTerm(func=mdp.end_effector_relative_pose)
    vf1_privileged_line_state = ObsTerm(
        func=vf1_privileged_line_state,
        clip=(-100, 100),
        params={"command_name": "ee_target"},
    )


def _configure_vf1(cfg, stage_key: str) -> None:
    # 1. Start from VE1's verified 19-DOF B2 + ROKAE AR5 robot, actuators, gait, and clearance setup.
    _configure_ve1(cfg, stage_key)

    # 2. Switch Policy & Critic observation groups to VF1's 74-D / 112-D closed-loop layouts.
    cfg.observations.policy = VF1PolicyCfg()
    cfg.observations.critic = VF1CriticCfg()

    # 3. Install VF1 stage, speed, and geometry contracts (keep vd22_stage_profile synced for VD22CurveCommand).
    p = cfg.vf1_stage_profile = vf1_stage_profile(stage_key)
    speed = cfg.vf1_speed_profile = vf1_speed_profile()
    cfg.vd22_stage_profile = p
    cfg.vd22_speed_profile = speed
    cfg.vd12_geometry_profile = vf1_geometry_profile(cfg.scene.robot.spawn.asset_path)
    # Clear VE1-only contract markers so VF1 remains cleanly isolated.
    cfg.ve1_stage_profile = {}
    cfg.ve1_speed_profile = {}

    # 4. Replace open-loop 3D point tracking rewards with decoupled closed-loop point-to-line rewards.
    # Fine terms are gated by chassis tilt stability (chassis stability > gait > fine arm tracking);
    # coarse basin terms stay ungated to guarantee smooth recovery from any initial posture.
    cfg.rewards.end_effector_position_tracking_exp = None
    cfg.rewards.end_effector_position_tracking_coarse = None
    cfg.rewards.vf1_lat_tracking_fine = RewTerm(
        func=vf1_lateral_line_tracking_exp,
        weight=FINE_LAT_WEIGHT,
        params={
            "command_name": "ee_target",
            "std": FINE_LAT_STD_M,
            "use_stability_gate": True,
            "gate_deadzone_rad": BASE_STABILITY_GATE_DEADZONE_RAD,
            "gate_scale_rad": BASE_STABILITY_GATE_SCALE_RAD,
        },
    )
    cfg.rewards.vf1_lat_tracking_coarse = RewTerm(
        func=vf1_lateral_line_tracking_exp,
        weight=COARSE_LAT_WEIGHT,
        params={"command_name": "ee_target", "std": COARSE_LAT_STD_M, "use_stability_gate": False},
    )
    cfg.rewards.vf1_z_tracking_fine = RewTerm(
        func=vf1_vertical_clearance_tracking_exp,
        weight=FINE_Z_WEIGHT,
        params={
            "command_name": "ee_target",
            "std": FINE_Z_STD_M,
            "use_stability_gate": True,
            "gate_deadzone_rad": BASE_STABILITY_GATE_DEADZONE_RAD,
            "gate_scale_rad": BASE_STABILITY_GATE_SCALE_RAD,
        },
    )
    cfg.rewards.vf1_z_tracking_coarse = RewTerm(
        func=vf1_vertical_clearance_tracking_exp,
        weight=COARSE_Z_WEIGHT,
        params={"command_name": "ee_target", "std": COARSE_Z_STD_M, "use_stability_gate": False},
    )
    cfg.rewards.vf1_longitudinal_zone = RewTerm(
        func=vf1_longitudinal_zone_penalty,
        weight=LONGITUDINAL_WEIGHT,
        params={
            "command_name": "ee_target",
            "x_min_m": LONGITUDINAL_X_MIN_M,
            "x_max_m": LONGITUDINAL_X_MAX_M,
            "scale_m": LONGITUDINAL_SCALE_M,
            "cost_cap": LONGITUDINAL_CAP,
        },
    )

    # 5. Install VF1 closed-loop point-to-line command generator.
    ee = cfg.commands.ee_target
    if "rear_geometry" in p:
        ee.class_type = VF1RearFovLineCommand
    else:
        ee.class_type = VF1SeamLineCommand
    ee.vd5_seam_trailing_distance = p["seam_standoff_m"]
    ee.vd5_ground_transition_steps = 0


@configclass
class B2AR5VF1BaseEnvCfg(B2Z1VD22GaitEnvCfg):
    ve1_stage_profile: dict = {}
    ve1_speed_profile: dict = {}
    vf1_stage_profile: dict = {}
    vf1_speed_profile: dict = {}
    _vf1_stage_key: str = "gait"

    def __post_init__(self):
        super().__post_init__()
        _configure_vf1(self, self._vf1_stage_key)


@configclass
class B2AR5VF1GaitEnvCfg(B2AR5VF1BaseEnvCfg):
    _vf1_stage_key: str = "gait"


@configclass
class B2AR5VF1ArmSmall25EnvCfg(B2AR5VF1BaseEnvCfg):
    _vf1_stage_key: str = "arm_small25"


@configclass
class B2AR5VF1ArmMid25EnvCfg(B2AR5VF1BaseEnvCfg):
    _vf1_stage_key: str = "arm_mid25"


@configclass
class B2AR5VF1ArmFull25EnvCfg(B2AR5VF1BaseEnvCfg):
    _vf1_stage_key: str = "arm_full25"


@configclass
class B2AR5VF1ArmFull50EnvCfg(B2AR5VF1BaseEnvCfg):
    _vf1_stage_key: str = "arm_full50"


@configclass
class B2AR5VF1ArmFull75EnvCfg(B2AR5VF1BaseEnvCfg):
    _vf1_stage_key: str = "arm_full75"


@configclass
class B2AR5VF1TrackEnvCfg(B2AR5VF1BaseEnvCfg):
    _vf1_stage_key: str = "track"


@configclass
class B2AR5VF1TrackRearFovEnvCfg(B2AR5VF1BaseEnvCfg):
    _vf1_stage_key: str = "track_rear_fov"
