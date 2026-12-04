"""Isolated VF4 constant-speed decoupled leg/arm closed-loop environment for B2 + ROKAE AR5."""
from __future__ import annotations

from isaaclab.envs.mdp.rewards import track_lin_vel_xy_exp
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from b2_z1.assets.vf1_contract import BASE_STABILITY_GATE_DEADZONE_RAD, BASE_STABILITY_GATE_SCALE_RAD
from b2_z1.assets.vf4_contract import (
    VF4_SPEED_REWARD_PROFILE,
    geometry_profile as vf4_geometry_profile,
    speed_profile as vf4_speed_profile,
    stage_profile as vf4_stage_profile,
)

from . import mdp
from .b2_ar5_vf1_env_cfg import VF1PolicyCfg
from .b2_ar5_vf3_env_cfg import _configure_vf3
from .b2_z1_vd22_env_cfg import B2Z1VD22GaitEnvCfg
from .mdp.commands.vf4_speed_command import VF4SpeedCurveCommand, VF4SpeedLineCommand
from .mdp.observations import vf1_privileged_line_state, vf4_privileged_speed_state, vf4_tcp_speed_obs
from .mdp.vf4_velocity_rewards import (
    vf4_longitudinal_center_penalty,
    vf4_tcp_tan_accel_penalty,
    vf4_tcp_tan_speed_tracking_exp,
)


@configclass
class VF4PolicyCfg(VF1PolicyCfg):
    """77-D policy obs: exact VF3 74-D layout + 3-D 50 Hz onboard tangential TCP speed feedback."""

    vf4_tcp_speed = ObsTerm(
        func=vf4_tcp_speed_obs,
        clip=(-100, 100),
        params={"command_name": "ee_target"},
    )


@configclass
class VF4CriticCfg(VF4PolicyCfg):
    """117-D critic with exact policy prefix [0:77] + 38-D VF1 privileged [77:115] + 2-D speed priv [115:117]."""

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
    vf4_privileged_speed = ObsTerm(
        func=vf4_privileged_speed_state,
        clip=(-100, 100),
        params={"command_name": "ee_target"},
    )


def _configure_vf4(cfg, stage_key: str) -> None:
    # 1. Start from VF3 TrackStop (decoupled split actor, Sim2Sim flatness, restitution DR,
    #    smooth 0 -> 0.20 -> 0 -> 0.20 startup/decel/4-foot standstill).
    _configure_vf3(cfg, "track_stop")

    # 2. Switch Policy & Critic to 77-D / 117-D constant-speed observation layouts.
    cfg.observations.policy = VF4PolicyCfg()
    cfg.observations.critic = VF4CriticCfg()

    # 3. Install isolated VF4 contracts and clear predecessor markers.
    p = cfg.vf4_stage_profile = vf4_stage_profile(stage_key)
    speed = cfg.vf4_speed_profile = vf4_speed_profile()
    cfg.vd22_stage_profile = p
    cfg.vd22_speed_profile = speed
    cfg.vd12_geometry_profile = vf4_geometry_profile(cfg.scene.robot.spawn.asset_path)
    cfg.vf3_stage_profile = {}
    cfg.vf3_speed_profile = {}
    cfg.vf1_stage_profile = {}
    cfg.vf1_speed_profile = {}
    cfg.ve1_stage_profile = {}
    cfg.ve1_speed_profile = {}

    # 4. Install multi-rate constant-speed curve + onboard-error-aware TCP speed commands.
    cfg.commands.base_velocity.class_type = VF4SpeedCurveCommand
    cfg.commands.ee_target.class_type = VF4SpeedLineCommand

    # 5. Tighten base cruise velocity tracking across [0.12, 0.28] m/s.
    cfg.rewards.track_lin_vel_xy = RewTerm(
        func=track_lin_vel_xy_exp,
        weight=float(speed["weight"]),
        params={"command_name": "base_velocity", "std": float(speed["std"])},
    )

    # 6. Add true-physics tangential TCP constant-speed, acceleration damping, and stroke-center rewards.
    sr = VF4_SPEED_REWARD_PROFILE
    cfg.rewards.vf4_tcp_tan_speed_fine = RewTerm(
        func=vf4_tcp_tan_speed_tracking_exp,
        weight=float(sr["tcp_tan_speed_fine_weight"]),
        params={
            "command_name": "ee_target",
            "std": float(sr["tcp_tan_speed_fine_std_mps"]),
            "use_stability_gate": True,
            "gate_deadzone_rad": BASE_STABILITY_GATE_DEADZONE_RAD,
            "gate_scale_rad": BASE_STABILITY_GATE_SCALE_RAD,
        },
    )
    cfg.rewards.vf4_tcp_tan_speed_coarse = RewTerm(
        func=vf4_tcp_tan_speed_tracking_exp,
        weight=float(sr["tcp_tan_speed_coarse_weight"]),
        params={
            "command_name": "ee_target",
            "std": float(sr["tcp_tan_speed_coarse_std_mps"]),
            "use_stability_gate": False,
        },
    )
    cfg.rewards.vf4_tcp_tan_accel = RewTerm(
        func=vf4_tcp_tan_accel_penalty,
        weight=float(sr["tcp_tan_accel_weight"]),
        params={
            "command_name": "ee_target",
            "scale_mps2": float(sr["tcp_tan_accel_scale_mps2"]),
            "cost_cap": float(sr["tcp_tan_accel_cap"]),
        },
    )
    cfg.rewards.vf4_longitudinal_center = RewTerm(
        func=vf4_longitudinal_center_penalty,
        weight=float(sr["longitudinal_center_weight"]),
        params={
            "command_name": "ee_target",
            "x_center_m": float(sr["longitudinal_center_x_m"]),
            "deadzone_m": float(sr["longitudinal_center_deadzone_m"]),
            "scale_m": float(sr["longitudinal_center_scale_m"]),
            "cost_cap": float(sr["longitudinal_center_cap"]),
        },
    )


@configclass
class B2AR5VF4BaseEnvCfg(B2Z1VD22GaitEnvCfg):
    ve1_stage_profile: dict = {}
    ve1_speed_profile: dict = {}
    vf1_stage_profile: dict = {}
    vf1_speed_profile: dict = {}
    vf3_stage_profile: dict = {}
    vf3_speed_profile: dict = {}
    vf4_stage_profile: dict = {}
    vf4_speed_profile: dict = {}
    _vf4_stage_key: str = "speed_track"

    def __post_init__(self):
        super().__post_init__()
        _configure_vf4(self, self._vf4_stage_key)


@configclass
class B2AR5VF4SpeedTrackEnvCfg(B2AR5VF4BaseEnvCfg):
    _vf4_stage_key: str = "speed_track"
