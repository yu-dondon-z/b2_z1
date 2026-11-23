"""A clean dual_cmd-derived reward set, retaining the measured gun and workflow.

Do not inherit VD14--16 posture/phase targets.  Even zero-weight callbacks are
removed by replacing the reward container, not by disabling weights in place.
"""
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.utils import configclass

from b2_z1.assets.vd17_contract import reference_profile
from . import mdp
from .b2_z1_vd13_env_cfg import B2Z1VD13EnvCfg, B2Z1VD13PlayEnvCfg
from .mdp.vd11_rewards import PhysicsRateFootImpact, PhysicsRateWorldTCPHighpass
from .mdp.vd12_rewards import GunClearancePenalty, gun_exclusion_failure


@configclass
class VD17RewardsCfg:
    # dual_cmd b64b0fa tracking/regularization, with the actual new-gun TCP.
    track_lin_vel_xy = RewTerm(func=mdp.track_lin_vel_xy_exp, weight=4.5,
                              params={"command_name": "base_velocity", "std": .5})
    track_ang_vel_z = RewTerm(func=mdp.track_ang_vel_z_exp, weight=2.5,
                             params={"command_name": "base_velocity", "std": .5})
    end_effector_position_tracking_exp = RewTerm(
        func=mdp.position_command_error_exp, weight=5.,
        params={"command_name": "ee_target", "std": .1,
                "asset_cfg": SceneEntityCfg("robot", body_names="link06"), "base_name": "base_link"})
    end_effector_orientation_error = RewTerm(
        func=mdp.tcp_gun_axis_command_error, weight=-.2,
        params={"command_name": "ee_target", "asset_cfg": SceneEntityCfg("robot", body_names="link06")})
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-3.)
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-.5)
    arm_deviation = RewTerm(func=mdp.joint_deviation_l1, weight=-.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[f"joint{i}" for i in range(1, 7)])})
    feet_slide = RewTerm(func=mdp.feet_slide, weight=-1., params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot")})
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-.01)
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1.25e-5)
    joint_power = RewTerm(func=mdp.power_penalty, weight=-2.5e-5,
                          params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")})
    action_smoothness = RewTerm(func=mdp.smoothness, weight=-.01)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.)
    undesired_contacts = RewTerm(func=mdp.uncontacts, weight=-1., params={
        "threshold": 1., "sensor_cfg": SceneEntityCfg("contact_forces", body_names="link06")})
    # One measured tool-motion objective replaces upstream's old-link stability
    # and all historical flange/arm-speed/load-alignment combinations.
    vd11_world_tcp_highpass_200hz = RewTerm(func=PhysicsRateWorldTCPHighpass, weight=-.2, params={
        "asset_cfg": SceneEntityCfg("robot"), "base_name": "base_link", "cutoff": 1.,
        "deadzone": .001, "scale": .005, "lateral_weight": 2., "active_after": 2.})
    # Retain measured impact, but no pre-contact descent/swing/phase targets.
    vd11_foot_impact_200hz = RewTerm(func=PhysicsRateFootImpact, weight=-.5, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True),
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True),
        "contact_threshold": 10., "airborne_duration": .02, "window_s": .05,
        "force_limit": 300., "force_scale": 200., "active_after": 2.})
    tool_support_force = RewTerm(func=mdp.tool_support_force, weight=-2., params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names="link06"),
        "deadzone": 5., "force_scale": 100., "duration_s": .1})
    vd12_gun_clearance = RewTerm(func=GunClearancePenalty, weight=-1.)
    vd12_geometry_failure = RewTerm(func=gun_exclusion_failure, weight=-100.)


def _configure(cfg):
    cfg.rewards = VD17RewardsCfg()
    # Use the existing geometry's actual safety weights, not an invented rule.
    cfg.rewards.vd12_gun_clearance.weight = cfg.vd12_geometry_profile["clearance_reward_weight"]
    cfg.rewards.vd12_geometry_failure.weight = cfg.vd12_geometry_profile["failure_reward_weight"]
    cfg.vd17_reference_profile = reference_profile()


@configclass
class B2Z1VD17EnvCfg(B2Z1VD13EnvCfg):
    vd17_reference_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure(self)


@configclass
class B2Z1VD17PlayEnvCfg(B2Z1VD13PlayEnvCfg):
    vd17_reference_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure(self)
