"""Two task-signal corrections, with no additional posture/phase reward terms."""
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.utils import configclass

from b2_z1.assets.vd18_contract import tracking_profile
from . import mdp
from .b2_z1_vd13_env_cfg import B2Z1VD13EnvCfg, B2Z1VD13PlayEnvCfg
from .b2_z1_vd17_env_cfg import VD17RewardsCfg
from .mdp.vd18_rewards import position_command_error_multiscale


@configclass
class VD18RewardsCfg(VD17RewardsCfg):
    track_lin_vel_xy = RewTerm(func=mdp.track_lin_vel_xy_exp, weight=4.5,
                              params={"command_name": "base_velocity", "std": .15})
    end_effector_position_tracking_exp = RewTerm(
        func=position_command_error_multiscale, weight=5.,
        params={"command_name": "ee_target", "fine_std": .1, "coarse_std": .5,
                "fine_fraction": .5, "asset_cfg": SceneEntityCfg("robot", body_names="link06"),
                "base_name": "base_link"})


def _configure(cfg):
    cfg.rewards = VD18RewardsCfg()
    cfg.rewards.vd12_gun_clearance.weight = cfg.vd12_geometry_profile["clearance_reward_weight"]
    cfg.rewards.vd12_geometry_failure.weight = cfg.vd12_geometry_profile["failure_reward_weight"]
    cfg.vd18_tracking_profile = tracking_profile()


@configclass
class B2Z1VD18EnvCfg(B2Z1VD13EnvCfg):
    vd18_tracking_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure(self)


@configclass
class B2Z1VD18PlayEnvCfg(B2Z1VD13PlayEnvCfg):
    vd18_tracking_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure(self)
