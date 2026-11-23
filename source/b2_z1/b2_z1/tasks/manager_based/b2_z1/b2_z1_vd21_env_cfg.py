"""VD20 model and objectives except for independent planar velocity terms."""
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.utils import configclass

from b2_z1.assets.vd21_contract import speed_profile
from .b2_z1_vd20_env_cfg import B2Z1VD20EnvCfg, B2Z1VD20PlayEnvCfg
from .mdp.vd21_rewards import PersistentLateralDrift, track_forward_vel_x_exp


def _configure_vd21(cfg):
    p = speed_profile()
    cfg.rewards.track_lin_vel_xy = None
    cfg.rewards.vd21_forward_velocity = RewTerm(
        func=track_forward_vel_x_exp, weight=p["forward_weight"],
        params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "base_velocity", "std": p["forward_std_mps"]},
    )
    cfg.rewards.vd21_lateral_drift = RewTerm(
        func=PersistentLateralDrift, weight=p["lateral_weight"],
        params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "base_velocity", "profile": p},
    )
    cfg.vd21_speed_profile = p


@configclass
class B2Z1VD21EnvCfg(B2Z1VD20EnvCfg):
    vd21_speed_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure_vd21(self)


@configclass
class B2Z1VD21PlayEnvCfg(B2Z1VD20PlayEnvCfg):
    vd21_speed_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure_vd21(self)
