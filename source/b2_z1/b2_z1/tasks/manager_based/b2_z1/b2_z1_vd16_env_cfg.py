"""Independent load/gait-balance candidate on the unchanged VD15 robot."""
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.utils import configclass

from b2_z1.assets.vd16_contract import balance_profile

from .b2_z1_vd15_env_cfg import B2Z1VD15EnvCfg, B2Z1VD15PlayEnvCfg
from .mdp.vd16_rewards import PhysicsRateGaitBalance, gun_load_lateral_penalty


def _configure_vd16(cfg):
    p = balance_profile()
    cfg.rewards.vd16_gun_load_lateral = RewTerm(
        func=gun_load_lateral_penalty, weight=p["gun_lateral_weight"],
        params={"asset_cfg": SceneEntityCfg("robot"), "profile": p, "command_name": "ee_target"})
    feet = cfg.vd15_gait_profile["foot_names"]
    cfg.rewards.vd16_gait_balance_200hz = RewTerm(
        func=PhysicsRateGaitBalance, weight=p["balance_weight"],
        params={"asset_cfg": SceneEntityCfg("robot", body_names=feet, preserve_order=True),
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=feet, preserve_order=True),
                "profile": p, "gait_profile": cfg.vd15_gait_profile, "command_name": "base_velocity"})
    cfg.rewards.vd9_foot_descent_200hz = cfg.rewards.vd9_foot_descent_200hz.replace(weight=p["descent_weight"])
    cfg.rewards.vd11_foot_impact_200hz = cfg.rewards.vd11_foot_impact_200hz.replace(weight=p["impact_weight"])
    cfg.vd16_balance_profile = p


@configclass
class B2Z1VD16EnvCfg(B2Z1VD15EnvCfg):
    vd16_balance_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure_vd16(self)


@configclass
class B2Z1VD16PlayEnvCfg(B2Z1VD15PlayEnvCfg):
    vd16_balance_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure_vd16(self)
