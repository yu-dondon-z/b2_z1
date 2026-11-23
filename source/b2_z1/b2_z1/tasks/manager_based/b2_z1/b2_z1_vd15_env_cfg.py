"""Gait-only candidate on VD14: no model, drive, actor or AMP change."""
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.utils import configclass

from b2_z1.assets.vd15_contract import gait_profile

from .b2_z1_vd14_env_cfg import B2Z1VD14EnvCfg, B2Z1VD14PlayEnvCfg
from .mdp.vd15_rewards import PhysicsRateGaitRhythm, PhysicsRateSwingClearance


def _configure_vd15(cfg):
    profile = gait_profile()
    params = {
        "asset_cfg": SceneEntityCfg("robot", body_names=profile["foot_names"], preserve_order=True),
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=profile["foot_names"], preserve_order=True),
        "profile": profile,
        "command_name": "base_velocity",
    }
    cfg.rewards.vd15_swing_clearance_200hz = RewTerm(
        func=PhysicsRateSwingClearance, weight=profile["clearance_weight"], params=params)
    cfg.rewards.vd15_gait_rhythm_200hz = RewTerm(
        func=PhysicsRateGaitRhythm, weight=profile["rhythm_weight"], params=params)
    cfg.vd15_gait_profile = profile


@configclass
class B2Z1VD15EnvCfg(B2Z1VD14EnvCfg):
    vd15_gait_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure_vd15(self)


@configclass
class B2Z1VD15PlayEnvCfg(B2Z1VD14PlayEnvCfg):
    vd15_gait_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure_vd15(self)
