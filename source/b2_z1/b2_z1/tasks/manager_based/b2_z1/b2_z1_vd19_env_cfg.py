"""Only two soft additions to VD14; no VD15 rhythm / VD16 balance package."""
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.utils import configclass

from b2_z1.assets.vd19_contract import refinement_profile, swing_measurement_profile
from .b2_z1_vd14_env_cfg import B2Z1VD14EnvCfg, B2Z1VD14PlayEnvCfg
from .mdp.vd15_rewards import PhysicsRateSwingClearance
from .mdp.vd19_rewards import working_yaw_penalty


def _configure_vd19(cfg):
    p = refinement_profile()
    cfg.rewards.vd19_swing_clearance_200hz = RewTerm(
        func=PhysicsRateSwingClearance, weight=p["clearance_weight"],
        params={"asset_cfg": SceneEntityCfg("robot", body_names=p["foot_names"], preserve_order=True),
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=p["foot_names"], preserve_order=True),
                "profile": swing_measurement_profile(), "command_name": "base_velocity"})
    cfg.rewards.vd19_working_yaw = RewTerm(
        func=working_yaw_penalty, weight=p["yaw_weight"],
        params={"asset_cfg": SceneEntityCfg("robot"), "profile": p, "command_name": "ee_target"})
    cfg.vd19_refinement_profile = p


@configclass
class B2Z1VD19EnvCfg(B2Z1VD14EnvCfg):
    vd19_refinement_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure_vd19(self)


@configclass
class B2Z1VD19PlayEnvCfg(B2Z1VD14PlayEnvCfg):
    vd19_refinement_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure_vd19(self)
