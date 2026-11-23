"""VD14-based alignment correction, isolated from every saved VD19 run."""
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.utils import configclass

from b2_z1.assets.vd20_contract import alignment_profile
from .b2_z1_vd14_env_cfg import B2Z1VD14EnvCfg, B2Z1VD14PlayEnvCfg
from .mdp.vd15_rewards import PhysicsRateSwingClearance
from .mdp.vd20_rewards import track_planar_velocity_exp, working_alignment_penalty


def _configure_vd20(cfg):
    p = alignment_profile()
    cfg.rewards.track_lin_vel_xy = RewTerm(
        func=track_planar_velocity_exp, weight=p["linear_tracking_weight"],
        params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "base_velocity",
                "forward_std": p["forward_std_mps"], "lateral_std": p["lateral_std_mps"]})
    cfg.rewards.track_ang_vel_z = cfg.rewards.track_ang_vel_z.replace(
        params={"command_name": "base_velocity", "std": p["yaw_rate_std_radps"]})
    clearance = p["clearance_profile"]
    cfg.rewards.vd20_swing_clearance_200hz = RewTerm(
        func=PhysicsRateSwingClearance, weight=clearance["clearance_weight"],
        params={"asset_cfg": SceneEntityCfg("robot", body_names=clearance["foot_names"], preserve_order=True),
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=clearance["foot_names"], preserve_order=True),
                "profile": clearance, "command_name": "base_velocity"})
    cfg.rewards.vd20_working_yaw = RewTerm(
        func=working_alignment_penalty, weight=p["yaw_weight"],
        params={"asset_cfg": SceneEntityCfg("robot"), "profile": p, "command_name": "ee_target"})
    cfg.vd20_alignment_profile = p


@configclass
class B2Z1VD20EnvCfg(B2Z1VD14EnvCfg):
    vd20_alignment_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure_vd20(self)


@configclass
class B2Z1VD20PlayEnvCfg(B2Z1VD14PlayEnvCfg):
    vd20_alignment_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure_vd20(self)
