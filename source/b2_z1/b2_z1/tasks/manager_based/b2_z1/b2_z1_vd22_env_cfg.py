"""Isolated VD22 stage tasks, with VD21 policy I/O and its own velocity tuning."""
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.envs.mdp.rewards import track_lin_vel_xy_exp

from b2_z1.assets.vd22_contract import ARM_REWARD_LITE_REMOVED, speed_profile, stage_profile
from .b2_z1_vd21_env_cfg import B2Z1VD21EnvCfg
from .mdp.commands.vd22_staged_command import VD22CurveCommand, VD22ToolCommand
from .mdp.vd21_rewards import PersistentLateralDrift, track_forward_vel_x_exp


def _configure_stage(cfg, stage, *, soft_descent=False, reward_lite=False, move_pct=None):
    p = cfg.vd22_stage_profile = stage_profile(stage, soft_descent=soft_descent, reward_lite=reward_lite, move_pct=move_pct)
    if soft_descent:
        cfg.rewards.vd9_foot_descent_200hz.weight = p["foot_descent_weight"]
    if reward_lite:
        # None keeps these terms out of RewardManager, including their 200 Hz callbacks.
        for name in ARM_REWARD_LITE_REMOVED:
            setattr(cfg.rewards, name, None)
    level = .1 if stage == "track" else 0.
    base = cfg.commands.base_velocity
    base.class_type = VD22CurveCommand
    base.forward_speed = p["forward_speed_mps"]
    base.max_curvature = p["max_curvature_per_m"]
    base.turn_curvature = .75
    base.turn_count_range = (p["turn_count"],) * 2
    base.turn_angle_range = tuple(p["turn_angle_rad"])
    base.turn_start_distance = p["straight_lead_in_m"]
    base.turn_gap_distance = p["turn_gap_m"]
    base.trajectory_curve_offset_scale = base.limit_trajectory_curve_offset_scale = level
    base.curriculum_enabled = False
    base.rel_standing_envs = p["standing_env_fraction"]
    ee = cfg.commands.ee_target
    ee.class_type = VD22ToolCommand
    ee.vd5_ground_transition_steps = 0
    # Rebuild the two inherited velocity terms with VD22's wider lateral
    # tolerance. ``vd21_speed_profile`` deliberately keeps its VD21 value: the
    # VD21 checkpoint provenance check and the inherited VD20/VD14 validators
    # still read it, so VD22's own objective lives in ``vd22_speed_profile``.
    speed = cfg.vd22_speed_profile = speed_profile()
    cfg.rewards.vd21_forward_velocity = RewTerm(
        func=track_forward_vel_x_exp, weight=speed["forward_weight"],
        params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "base_velocity",
                "std": speed["forward_std_mps"]})
    cfg.rewards.vd21_lateral_drift = RewTerm(
        func=PersistentLateralDrift, weight=speed["lateral_weight"],
        params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "base_velocity", "profile": speed})
    cfg.curriculum.curve_curvature_cmd_levels = None
    cfg.curriculum.pos_cmd_levels = None


@configclass
class B2Z1VD22GaitEnvCfg(B2Z1VD21EnvCfg):
    vd22_stage_profile: dict = {}
    vd22_speed_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure_stage(self, "gait")


@configclass
class B2Z1VD22ArmEnvCfg(B2Z1VD21EnvCfg):
    vd22_stage_profile: dict = {}
    vd22_speed_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure_stage(self, "arm")


@configclass
class B2Z1VD22ArmSoftDescentEnvCfg(B2Z1VD21EnvCfg):
    vd22_stage_profile: dict = {}
    vd22_speed_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure_stage(self, "arm", soft_descent=True)


@configclass
class B2Z1VD22ArmRewardLiteEnvCfg(B2Z1VD21EnvCfg):
    vd22_stage_profile: dict = {}
    vd22_speed_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure_stage(self, "arm", reward_lite=True, move_pct=getattr(self, '_move_pct', None))


@configclass
class B2Z1VD22ArmMix25EnvCfg(B2Z1VD22ArmRewardLiteEnvCfg):
    _move_pct = 25


@configclass
class B2Z1VD22ArmMix25XYEnvCfg(B2Z1VD22ArmMix25EnvCfg):
    _xy_std = .5

    def __post_init__(self):
        super().__post_init__()
        p = self.vd22_speed_profile = speed_profile(True, xy_std=self._xy_std)
        self.rewards.vd21_forward_velocity = self.rewards.vd21_lateral_drift = None
        self.rewards.track_lin_vel_xy = RewTerm(func=track_lin_vel_xy_exp, weight=p["weight"],
                                               params=dict(command_name="base_velocity", std=p["std"]))


@configclass
class B2Z1VD22ArmMix25XY20EnvCfg(B2Z1VD22ArmMix25XYEnvCfg):
    _xy_std = .2


@configclass
class B2Z1VD22ArmHoldXY20EnvCfg(B2Z1VD22ArmMix25XY20EnvCfg):
    _move_pct = 0


@configclass
class B2Z1VD22ArmSmallXY20EnvCfg(B2Z1VD22ArmMix25XY20EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.vd22_stage_profile = stage_profile("arm", reward_lite=True, move_pct=25, small_amp=True)


@configclass
class B2Z1VD22Mid25EnvCfg(B2Z1VD22ArmMix25XY20EnvCfg):
    _auto = "mid25"
    def __post_init__(self):
        super().__post_init__()
        self.vd22_stage_profile = stage_profile("arm", reward_lite=True, move_pct=self._move_pct, auto=self._auto)

@configclass
class B2Z1VD22Full25EnvCfg(B2Z1VD22Mid25EnvCfg):
    _auto = "full25"

@configclass
class B2Z1VD22Full50EnvCfg(B2Z1VD22Mid25EnvCfg):
    _auto = "full50"
    _move_pct = 50

@configclass
class B2Z1VD22Full75EnvCfg(B2Z1VD22Mid25EnvCfg):
    _auto = "full75"
    _move_pct = 75

@configclass
class B2Z1VD22ArmMix50EnvCfg(B2Z1VD22ArmRewardLiteEnvCfg):
    _move_pct = 50


@configclass
class B2Z1VD22ArmMix75EnvCfg(B2Z1VD22ArmRewardLiteEnvCfg):
    _move_pct = 75


@configclass
class B2Z1VD22TrackEnvCfg(B2Z1VD21EnvCfg):
    vd22_stage_profile: dict = {}
    vd22_speed_profile: dict = {}

    def __post_init__(self):
        super().__post_init__()
        _configure_stage(self, "track")


@configclass
class B2Z1VD22TrackOnlyEnvCfg(B2Z1VD22TrackEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.vd22_stage_profile = stage_profile("track", seam_only=True)


@configclass
class B2Z1VD22TrackRearFovEnvCfg(B2Z1VD22TrackOnlyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        from .mdp.commands.vd22_rear_command import VD22RearFovCommand
        self.commands.ee_target.class_type = VD22RearFovCommand
        self.vd22_stage_profile = stage_profile("track", seam_only=True, rear_fov=True)
