"""Loosen the trade between forward progress and transient lateral sway, only."""
from . import vd14_contract, vd20_contract

EXPERIMENT = "b2_z1_vd21_split_velocity_amp"
PARENT_ITERATION = 1000
PARENT_SHA256 = "6352c3a22b4e562e34b4629b650a5ec7a43af040d885dae94b5422ae4df14d6e"


def speed_profile():
    parent = vd20_contract.alignment_profile()
    return dict(
        version=1, parent_experiment=vd20_contract.EXPERIMENT, parent_iteration=PARENT_ITERATION,
        parent_sha256=PARENT_SHA256, forward_weight=parent["linear_tracking_weight"],
        forward_std_mps=parent["forward_std_mps"], lateral_weight=-.75,
        lateral_tau_s=.40, lateral_deadzone_mps=.010, lateral_scale_mps=.025,
        lateral_cost_cap=1., active_after_s=parent["active_after_s"],
        lateral_filter="signed body-frame velocity tracking error, updated at actor rate, reset per episode",
    )


def validate_environment_profile(cfg):
    vd20_contract.validate_preserved_objectives(cfg)
    p = speed_profile()
    if cfg.vd21_speed_profile != p or cfg.rewards.track_lin_vel_xy is not None:
        raise ValueError("VD21 requires only its separated planar velocity objectives")
    for name, function, weight, extra in (
        ("vd21_forward_velocity", "track_forward_vel_x_exp", p["forward_weight"],
         {"std": p["forward_std_mps"]}),
        ("vd21_lateral_drift", "PersistentLateralDrift", p["lateral_weight"], {"profile": p}),
    ):
        term = getattr(cfg.rewards, name)
        if (term.func.__name__ != function or term.weight != weight
                or term.params.get("command_name") != "base_velocity"
                or term.params["asset_cfg"].name != "robot"
                or {k: v for k, v in term.params.items() if k not in ("asset_cfg", "command_name")} != extra):
            raise ValueError(f"VD21 actual reward differs from its profile: {name}")


def validate_checkpoint(checkpoint, cfg, *, migration, load_optimizer, restore_curriculum, source_sha256=None):
    validate_environment_profile(cfg)
    if not restore_curriculum or load_optimizer == migration:
        raise ValueError("VD21 migration requires curriculum without Adam; resume requires both")
    if checkpoint.get("vd20_alignment_profile") != vd20_contract.alignment_profile():
        raise ValueError("VD21 requires the inherited VD20 alignment profile")
    if migration:
        if (checkpoint.get("training_experiment_name") != vd20_contract.EXPERIMENT
                or checkpoint.get("iter") != PARENT_ITERATION or source_sha256 != PARENT_SHA256
                or "vd21_speed_profile" in checkpoint):
            raise ValueError("VD21 transfer requires the reviewed VD20 model_1000 checkpoint")
    else:
        parent = checkpoint.get("vd21_parent_checkpoint")
        if (checkpoint.get("training_experiment_name") != EXPERIMENT
                or checkpoint.get("vd21_speed_profile") != speed_profile()
                or not isinstance(parent, dict) or parent.get("experiment") != vd20_contract.EXPERIMENT
                or parent.get("iteration") != PARENT_ITERATION or parent.get("sha256") != PARENT_SHA256):
            raise ValueError("VD21 resume requires identical objectives and VD20 model_1000 provenance")
    view = dict(checkpoint, training_experiment_name=vd14_contract.EXPERIMENT)
    vd14_contract.validate_checkpoint(
        view, cfg.vd14_posture_profile, cfg.vd13_mount_profile, cfg.vd12_geometry_profile,
        migration=False, load_optimizer=True, restore_curriculum=True)
