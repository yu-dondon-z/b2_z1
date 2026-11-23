"""VD14-based, isolated clearance / working-yaw fine-tuning contract."""
import math

from . import vd14_contract

EXPERIMENT = "b2_z1_vd19_clearance_heading_amp"


def refinement_profile():
    return {
        "version": 1,
        "parent_experiment": vd14_contract.EXPERIMENT,
        "clearance_target_m": .025,
        "clearance_weight": -.15,
        "foot_names": ["FL_foot", "FR_foot", "RL_foot", "RR_foot"],
        "foot_radius_m": .032,
        "contact_on_n": 10., "contact_off_n": 5.,
        "contact_debounce_s": .01, "minimum_air_s": .04,
        "meaningful_clearance_m": .005,
        "minimum_linear_command_m_s": .1, "minimum_yaw_command_rad_s": .15,
        "active_after_s": 2.,
        "yaw_deadzone_rad": math.radians(10.),
        "yaw_scale_rad": math.radians(20.),
        "yaw_cost_cap": 4., "yaw_weight": -.5,
        "minimum_axis_projection": .05,
        "undefined_yaw": "valid desired projection + invalid actual projection costs cap; never a valid zero",
        "yaw_reference": "existing TCP command axis in base XY; no position or pitch locking",
        "clearance_clock": "200 Hz real contacts; once per >=40ms supported flight touchdown",
        "rhythm": "none; no repeat-step, overdue or imposed-phase cost",
        "unchanged": "VD14 model, defaults, drives, commands, AMP/PPO, landing and jitter objectives",
    }


def swing_measurement_profile():
    # SwingTracker also produces rhythm diagnostics. They are never charged.
    from .vd15_contract import gait_profile
    p = gait_profile()
    own = refinement_profile()
    p.update({key: own[key] for key in own if key in p})
    p["rhythm_weight"] = 0.
    return p


def validate_environment_profile(cfg):
    vd14_contract.validate_environment_profile(cfg)
    p = refinement_profile()
    if cfg.vd19_refinement_profile != p:
        raise ValueError("VD19 refinement profile mismatch")
    for forbidden in ("vd15_gait_profile", "vd16_balance_profile", "vd17_reference_profile", "vd18_tracking_profile"):
        if getattr(cfg, forbidden, None):
            raise ValueError("VD19 inherits VD14, not the VD15--18 objectives")
    clearance, yaw = cfg.rewards.vd19_swing_clearance_200hz, cfg.rewards.vd19_working_yaw
    if (clearance.func.__name__ != "PhysicsRateSwingClearance"
            or clearance.weight != p["clearance_weight"]
            or clearance.params["profile"] != swing_measurement_profile()
            or clearance.params["command_name"] != "base_velocity"
            or yaw.func.__name__ != "working_yaw_penalty" or yaw.weight != p["yaw_weight"]
            or yaw.params["profile"] != p or yaw.params["command_name"] != "ee_target"
            or yaw.params["asset_cfg"].name != "robot"):
        raise ValueError("VD19 actual refinement rewards differ from the saved contract")
    for key, name in (("asset_cfg", "robot"), ("sensor_cfg", "contact_forces")):
        selector = clearance.params[key]
        if selector.name != name or selector.body_names != p["foot_names"] or not selector.preserve_order:
            raise ValueError("VD19 requires ordered real FL/FR/RL/RR measurements")
    for name, weight in {
        "arm_deviation": -.1, "end_effector_orientation_error": -.4,
        "vd9_foot_descent_200hz": -2., "vd11_foot_impact_200hz": -.5,
        "vd11_world_tcp_highpass_200hz": -.3,
    }.items():
        if getattr(cfg.rewards, name).weight != weight:
            raise ValueError(f"VD19 must preserve VD14 {name}")


def validate_checkpoint(checkpoint, cfg, *, migration, load_optimizer, restore_curriculum):
    validate_environment_profile(cfg)
    if not restore_curriculum or (migration and load_optimizer):
        raise ValueError("VD19 transfer restores VD14 curriculum without Adam; resume restores full state")
    source = vd14_contract.EXPERIMENT if migration else EXPERIMENT
    if checkpoint.get("training_experiment_name") != source:
        raise ValueError(f"VD19 load requires {source}")
    if not migration and checkpoint.get("vd19_refinement_profile") != refinement_profile():
        raise ValueError("VD19 resume requires identical refinement objectives")
    # Delegate the complete unchanged mount, geometry, posture, AMP and
    # curriculum checks. This is a temporary validation view, not a relabelled
    # source file or an old policy published as a newly trained VD19.
    view = dict(checkpoint, training_experiment_name=vd14_contract.EXPERIMENT)
    vd14_contract.validate_checkpoint(
        view, cfg.vd14_posture_profile, cfg.vd13_mount_profile, cfg.vd12_geometry_profile,
        migration=False, load_optimizer=True, restore_curriculum=True)
