"""Isolated VD14 transfer: correct lateral drift and working-gun yaw together."""
import math

from . import vd14_contract, vd19_contract

EXPERIMENT = "b2_z1_vd20_alignment_amp"


def alignment_profile():
    return {
        "version": 1, "parent_experiment": vd14_contract.EXPERIMENT,
        "forward_std_mps": .2, "lateral_std_mps": .04,
        "yaw_rate_std_radps": .1,
        "linear_tracking_weight": 6., "angular_tracking_weight": 2.5,
        "yaw_deadzone_rad": math.radians(3.),
        "yaw_scale_rad": math.radians(10.), "yaw_cost_cap": 4.,
        "yaw_weight": -.5, "minimum_axis_projection": .05,
        "active_after_s": 2.,
        "yaw_reference": "existing TCP command gun axis in full base XY; rear-facing sign retained",
        "undefined_yaw": "valid desired projection + invalid actual projection costs cap; never a valid zero",
        "velocity_reference": "existing body-frame base_velocity command, including nonzero lateral/turn commands",
        "clearance_profile": vd19_contract.swing_measurement_profile(),
        "unchanged": "VD14 model, drives, commands, observations, AMP/PPO, landing, jitter and posture; VD19 clearance measurement/weight",
    }


def validate_environment_profile(cfg):
    validate_preserved_objectives(cfg)
    p = alignment_profile()
    linear = cfg.rewards.track_lin_vel_xy
    if (linear.func.__name__ != "track_planar_velocity_exp"
            or linear.weight != p["linear_tracking_weight"]
            or linear.params["forward_std"] != p["forward_std_mps"]
            or linear.params["lateral_std"] != p["lateral_std_mps"]
            or linear.params["command_name"] != "base_velocity"
            or linear.params["asset_cfg"].name != "robot"):
        raise ValueError("VD20 actual planar velocity objective differs from the contract")


def validate_preserved_objectives(cfg, *, foot_descent_weight=-2., reward_lite=False):
    """Model, non-planar rewards and yaw checks shared with the VD21 candidate."""
    vd14_contract.validate_environment_profile(cfg, front_width_enabled=not reward_lite)
    p = alignment_profile()
    if cfg.vd20_alignment_profile != p:
        raise ValueError("VD20 alignment profile mismatch")
    for name in ("vd15_gait_profile", "vd16_balance_profile", "vd17_reference_profile",
                 "vd18_tracking_profile", "vd19_refinement_profile"):
        if getattr(cfg, name, None):
            raise ValueError("VD20 requires its own objectives, not another version's profile")
    angular = cfg.rewards.track_ang_vel_z
    if (angular.func.__name__ != "track_ang_vel_z_exp"
            or angular.weight != p["angular_tracking_weight"]
            or angular.params != {"command_name": "base_velocity", "std": p["yaw_rate_std_radps"]}):
        raise ValueError("VD20 actual yaw-rate objective differs from the contract")
    yaw, clearance = cfg.rewards.vd20_working_yaw, cfg.rewards.vd20_swing_clearance_200hz
    if (yaw.func.__name__ != "working_alignment_penalty" or yaw.weight != p["yaw_weight"]
            or yaw.params["profile"] != p or yaw.params["command_name"] != "ee_target"
            or yaw.params["asset_cfg"].name != "robot"):
        raise ValueError("VD20 actual gun objective differs from the contract")
    weights = {
        "arm_deviation": -.1, "end_effector_orientation_error": -.4,
        "vd11_foot_impact_200hz": -.5,
        "vd11_world_tcp_highpass_200hz": -.3,
    }
    if not reward_lite:
        if (clearance is None or clearance.func.__name__ != "PhysicsRateSwingClearance"
                or clearance.weight != p["clearance_profile"]["clearance_weight"]
                or clearance.params["profile"] != p["clearance_profile"]
                or clearance.params["command_name"] != "base_velocity"):
            raise ValueError("VD20 actual clearance objective differs from the contract")
        for key, name in (("asset_cfg", "robot"), ("sensor_cfg", "contact_forces")):
            selector = clearance.params[key]
            if (selector.name != name or selector.body_names != p["clearance_profile"]["foot_names"]
                    or not selector.preserve_order):
                raise ValueError("VD20 requires ordered real FL/FR/RL/RR measurements")
        weights["vd9_foot_descent_200hz"] = foot_descent_weight
    elif clearance is not None or cfg.rewards.vd9_foot_descent_200hz is not None:
        raise ValueError("VD22 reward-lite requires both swing rewards to be absent")
    for name, weight in weights.items():
        term = getattr(cfg.rewards, name)
        if term is None or term.weight != weight:
            raise ValueError(f"VD20 must preserve VD14 {name}")


def validate_checkpoint(checkpoint, cfg, *, migration, load_optimizer, restore_curriculum):
    validate_environment_profile(cfg)
    if not restore_curriculum or load_optimizer == migration:
        raise ValueError("VD20 transfer retains curriculum without Adam; full resume requires Adam")
    source = vd14_contract.EXPERIMENT if migration else EXPERIMENT
    if checkpoint.get("training_experiment_name") != source:
        raise ValueError(f"VD20 load requires {source}")
    if not migration and checkpoint.get("vd20_alignment_profile") != alignment_profile():
        raise ValueError("VD20 resume requires identical alignment objectives")
    # Validate inherited physical/course/AMP state without rewriting the source.
    view = dict(checkpoint, training_experiment_name=vd14_contract.EXPERIMENT)
    vd14_contract.validate_checkpoint(
        view, cfg.vd14_posture_profile, cfg.vd13_mount_profile, cfg.vd12_geometry_profile,
        migration=False, load_optimizer=True, restore_curriculum=True)
