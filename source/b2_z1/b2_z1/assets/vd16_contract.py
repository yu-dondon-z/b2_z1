"""VD16: task-relative gun load alignment and measured gait balance."""
from . import vd15_contract

EXPERIMENT = "b2_z1_vd16_load_balance_amp"


def balance_profile():
    return {
        "version": 1,
        "gun_tip_to_com_m": .55,
        "gun_lateral_deadzone_m": .03,
        "gun_lateral_scale_m": .10,
        "gun_lateral_weight": -2.,
        "balance_weight": -1.,
        "memory_s": 1.5,
        "rate_deadzone_hz": .15,
        "rate_scale_hz": .75,
        "rate_weight": 2.,
        "duty_deadzone": .04,
        "duty_scale": .15,
        "duty_weight": 1.,
        "height_deadzone_m": .004,
        "height_scale_m": .020,
        "height_weight": 1.5,
        "phase_evidence_fraction": .05,
        "roll_deadzone_rad": .01,
        "roll_scale_rad": .05,
        "roll_weight": 1.,
        "straight_lateral_scale_m_s": .10,
        "straight_yaw_scale_rad_s": .25,
        "descent_weight": -4.,
        "impact_weight": -1.,
        "active_after_s": 2.,
        "gun_frame": "actual/commanded tube COM in full base frame; not whole-robot COM",
        "gait_frame": "actual 200Hz contacts; paired FL/FR and RL/RR; no phase clock",
        "turn_gate": "exp(-(vy/.10)^2-(yaw_rate/.25)^2); balance only, not safety",
    }


def validate_environment_profile(cfg):
    vd15_contract.validate_environment_profile(cfg)
    p = balance_profile()
    if cfg.vd16_balance_profile != p:
        raise ValueError("VD16 balance metadata differs from its declared profile")
    for name, function, key in (
        ("vd16_gun_load_lateral", "gun_load_lateral_penalty", "gun_lateral_weight"),
        ("vd16_gait_balance_200hz", "PhysicsRateGaitBalance", "balance_weight"),
    ):
        term = getattr(cfg.rewards, name)
        if term.func.__name__ != function or term.weight != p[key] or term.params["profile"] != p:
            raise ValueError("VD16 actual balance rewards differ from their saved profile")
    gait = cfg.rewards.vd16_gait_balance_200hz.params
    if gait["gait_profile"] != vd15_contract.gait_profile() or gait["command_name"] != "base_velocity":
        raise ValueError("VD16 measured gait source differs from its declared profile")
    for selector in (gait["asset_cfg"], gait["sensor_cfg"]):
        if selector.body_names != vd15_contract.gait_profile()["foot_names"] or not selector.preserve_order:
            raise ValueError("VD16 requires explicit FL/FR/RL/RR foot ordering")
    if gait["asset_cfg"].name != "robot" or gait["sensor_cfg"].name != "contact_forces":
        raise ValueError("VD16 requires actual robot foot and contact sensor measurements")
    gun = cfg.rewards.vd16_gun_load_lateral.params
    if gun["asset_cfg"].name != "robot" or gun["command_name"] != "ee_target":
        raise ValueError("VD16 requires the real robot and existing TCP command")
    if (cfg.rewards.vd9_foot_descent_200hz.weight != p["descent_weight"]
            or cfg.rewards.vd11_foot_impact_200hz.weight != p["impact_weight"]):
        raise ValueError("VD16 requires its declared descent/impact weights")
    for name, expected in (
        ("vd9_foot_descent_200hz", {"band": .12, "speed_limit": .35, "scale": .50, "active_after": 2.}),
        ("vd11_foot_impact_200hz", {"force_limit": 300., "force_scale": 200., "window_s": .05,
                                  "contact_threshold": 10., "airborne_duration": .02, "active_after": 2.}),
    ):
        if any(getattr(cfg.rewards, name).params.get(k) != v for k, v in expected.items()):
            raise ValueError("VD16 changes landing weights, not physical measurement thresholds")


def validate_checkpoint(checkpoint, balance, gait, posture, mount, geometry, *, migration,
                        load_optimizer, restore_curriculum):
    if balance != balance_profile() or not restore_curriculum:
        raise ValueError("VD16 requires its balance profile and full curriculum restoration")
    source = vd15_contract.EXPERIMENT if migration else EXPERIMENT
    if checkpoint.get("training_experiment_name") != source:
        raise ValueError(f"VD16 load requires {source}")
    if migration:
        if load_optimizer:
            raise ValueError("VD15 to VD16 transfers policy/AMP/curriculum, not Adam moments")
    elif not load_optimizer or checkpoint.get("vd16_balance_profile") != balance:
        raise ValueError("VD16 resume requires matching balance rewards and optimizer")
    view = dict(checkpoint, training_experiment_name=vd15_contract.EXPERIMENT)
    vd15_contract.validate_checkpoint(view, gait, posture, mount, geometry, migration=False,
                                     load_optimizer=True, restore_curriculum=True)
