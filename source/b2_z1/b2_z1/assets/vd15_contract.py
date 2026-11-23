"""Versioned, simulator-independent contract for the VD15 gait candidate."""
from . import vd14_contract

EXPERIMENT = "b2_z1_vd15_swing_rhythm_amp"


def gait_profile():
    return {
        "version": 1,
        "foot_names": ["FL_foot", "FR_foot", "RL_foot", "RR_foot"],
        "foot_radius_m": .032,
        "clearance_target_m": .025,
        "clearance_weight": -1.0,
        "rhythm_weight": -.5,
        "contact_on_n": 10.0,
        "contact_off_n": 5.0,
        "contact_debounce_s": .01,
        "minimum_air_s": .04,
        "meaningful_clearance_m": .005,
        "overdue_after_s": 1.0,
        "overdue_scale_s": .6,
        "minimum_linear_command_m_s": .1,
        "minimum_yaw_command_rad_s": .15,
        "active_after_s": 2.0,
        "clock": "200 Hz measured state/contact; 50 Hz actor",
        "terrain": "flat plane; foot bottom = foot link z - origin z - radius",
        "rhythm": "front/hind left-right exchange; no fixed four-leg order or phase clock",
    }


def validate_environment_profile(cfg):
    vd14_contract.validate_environment_profile(cfg)
    expected = gait_profile()
    if cfg.vd15_gait_profile != expected:
        raise ValueError("VD15 gait metadata differs from the declared profile")
    for name, function, weight in (
        ("vd15_swing_clearance_200hz", "PhysicsRateSwingClearance", "clearance_weight"),
        ("vd15_gait_rhythm_200hz", "PhysicsRateGaitRhythm", "rhythm_weight"),
    ):
        term = getattr(cfg.rewards, name)
        params = term.params
        if (term.func.__name__ != function or term.weight != expected[weight]
                or params["profile"] != expected or params["command_name"] != "base_velocity"):
            raise ValueError("VD15 actual gait rewards differ from their saved profile")
        for selector in (params["asset_cfg"], params["sensor_cfg"]):
            if selector.body_names != expected["foot_names"] or not selector.preserve_order:
                raise ValueError("VD15 requires explicit FL/FR/RL/RR foot ordering")


def validate_checkpoint(checkpoint, gait, posture, mount, geometry, *, migration,
                        load_optimizer, restore_curriculum):
    if gait != gait_profile() or not restore_curriculum:
        raise ValueError("VD15 requires its declared gait profile and full curriculum restoration")
    source = vd14_contract.EXPERIMENT if migration else EXPERIMENT
    if checkpoint.get("training_experiment_name") != source:
        raise ValueError(f"VD15 load requires {source}")
    if migration:
        if load_optimizer:
            raise ValueError("VD14 to VD15 transfers policy/AMP/curriculum, not Adam moments")
    elif not load_optimizer or checkpoint.get("vd15_gait_profile") != gait:
        raise ValueError("VD15 resume requires matching gait rewards and optimizer")
    view = dict(checkpoint, training_experiment_name=vd14_contract.EXPERIMENT)
    vd14_contract.validate_checkpoint(view, posture, mount, geometry, migration=False,
                                     load_optimizer=True, restore_curriculum=True)
