"""Three-stage command distribution and isolated arm-phase reward ablations."""
from math import radians

from . import vd14_contract, vd20_contract, vd21_contract

EXPERIMENT = "b2_z1_vd22_staged_amp"
STAGES = ("gait", "arm", "track")
MODES = ("hold", "move", "seam")
ARM_SOFT_DESCENT_WEIGHT = -1.
ARM_ABLATION_PARENT_ITERATION = 750
ARM_ABLATION_PARENT_SHA256 = "dd43dcfb11413f65212b9c576efb6c87dbd4ca8f4b135defa787bb8eccfa406b"
ARM_REWARD_LITE_REMOVED = ("vd9_foot_descent_200hz", "vd20_swing_clearance_200hz",
                           "vd14_front_width", "vd12_geometry_failure")


def speed_profile(joint_xy=False, *, xy_std=.5):
    """VD21's separated velocity terms with a wider transient lateral tolerance.

    The 25 mm scale was charging ordinary gait sway: the VD21 run reached 37 % of
    its cost cap while lateral error grew 27 -> 49 mm. Widening the scale and the
    deadzone keeps persistent drift penalised without taxing normal stepping.
    """
    if joint_xy:
        if xy_std not in (.5, .2):
            raise ValueError("Unsupported VD22 XY speed tolerance")
        return dict(objective="vd1_joint_xy", weight=6., std=xy_std)
    return dict(vd21_contract.speed_profile(), lateral_deadzone_mps=.015, lateral_scale_mps=.040)


HOLD500_SHA256 = "31d0b3bcbd390309f1263bebc57ad200982162fa9e16b6f392f63a2fdd9722f5"
TRACK_MID25_PARENT_SHA256 = "13c1984891edb1b7408969f021060f76b2c9afb3601941ab242ea840917dc145"


AUTO_RUNGS = {"mid25": (25, [.01,.03]), "full25": (25,[.02,.06]),
              "full50": (50,[.02,.06]), "full75": (75,[.02,.06])}

def stage_profile(stage, *, soft_descent=False, reward_lite=False, move_pct=None, small_amp=False, auto=None, seam_only=False, rear_fov=False):
    mix = {"gait": (1., 0., 0.), "arm": (.25, .75, 0.), "track": (.20, .15, .65)}
    if stage not in mix:
        raise ValueError(f"Unknown VD22 stage: {stage}")
    if (soft_descent or reward_lite) and stage != "arm":
        raise ValueError("VD22 reward ablations are arm-only")
    if soft_descent and reward_lite:
        raise ValueError("VD22 arm ablations cannot be combined")
    # Track curvature is capped at .5 1/m, not the .75 first drafted or the 1.0
    # VD20/VD21 trained with: at the 0.95 m standoff a 2 m radius keeps the
    # base-frame lateral target at .222 m instead of .418 m at 1.0 (2.8x the
    # +-0.15 m envelope that had a completed IK grid check).
    profile = dict(version=2, stage=stage, modes=list(MODES), probabilities=list(mix[stage]),
                laterality_amplitude_m=[.02, .06], laterality_period_s=[5., 8.], hold_rim_clearance_m=.035,
                forward_speed_mps=.20, max_curvature_per_m=.5 if stage == "track" else 0.,
                turn_angle_rad=[radians(20.), radians(45.)],
                turn_count=2, straight_lead_in_m=1.75, turn_gap_m=1., seam_standoff_m=.95,
                # Standing episodes collect a full forward-velocity score while not
                # moving; only the straight-line gait stage keeps them.
                standing_env_fraction=.20 if stage == "gait" else 0.)
    if seam_only:
        if stage != "track":
            raise ValueError("Seam-only sampling requires track stage")
        profile.update(seam_only=True, probabilities=[0., 0., 1.])
    if rear_fov:
        if not seam_only:
            raise ValueError("Rear FOV requires seam-only tracking")
        profile["rear_geometry"] = "measured_d435i_visible_arc_v1"
    if soft_descent:
        profile["foot_descent_weight"] = ARM_SOFT_DESCENT_WEIGHT
    if reward_lite:
        profile["removed_reward_terms"] = list(ARM_REWARD_LITE_REMOVED)
    if move_pct is not None:
        if not reward_lite or move_pct not in (0, 25, 50, 75):
            raise ValueError('Arm mix requires reward-lite and a declared 0/25/50/75 percentage')
        profile.update(move_pct=move_pct, probabilities=[1-move_pct/100, move_pct/100, 0.])
    if small_amp:
        if move_pct != 25 or not reward_lite:
            raise ValueError("Small-amplitude arm course requires 25% moving episodes")
        profile.update(small_amp=True, laterality_amplitude_m=[.005, .010])
    if auto is not None:
        pct, amp = AUTO_RUNGS[auto]
        if pct != move_pct or small_amp or not reward_lite:
            raise ValueError("Invalid automatic course")
        profile.update(auto=auto, laterality_amplitude_m=amp.copy())
    return profile


def validate_environment(cfg):
    """VD22 owns the lateral tolerance, so VD21's reward check cannot be reused.

    ``cfg.vd21_speed_profile`` deliberately keeps VD21's own values: the inherited
    VD20/VD14 validators and the VD21 checkpoint provenance checks still read it.
    VD22's actual objective lives in ``cfg.vd22_speed_profile``.
    """
    declared = cfg.vd22_stage_profile
    reward_lite = "removed_reward_terms" in declared
    p = stage_profile(declared["stage"], soft_descent="foot_descent_weight" in declared, reward_lite=reward_lite,
                      move_pct=declared.get('move_pct'), small_amp=declared.get('small_amp', False), auto=declared.get('auto'),
                      seam_only=declared.get('seam_only', False), rear_fov='rear_geometry' in declared)
    vd20_contract.validate_preserved_objectives(cfg, foot_descent_weight=p.get("foot_descent_weight", -2.),
                                               reward_lite=reward_lite)
    if reward_lite:
        if cfg.rewards.vd12_geometry_failure is not None:
            raise ValueError("VD22 reward-lite removes only the episode-ending geometry cost")
        guard, margin = cfg.terminations.vd12_gun_exclusion, cfg.rewards.vd12_gun_clearance
        if (guard is None or guard.time_out or guard.func.__name__ != "GunClearanceTermination" or guard.params
                or margin is None or margin.func.__name__ != "GunClearancePenalty" or margin.params
                or margin.weight != cfg.vd12_geometry_profile["clearance_reward_weight"]):
            raise ValueError("VD22 reward-lite must retain geometry termination and clearance margin")
    speed = speed_profile()
    joint_xy = cfg.vd22_speed_profile in (speed_profile(True), speed_profile(True, xy_std=.2))
    if (p.get("move_pct") == 0 or p.get("small_amp") or p.get("auto")) and cfg.vd22_speed_profile != speed_profile(True, xy_std=.2):
        raise ValueError("Hold-only comparison requires the same XY20 objective")
    if joint_xy:
        xy = cfg.rewards.track_lin_vel_xy
        if ((not p.get("auto") and p.get("move_pct") not in (0, 25)) or xy is None or xy.func.__name__ != "track_lin_vel_xy_exp"
                or xy.weight != cfg.vd22_speed_profile["weight"]
                or xy.params != dict(command_name="base_velocity", std=cfg.vd22_speed_profile["std"])
                or cfg.rewards.vd21_forward_velocity is not None or cfg.rewards.vd21_lateral_drift is not None):
            raise ValueError("Invalid VD22 joint XY comparison")
    if (cfg.vd21_speed_profile != vd21_contract.speed_profile() or
            (not joint_xy and (cfg.vd22_speed_profile != speed or cfg.rewards.track_lin_vel_xy is not None))):
        raise ValueError("VD22 requires its own separated planar velocity objectives")
    for name, function, weight, extra in (
        ("vd21_forward_velocity", "track_forward_vel_x_exp", speed["forward_weight"],
         {"std": speed["forward_std_mps"]}),
        ("vd21_lateral_drift", "PersistentLateralDrift", speed["lateral_weight"], {"profile": speed}),
    ):
        if joint_xy:
            break
        term = getattr(cfg.rewards, name)
        if (term.func.__name__ != function or term.weight != weight
                or term.params.get("command_name") != "base_velocity"
                or term.params["asset_cfg"].name != "robot"
                or {k: v for k, v in term.params.items() if k not in ("asset_cfg", "command_name")} != extra):
            raise ValueError(f"VD22 actual reward differs from its profile: {name}")
    base, ee = cfg.commands.base_velocity, cfg.commands.ee_target
    level = float(p["stage"] == "track") * .1
    if (cfg.vd22_stage_profile != p
            or base.class_type.__name__ != "VD22CurveCommand" or ee.class_type.__name__ != (
                "VD22RearFovCommand" if "rear_geometry" in p else "VD22ToolCommand")
            or base.path_type != "turn" or base.forward_speed != p["forward_speed_mps"]
            or base.max_curvature != p["max_curvature_per_m"] or base.turn_curvature != .75
            or base.rel_standing_envs != p["standing_env_fraction"]
            or list(base.turn_count_range) != [p["turn_count"]] * 2
            or list(base.turn_angle_range) != p["turn_angle_rad"]
            or base.turn_start_distance != p["straight_lead_in_m"] or base.turn_gap_distance != p["turn_gap_m"]
            or base.trajectory_curve_offset_scale != level or base.limit_trajectory_curve_offset_scale != level
            or base.curriculum_enabled or ee.curriculum_enabled or ee.vd5_ground_transition_steps != 0
            or ee.vd5_seam_trailing_distance != p["seam_standoff_m"]
            or cfg.curriculum.curve_curvature_cmd_levels is not None or cfg.curriculum.pos_cmd_levels is not None):
        raise ValueError("VD22 actual commands differ from the declared stage")


def validate_checkpoint(checkpoint, cfg, *, transfer, load_optimizer, restore_curriculum, digest=None):
    validate_environment(cfg)
    if load_optimizer == transfer or restore_curriculum == transfer:
        raise ValueError("VD22 transfer resets Adam/course; same-stage resume restores both")
    stage = cfg.vd22_stage_profile["stage"]
    index = STAGES.index(stage)
    soft_descent = "foot_descent_weight" in cfg.vd22_stage_profile
    reward_lite = "removed_reward_terms" in cfg.vd22_stage_profile
    arm_ablation = soft_descent or reward_lite
    source = checkpoint.get("training_experiment_name")
    if checkpoint.get("vd20_alignment_profile") != vd20_contract.alignment_profile():
        raise ValueError("VD22 requires the VD20 alignment checkpoint contract")
    if transfer and index == 0:
        if source == vd20_contract.EXPERIMENT:
            if checkpoint.get("iter") != vd21_contract.PARENT_ITERATION or digest != vd21_contract.PARENT_SHA256:
                raise ValueError("VD22 gait accepts only the reviewed VD20 model_1000 or a reviewed VD21 checkpoint")
        elif source == vd21_contract.EXPERIMENT:
            # Only provenance and completeness are inherited. VD21's own profile
            # check would reject VD22's wider lateral tolerance on purpose.
            if (checkpoint.get("vd21_speed_profile") != vd21_contract.speed_profile()
                    or not checkpoint.get("vd5_curriculum_state")
                    or not isinstance(checkpoint.get("vd21_parent_checkpoint"), dict)):
                raise ValueError("VD22 gait requires a reviewed VD21 checkpoint")
        else:
            raise ValueError("VD22 gait requires a VD20/VD21 starting checkpoint")
    else:
        required_stage = STAGES[index - 1] if transfer and not arm_ablation else stage
        rung = cfg.vd22_stage_profile.get('move_pct')
        small = cfg.vd22_stage_profile.get("small_amp", False)
        previous_rung = 0 if small else {50: 25, 75: 50}.get(rung)
        saved_profile = stage_profile(required_stage, soft_descent=soft_descent and not transfer,
                                      reward_lite=reward_lite and (not transfer or previous_rung is not None),
                                      move_pct=previous_rung if transfer else rung, small_amp=small and not transfer,
                                      seam_only=not transfer and cfg.vd22_stage_profile.get("seam_only", False),
                                      rear_fov=not transfer and "rear_geometry" in cfg.vd22_stage_profile)
        course = checkpoint.get("vd5_curriculum_state") or {}
        auto = cfg.vd22_stage_profile.get("auto")
        if auto:
            idx = list(AUTO_RUNGS).index(auto)
            prev = list(AUTO_RUNGS)[idx-1] if idx else None
            saved_profile = (stage_profile("arm", reward_lite=True, move_pct=AUTO_RUNGS[prev][0] if prev else 25,
                                           small_amp=prev is None, auto=prev)
                             if transfer else cfg.vd22_stage_profile)
        expected_curve_level = .1 if required_stage == "track" else 0.
        expected_speed = speed_profile() if transfer and not small and not auto else cfg.vd22_speed_profile
        # Explicit experimental transfer, not an automatic mid25 promotion.
        if transfer and stage == "track" and digest == TRACK_MID25_PARENT_SHA256:
            saved_profile = stage_profile("arm", reward_lite=True, move_pct=25, auto="mid25")
            expected_speed = speed_profile(True, xy_std=.2)
            if checkpoint.get("iter") != 999:
                raise ValueError("Unexpected mid25 transfer iteration")
        parent = checkpoint.get("vd22_source_checkpoint")
        if (source != EXPERIMENT or checkpoint.get("vd22_stage_profile") != saved_profile
                or checkpoint.get("vd21_speed_profile") != vd21_contract.speed_profile()
                or checkpoint.get("vd22_speed_profile") != expected_speed
                or not isinstance(parent, dict) or not parent):
            raise ValueError(f"VD22 requires a saved {required_stage!r} checkpoint for this operation")
        if small:
            iteration, source_hash = (checkpoint.get("iter"), digest) if transfer else (parent.get("iteration"), parent.get("sha256"))
            if iteration != 500 or source_hash != HOLD500_SHA256:
                raise ValueError("Small-amplitude arm course requires the reviewed hold model_500.pt")
        if arm_ablation and previous_rung is None and not auto:
            if transfer and (checkpoint.get("iter") != ARM_ABLATION_PARENT_ITERATION
                             or digest != ARM_ABLATION_PARENT_SHA256):
                raise ValueError("VD22 arm ablations must start from the reviewed arm model_750.pt")
            if not transfer and (parent.get("experiment") != EXPERIMENT or parent.get("stage") != "arm"
                                 or parent.get("iteration") != ARM_ABLATION_PARENT_ITERATION
                                 or parent.get("sha256") != ARM_ABLATION_PARENT_SHA256):
                raise ValueError("VD22 arm ablation checkpoint is missing the reviewed arm-750 provenance")
        if (course.get("ground_blend") != 1. or course.get("ground_transition_steps") != 0
                or course.get("common_curriculum", {}).get("curve_level") != expected_curve_level):
            raise ValueError("VD22 saved course levels do not match the stage")
    # Reuse the measured model, AMP, and load-completeness checks. Older course
    # state is checked for presence but is never restored across a stage boundary.
    vd14_contract.validate_checkpoint(
        dict(checkpoint, training_experiment_name=vd14_contract.EXPERIMENT),
        cfg.vd14_posture_profile, cfg.vd13_mount_profile, cfg.vd12_geometry_profile,
        migration=False, load_optimizer=True, restore_curriculum=True)
