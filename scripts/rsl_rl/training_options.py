"""Small, simulator-independent helpers for training launch and checkpoint loading."""

from pathlib import Path


CURRICULUM_EXPERIMENTS = {
    "b2_z1_vd2_curve_amp", "b2_z1_vd3_curve_amp", "b2_z1_vd4_front_calibrated_amp",
    "b2_z1_vd5_world_seam_amp",
    "b2_z1_vd5_startup_amp",
    "b2_z1_vd6_smooth_amp",
    "b2_z1_vd7_tcp_amp",
    "b2_z1_vd8_roll_landing_amp",
    "b2_z1_vd9_physics_rate_amp",
    "b2_z1_vd10_hollow_gun_amp",
    "b2_z1_vd11_motion_quality_amp",
    "b2_z1_vd12_geometry_guard_amp",
    "b2_z1_vd13_mount75_amp",
    "b2_z1_vd14_posture_amp",
    "b2_z1_vd15_swing_rhythm_amp",
    "b2_z1_vd16_load_balance_amp",
    "b2_z1_vd17_amp_reference",
    "b2_z1_vd18_dense_tracking_amp",
    "b2_z1_vd19_clearance_heading_amp",
    "b2_z1_vd20_alignment_amp",
    "b2_z1_vd21_split_velocity_amp",
    "b2_z1_vd22_staged_amp",
    "b2_ar5_ve1_staged_amp",
    "b2_ar5_vf1_closed_loop_amp",
    "b2_ar5_vf3_split_closed_loop_amp",
    "b2_ar5_vf4_constant_speed_amp",
}


def load_training_checkpoint(runner, env, experiment_name, resume_path=None,
                             warm_start=None, legacy_curriculum=None, startup_from=None,
                             vd6_from=None, vd7_from=None, vd8_from=None, vd9_from=None,
                             vd9_warm_start=None, vd10_from=None, vd11_from=None, vd12_from=None, vd13_from=None,
                             vd14_from=None, vd15_from=None, vd16_from=None, vd17_from=None,
                             vd19_from=None, vd20_from=None, vd21_from=None, vd22_from=None,
                             ve1_from=None, vf1_from=None, vf3_from=None, vf4_from=None):
    old_modes = (warm_start, startup_from, vd6_from, vd7_from, vd8_from, vd9_from,
                 vd9_warm_start, vd10_from, vd11_from, vd12_from, vd13_from, vd14_from,
                 vd15_from, vd16_from, legacy_curriculum)
    if vf4_from is not None and experiment_name != "b2_ar5_vf4_constant_speed_amp":
        raise ValueError("--vf4-from requires the VF4 experiment")
    if experiment_name == "b2_ar5_vf4_constant_speed_amp":
        if (any(value is not None for value in (*old_modes, vd17_from, vd19_from, vd20_from, vd21_from, vd22_from, ve1_from, vf1_from, vf3_from))
                or (resume_path and vf4_from is not None) or vf4_from == ""):
            raise ValueError("VF4 accepts fresh start, same-stage --resume, or VF3/VF4 warm-start --vf4-from")
        if resume_path:
            runner.load(resume_path, load_optimizer=True, restore_curriculum=True)
            env.reset()
        elif vf4_from:
            runner.load(vf4_from, load_optimizer=False, restore_curriculum=False)
            runner.current_learning_iteration = 0
            env.reset()
        return
    if vf3_from is not None and experiment_name != "b2_ar5_vf3_split_closed_loop_amp":
        raise ValueError("--vf3-from requires the VF3 experiment")
    if experiment_name == "b2_ar5_vf3_split_closed_loop_amp":
        if (any(value is not None for value in (*old_modes, vd17_from, vd19_from, vd20_from, vd21_from, vd22_from, ve1_from, vf1_from, vf4_from))
                or (resume_path and vf3_from is not None) or vf3_from == ""):
            raise ValueError("VF3 accepts fresh start, same-stage --resume, or cross-stage/VE1 warm-start --vf3-from")
        if resume_path:
            runner.load(resume_path, load_optimizer=True, restore_curriculum=True)
            env.reset()
        elif vf3_from:
            runner.load(vf3_from, load_optimizer=False, restore_curriculum=False)
            runner.current_learning_iteration = 0
            env.reset()
        return
    if vf1_from is not None and experiment_name != "b2_ar5_vf1_closed_loop_amp":
        raise ValueError("--vf1-from requires the VF1 experiment")
    if experiment_name == "b2_ar5_vf1_closed_loop_amp":
        if (any(value is not None for value in (*old_modes, vd17_from, vd19_from, vd20_from, vd21_from, vd22_from, ve1_from, vf3_from))
                or (resume_path and vf1_from is not None) or vf1_from == ""):
            raise ValueError("VF1 accepts fresh start, same-stage --resume, or cross-stage/VE1 warm-start --vf1-from")
        if resume_path:
            runner.load(resume_path, load_optimizer=True, restore_curriculum=True)
            env.reset()
        elif vf1_from:
            runner.load(vf1_from, load_optimizer=False, restore_curriculum=False)
            runner.current_learning_iteration = 0
            env.reset()
        return
    if ve1_from is not None and experiment_name != "b2_ar5_ve1_staged_amp":
        raise ValueError("--ve1-from requires the VE1 experiment")
    if experiment_name == "b2_ar5_ve1_staged_amp":
        if (any(value is not None for value in (*old_modes, vd17_from, vd19_from, vd20_from, vd21_from, vd22_from, vf1_from, vf3_from))
                or (resume_path and ve1_from is not None) or ve1_from == ""):
            raise ValueError("VE1 accepts fresh start, same-stage --resume, or cross-stage --ve1-from")
        if resume_path:
            runner.load(resume_path, load_optimizer=True, restore_curriculum=True)
            env.reset()
        elif ve1_from:
            runner.load(ve1_from, load_optimizer=False, restore_curriculum=False)
            runner.current_learning_iteration = 0
            env.reset()
        return
    if vd22_from is not None and experiment_name != "b2_z1_vd22_staged_amp":
        raise ValueError("--vd22-from requires the VD22 experiment")
    if experiment_name == "b2_z1_vd22_staged_amp":
        if (any(value is not None for value in (*old_modes, vd17_from, vd19_from, vd20_from, vd21_from))
                or bool(resume_path) == bool(vd22_from) or vd22_from == ""):
            raise ValueError("VD22 requires exactly one of stage transfer or same-stage resume")
        if resume_path:
            runner.load(resume_path, load_optimizer=True, restore_curriculum=True)
        else:
            runner.load(vd22_from, load_optimizer=False, restore_curriculum=False, migrate_vd22=True)
        env.reset()
        return
    if vd21_from is not None and experiment_name != "b2_z1_vd21_split_velocity_amp":
        raise ValueError("--vd21-from requires the VD21 experiment")
    if experiment_name == "b2_z1_vd21_split_velocity_amp":
        if (any(value is not None for value in (*old_modes, vd17_from, vd19_from, vd20_from))
                or bool(resume_path) == bool(vd21_from) or vd21_from == ""):
            raise ValueError("VD21 requires exactly one of reviewed VD20 transfer or same-version full resume")
        if resume_path:
            runner.load(resume_path, load_optimizer=True, restore_curriculum=True)
        else:
            runner.load(vd21_from, load_optimizer=False, restore_curriculum=True, migrate_vd21=True)
        env.reset()
        return
    if vd20_from is not None and experiment_name != "b2_z1_vd20_alignment_amp":
        raise ValueError("--vd20-from requires the VD20 experiment")
    if experiment_name == "b2_z1_vd20_alignment_amp":
        if (any(value is not None for value in (*old_modes, vd17_from, vd19_from))
                or (resume_path and vd20_from is not None)):
            raise ValueError("VD20 accepts only VD14 transfer or same-version full resume")
        if resume_path:
            runner.load(resume_path, load_optimizer=True, restore_curriculum=True)
            env.reset()
        elif vd20_from:
            runner.load(vd20_from, load_optimizer=False, restore_curriculum=True, migrate_vd20=True)
            runner.current_learning_iteration = 0
            env.reset()
        return
    if vd19_from is not None and experiment_name != "b2_z1_vd19_clearance_heading_amp":
        raise ValueError("--vd19-from requires the VD19 experiment")
    if experiment_name == "b2_z1_vd19_clearance_heading_amp":
        if (any(value is not None for value in (*old_modes, vd17_from))
                or (resume_path and vd19_from is not None)):
            raise ValueError("VD19 accepts only VD14 transfer or same-version full resume")
        if resume_path:
            runner.load(resume_path, load_optimizer=True, restore_curriculum=True)
            env.reset()
        elif vd19_from:
            runner.load(vd19_from, load_optimizer=False, restore_curriculum=True, migrate_vd19=True)
            runner.current_learning_iteration = 0
            env.reset()
        return
    if experiment_name == "b2_z1_vd18_dense_tracking_amp":
        if any(value is not None for value in (*old_modes, vd17_from)):
            raise ValueError("VD18 accepts only fresh training or same-version full resume")
        if resume_path:
            runner.load(resume_path, load_optimizer=True, restore_curriculum=True)
            env.reset()
        return
    if vd17_from is not None and (experiment_name != "b2_z1_vd17_amp_reference"
                                  or resume_path or any(v is not None for v in old_modes)):
        raise ValueError("VD17 reference source is exclusive, including explicit fresh start")
    if experiment_name == "b2_z1_vd17_amp_reference":
        if any(v is not None for v in old_modes):
            raise ValueError("VD17 accepts only its reference source, same-version resume or fresh training")
        if resume_path:
            runner.load(resume_path, load_optimizer=True, restore_curriculum=True)
            env.reset()
        elif vd17_from:
            runner.load(vd17_from, load_optimizer=False, restore_curriculum=False)
            runner.current_learning_iteration = 0
            env.reset()
        return
    other_modes = (resume_path, warm_start, startup_from, vd6_from, vd7_from, vd8_from,
                   vd9_from, vd9_warm_start, vd10_from, vd11_from)
    if vd16_from is not None and (any(other_modes) or any(value is not None for value in (
            vd12_from, vd13_from, vd14_from, vd15_from))):
        raise ValueError("VD16 load mode is exclusive, including explicit fresh start")
    if vd16_from is not None and experiment_name != "b2_z1_vd16_load_balance_amp":
        raise ValueError("VD16 source requires the VD16 experiment")
    if experiment_name == "b2_z1_vd16_load_balance_amp" and (
            any(other_modes[1:]) or any(value is not None for value in (
                vd12_from, vd13_from, vd14_from, vd15_from)) or legacy_curriculum is not None):
        raise ValueError("VD16 accepts only --vd16-from, same-version resume, or fresh training")
    if vd15_from is not None and (any(other_modes) or vd12_from is not None
                                  or vd13_from is not None or vd14_from is not None):
        raise ValueError("VD15 load mode is exclusive, including explicit fresh start")
    if vd15_from is not None and experiment_name != "b2_z1_vd15_swing_rhythm_amp":
        raise ValueError("VD15 source requires the VD15 experiment")
    if experiment_name == "b2_z1_vd15_swing_rhythm_amp" and (
            any(other_modes[1:]) or vd12_from is not None or vd13_from is not None
            or vd14_from is not None or legacy_curriculum is not None):
        raise ValueError("VD15 accepts only --vd15-from, same-version resume, or fresh training")
    if vd14_from is not None and (any(other_modes) or vd12_from is not None or vd13_from is not None):
        raise ValueError("VD14 load mode is exclusive, including explicit fresh start")
    if vd14_from is not None and experiment_name != "b2_z1_vd14_posture_amp":
        raise ValueError("VD14 source requires the VD14 experiment")
    if experiment_name == "b2_z1_vd14_posture_amp" and (
            any(other_modes[1:]) or vd12_from is not None or vd13_from is not None
            or legacy_curriculum is not None):
        raise ValueError("VD14 accepts only --vd14-from, same-version resume, or fresh training")
    if vd13_from is not None and (any(other_modes) or vd12_from is not None):
        raise ValueError('VD13 load mode is exclusive, including explicit fresh start')
    if vd13_from is not None and experiment_name != 'b2_z1_vd13_mount75_amp':
        raise ValueError('VD13 source requires the VD13 experiment')
    if experiment_name == 'b2_z1_vd13_mount75_amp' and (
            any(other_modes[1:]) or vd12_from is not None or legacy_curriculum is not None):
        raise ValueError('VD13 accepts only VD12 warm start, same-version resume, or fresh training')
    if sum(bool(value) for value in (resume_path, warm_start, startup_from, vd6_from, vd7_from,
                                     vd8_from, vd9_from, vd9_warm_start, vd10_from, vd11_from,
                                     vd12_from)) > 1:
        raise ValueError("Checkpoint load modes are mutually exclusive")
    if vd12_from is not None:
        if any((resume_path, warm_start, startup_from, vd6_from, vd7_from, vd8_from, vd9_from,
                vd9_warm_start, vd10_from, vd11_from)):
            raise ValueError("Checkpoint load modes are mutually exclusive, including explicit VD12 fresh start")
        if experiment_name != "b2_z1_vd12_geometry_guard_amp":
            raise ValueError("VD12 warm start requires experiment_name=b2_z1_vd12_geometry_guard_amp")
    if experiment_name == "b2_z1_vd12_geometry_guard_amp":
        if any((warm_start, startup_from, vd6_from, vd7_from, vd8_from, vd9_from,
                vd9_warm_start, vd10_from, vd11_from)) or legacy_curriculum is not None:
            raise ValueError("VD12 accepts only --vd12-from, a same-version resume, or fresh training")
    if vd16_from:
        runner.load(vd16_from, load_optimizer=False, restore_curriculum=True, migrate_vd16=True)
        runner.current_learning_iteration = 0
        env.reset()
    elif vd15_from:
        runner.load(vd15_from, load_optimizer=False, restore_curriculum=True, migrate_vd15=True)
        runner.current_learning_iteration = 0
        env.reset()
    elif vd14_from:
        # Same mount/commands: retain the learned task curriculum, but begin a
        # new reward experiment without importing Adam moments or iteration.
        runner.load(vd14_from, load_optimizer=False, restore_curriculum=True, migrate_vd14=True)
        runner.current_learning_iteration = 0
        env.reset()
    elif vd13_from:
        runner.load(vd13_from, load_optimizer=False, restore_curriculum=False, migrate_vd13=True)
        runner.current_learning_iteration = 0
        env.reset()
    elif vd12_from:
        # The measured-tube actor and AMP transfer, not the old optimizer,
        # iteration or ground-target curriculum. Re-learn the high-to-ground
        # transition with the new conservative whole-gun exclusion rule.
        runner.load(vd12_from, load_optimizer=False, restore_curriculum=False, migrate_vd12=True)
        runner.current_learning_iteration = 0
        env.reset()
    elif vd11_from:
        if experiment_name != 'b2_z1_vd11_motion_quality_amp':
            raise ValueError('VD11 warm start requires experiment_name=b2_z1_vd11_motion_quality_amp')
        # Preserve the measured-tube geometry/startup profile and ground level,
        # but never import VD10's optimizer or iteration into the new objective.
        runner.load(vd11_from, load_optimizer=False, restore_curriculum=True, migrate_vd11=True)
        runner.current_learning_iteration = 0
        env.reset()
    elif vd10_from:
        if experiment_name != 'b2_z1_vd10_hollow_gun_amp':
            raise ValueError('VD10 warm start requires experiment_name=b2_z1_vd10_hollow_gun_amp')
        runner.load(vd10_from, load_optimizer=False, restore_curriculum=False)
        runner.current_learning_iteration = 0
        env.reset()
    elif vd9_warm_start:
        if experiment_name != 'b2_z1_vd9_physics_rate_amp':
            raise ValueError('VD9 warm start requires experiment_name=b2_z1_vd9_physics_rate_amp')
        runner.load(vd9_warm_start, load_optimizer=False, restore_curriculum=False)
        runner.current_learning_iteration = 0
        env.reset()
    elif vd9_from:
        if experiment_name != 'b2_z1_vd9_physics_rate_amp':
            raise ValueError('VD9 warm start requires experiment_name=b2_z1_vd9_physics_rate_amp')
        runner.load(vd9_from, load_optimizer=False, restore_curriculum=True, migrate_vd9=True)
        runner.current_learning_iteration = 0
        env.reset()
    elif vd8_from:
        if experiment_name != 'b2_z1_vd8_roll_landing_amp':
            raise ValueError('VD8 migration requires experiment_name=b2_z1_vd8_roll_landing_amp')
        runner.load(vd8_from, restore_curriculum=True, migrate_vd8=True)
        env.reset()
    elif vd7_from:
        if experiment_name != 'b2_z1_vd7_tcp_amp':
            raise ValueError('VD7 migration requires experiment_name=b2_z1_vd7_tcp_amp')
        runner.load(vd7_from, restore_curriculum=True, migrate_vd7=True)
        env.reset()
    elif vd6_from:
        if experiment_name != 'b2_z1_vd6_smooth_amp':
            raise ValueError('VD6 migration requires experiment_name=b2_z1_vd6_smooth_amp')
        runner.load(vd6_from, restore_curriculum=True, migrate_vd6=True)
        env.reset()
    elif startup_from:
        if experiment_name != "b2_z1_vd5_startup_amp":
            raise ValueError("Startup migration requires experiment_name=b2_z1_vd5_startup_amp")
        runner.load(startup_from, restore_curriculum=True, migrate_vd5_startup=True)
        env.reset()
    elif resume_path:
        if experiment_name in CURRICULUM_EXPERIMENTS:
            runner.load(resume_path, restore_curriculum=True, legacy_curriculum=legacy_curriculum)
            env.reset()
        else:
            runner.load(resume_path)
    elif warm_start:
        # Curriculum is deliberately left at the new task's configured initial level.
        runner.load(warm_start, load_optimizer=False, restore_curriculum=False)
        runner.current_learning_iteration = 0
        env.reset()


def persistent_log_root(path):
    """Reject Linux RAM filesystems before writing durable training artifacts."""
    root = Path(path).expanduser().resolve()
    mount_type, mount_length = None, -1
    try:
        lines = Path("/proc/mounts").read_text().splitlines()
    except FileNotFoundError:
        lines = []
    for line in lines:
        fields = line.split()
        if len(fields) < 3:
            continue
        mount = Path(fields[1].replace("\\040", " ").replace("\\011", "\t")).resolve()
        if (root == mount or mount in root.parents) and len(str(mount)) > mount_length:
            mount_type, mount_length = fields[2], len(str(mount))
    if mount_type in {"tmpfs", "ramfs", "devtmpfs"}:
        raise ValueError(f"Training log root must use persistent storage, got {mount_type}: {root}")
    return root
