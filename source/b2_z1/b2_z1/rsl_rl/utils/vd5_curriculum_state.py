"""VD5 checkpoint state for its ground-target blend curriculum."""

from __future__ import annotations

import math

from .curriculum_state import capture_curriculum_state, restore_curriculum_state


def _command(env):
    return env.unwrapped.command_manager.get_term("ee_target")


def _base_command(env):
    try:
        return env.unwrapped.command_manager.get_term("base_velocity")
    except (KeyError, AttributeError):
        return None


def _startup_profile(env):
    env = env.unwrapped
    duration = float(getattr(_command(env).cfg, "vd5_startup_duration_s", 0.0))
    if duration == 0.0:
        return None
    base_cfg = env.command_manager.get_term("base_velocity").cfg
    base_duration = float(base_cfg.vd5_startup_duration_s)
    probability = float(env.cfg.reference_state_initialization_prob)
    base_height = float(getattr(env.cfg, "vd5_nominal_base_height_m", 0.0))
    configured_height = float(env.cfg.scene.robot.init_state.pos[2])
    joint_velocity_range = [float(value) for value in
                            env.cfg.events.reset_robot_joints.params["velocity_range"]]
    if (not math.isfinite(duration) or duration <= 0.0 or base_duration != duration
            or not math.isfinite(probability) or not 0.0 <= probability <= 1.0
            or not math.isfinite(base_height) or base_height <= 0.0
            or configured_height != base_height or joint_velocity_range != [0.0, 0.0]):
        raise ValueError("Invalid VD5 startup profile.")
    profile = {"version": 1, "duration_s": duration, "reference_initialization_prob": probability,
               "nominal_base_height_m": base_height, "nominal_joint_velocity_range": joint_velocity_range}
    vd10 = getattr(_command(env), "vd10_startup_profile", None)
    if vd10 is not None:
        joint_pos_cfg = env.cfg.scene.robot.init_state.joint_pos
        arm_indices = range(1, 8) if "joint7" in joint_pos_cfg else range(1, 7)
        profile["vd10"] = dict(vd10, arm_joint_reset_rad=[
            float(joint_pos_cfg[f"joint{i}"]) for i in arm_indices
        ])
    return profile


def capture_vd5_curriculum_state(env):
    env = env.unwrapped
    command = _command(env)
    blend = float(command._vd5_ground_blend)
    if not math.isfinite(blend) or not 0.0 <= blend <= 1.0:
        raise ValueError("VD5 ground blend is outside [0, 1].")
    state = {
        "version": 1,
        "common_curriculum": capture_curriculum_state(env),
        "ground_blend": blend,
        "ground_transition_steps": int(command.cfg.vd5_ground_transition_steps),
        "seam_trailing_distance_m": float(command.cfg.vd5_seam_trailing_distance),
    }
    profile = _startup_profile(env)
    if profile is not None:
        state["startup_profile"] = profile
    base_cmd = _base_command(env)
    arm_levels = getattr(base_cmd, "arm_curriculum_levels", None) if base_cmd is not None else None
    if arm_levels is not None:
        state["vf3_arm_curriculum_levels"] = [int(v) for v in arm_levels.detach().cpu().tolist()]
    return state


def restore_vd5_curriculum_state(env, state, *, allow_startup_migration=False):
    env = env.unwrapped
    if not isinstance(state, dict) or state.get("version") != 1:
        raise ValueError("Missing or unsupported VD5 curriculum state.")
    expected_profile = _startup_profile(env)
    saved_profile = state.get("startup_profile")
    if saved_profile != expected_profile:
        if not (allow_startup_migration and saved_profile is None and expected_profile is not None):
            raise ValueError("VD5 startup profile differs; use explicit startup migration for the original VD5 checkpoint.")
    blend = state.get("ground_blend")
    if isinstance(blend, bool) or not isinstance(blend, (int, float)):
        raise ValueError("Invalid VD5 ground blend.")
    blend = float(blend)
    if not math.isfinite(blend) or not 0.0 <= blend <= 1.0:
        raise ValueError("VD5 ground blend is outside [0, 1].")
    command = _command(env)
    transition_steps = int(command.cfg.vd5_ground_transition_steps)
    if (state.get("ground_transition_steps") != transition_steps
            or state.get("seam_trailing_distance_m") != float(command.cfg.vd5_seam_trailing_distance)):
        raise ValueError("VD5 checkpoint geometry or transition duration differs from the configuration.")
    if transition_steps < 0 or (transition_steps == 0 and blend < 1.0):
        raise ValueError("VD5 ground blend conflicts with the configured transition.")
    restore_curriculum_state(env, state.get("common_curriculum"))
    command._vd5_ground_blend = blend
    command._vd5_last_ground_curriculum_step = int(env.common_step_counter)
    saved_arm_levels = state.get("vf3_arm_curriculum_levels")
    base_cmd = _base_command(env)
    arm_levels = getattr(base_cmd, "arm_curriculum_levels", None) if base_cmd is not None else None
    if saved_arm_levels is not None and arm_levels is not None:
        import torch

        if not isinstance(saved_arm_levels, list) or not saved_arm_levels:
            raise ValueError("Invalid vf3_arm_curriculum_levels in curriculum state.")
        max_lv = int(base_cmd.arm_level_table.num_levels) - 1
        src = torch.tensor(saved_arm_levels, dtype=torch.long, device=arm_levels.device).clamp(0, max_lv)
        if src.numel() == arm_levels.numel():
            arm_levels.copy_(src)
        else:
            reps = (arm_levels.numel() + src.numel() - 1) // src.numel()
            arm_levels.copy_(src.repeat(reps)[: arm_levels.numel()])
