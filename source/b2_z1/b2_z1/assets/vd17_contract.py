"""Provenance for one clean reference experiment, not a changed VD16 resume."""
from pathlib import Path
import hashlib
import math

EXPERIMENT = "b2_z1_vd17_amp_reference"
REFERENCE_COMMIT = "b64b0faf8b4db3a9c1c2e05235521f61ab4dc47d"
REFERENCE_CHECKPOINT_SHA256 = "19db305b9df7cb43976ed6a950e8e0f6ec2f69244e164cb686267d3aa1960319"
REWARD_WEIGHTS = {
    "track_lin_vel_xy": 4.5, "track_ang_vel_z": 2.5,
    "end_effector_position_tracking_exp": 5., "end_effector_orientation_error": -.2,
    "base_linear_velocity": -3., "base_angular_velocity": -.5, "arm_deviation": -.1,
    "feet_slide": -1., "dof_acc_l2": -2.5e-7, "action_rate_l2": -.01,
    "dof_torques_l2": -1.25e-5, "joint_power": -2.5e-5, "action_smoothness": -.01,
    "dof_pos_limits": -1., "undesired_contacts": -1.,
    "vd11_world_tcp_highpass_200hz": -.2, "vd11_foot_impact_200hz": -.5,
    "tool_support_force": -2., "vd12_gun_clearance": -1., "vd12_geometry_failure": -100.,
}


def reference_profile():
    return dict(version=1, reference_commit=REFERENCE_COMMIT, reward_weights=dict(REWARD_WEIGHTS),
                amp_reward_coef=.2, amp_task_reward_lerp=.8, learning_rate=.001,
                schedule="adaptive", entropy_coef=.01, symmetry=False,
                actor_hz=50, physics_hz=200,
                initialization="fresh policy/AMP/Adam/curriculum by default; verified dual_cmd transfer optional",
                command_source="existing world-seam teacher; unchanged camera deployment workflow")


def validate_environment_profile(cfg, agent=None):
    from .vd13_contract import validate_environment_profile as validate_mount
    validate_mount(cfg)
    if cfg.vd17_reference_profile != reference_profile():
        raise ValueError("VD17 reference profile mismatch")
    actual = {name: term.weight for name, term in vars(cfg.rewards).items()
              if not name.startswith("_") and term is not None}
    if actual != REWARD_WEIGHTS:
        raise ValueError(f"VD17 requires its explicit reward allowlist, got {actual}")
    for name, std in (("track_lin_vel_xy", .5), ("track_ang_vel_z", .5),
                      ("end_effector_position_tracking_exp", .1)):
        if getattr(cfg.rewards, name).params["std"] != std:
            raise ValueError("VD17 tracking tolerance differs from dual_cmd")
    if agent is not None:
        algo, amp = agent.algorithm, agent.amp_cfg
        if (agent.experiment_name != EXPERIMENT or algo.learning_rate != .001
                or algo.schedule != "adaptive" or algo.entropy_coef != .01
                or algo.symmetry_cfg is not None or amp.amp_reward_coef != .2
                or amp.amp_task_reward_lerp != .8):
            raise ValueError("VD17 requires the reference PPO/AMP settings")


def validate_checkpoint(checkpoint, cfg, *, source_path, load_optimizer, restore_curriculum):
    validate_environment_profile(cfg)
    required = {"model_state_dict", "discriminator_state_dict", "amp_normalizer_state_dict", "iter"}
    if not required.issubset(checkpoint) or any(checkpoint[k] is None for k in required):
        raise ValueError("VD17 requires complete policy and AMP state")
    amp = checkpoint["amp_normalizer_state_dict"]
    if not isinstance(amp, dict) or any(amp.get(k) is None for k in ("mean", "var", "count")):
        raise ValueError("VD17 requires AMP normalization with its discriminator")
    if not math.isfinite(float(amp["count"])) or float(amp["count"]) <= 0:
        raise ValueError("Invalid AMP normalizer count")
    if not load_optimizer and not restore_curriculum:
        if hashlib.sha256(Path(source_path).read_bytes()).hexdigest() != REFERENCE_CHECKPOINT_SHA256:
            raise ValueError("VD17 warm start accepts only the verified dual_cmd reference checkpoint")
    elif (not load_optimizer or not restore_curriculum
          or checkpoint.get("training_experiment_name") != EXPERIMENT
          or checkpoint.get("vd17_reference_profile") != reference_profile()
          or checkpoint.get("vd13_mount_profile") != cfg.vd13_mount_profile
          or checkpoint.get("vd12_geometry_profile") != cfg.vd12_geometry_profile
          or not checkpoint.get("vd5_curriculum_state")
          or not checkpoint.get("optimizer_state_dict")):
        raise ValueError("VD17 resume needs the same reward/mount/geometry, Adam and curriculum")
