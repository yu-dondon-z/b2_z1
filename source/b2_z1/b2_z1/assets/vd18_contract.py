"""VD18 keeps VD17 physics/AMP and changes only two task reward definitions."""
import math

from .vd17_contract import REWARD_WEIGHTS


EXPERIMENT = "b2_z1_vd18_dense_tracking_amp"


def tracking_profile():
    return dict(version=1, velocity_std_mps=.15, tcp_fine_std_m=.1,
                tcp_coarse_std_m=.5, tcp_fine_fraction=.5,
                reward_weights=dict(REWARD_WEIGHTS),
                amp_reward_coef=.2, amp_task_reward_lerp=.8,
                learning_rate=.001, schedule="adaptive", entropy_coef=.01, symmetry=False,
                actor_hz=50, physics_hz=200, initialization="fresh or same-VD18 resume only",
                command_source="unchanged world-seam teacher; camera deployment unchanged")


def validate_environment_profile(cfg, agent=None):
    from .vd13_contract import validate_environment_profile as validate_mount
    validate_mount(cfg)
    if cfg.vd18_tracking_profile != tracking_profile():
        raise ValueError("VD18 task tracking profile mismatch")
    actual = {name: term.weight for name, term in vars(cfg.rewards).items()
              if not name.startswith("_") and term is not None}
    if actual != REWARD_WEIGHTS:
        raise ValueError("VD18 retains exactly the VD17 reward allowlist/weights")
    velocity, position = cfg.rewards.track_lin_vel_xy, cfg.rewards.end_effector_position_tracking_exp
    if (velocity.params["std"] != .15 or cfg.rewards.track_ang_vel_z.params["std"] != .5
            or position.params["fine_std"] != .1 or position.params["coarse_std"] != .5
            or position.params["fine_fraction"] != .5
            or position.func.__name__ != "position_command_error_multiscale"):
        raise ValueError("VD18 requires its low-speed and coarse/fine TCP rewards")
    if agent is not None:
        algo, amp = agent.algorithm, agent.amp_cfg
        if (agent.experiment_name != EXPERIMENT or algo.learning_rate != .001
                or algo.schedule != "adaptive" or algo.entropy_coef != .01
                or algo.symmetry_cfg is not None or amp.amp_reward_coef != .2
                or amp.amp_task_reward_lerp != .8):
            raise ValueError("VD18 must retain the VD17 PPO/AMP settings")


def validate_checkpoint(checkpoint, cfg, *, load_optimizer, restore_curriculum):
    validate_environment_profile(cfg)
    if (checkpoint.get("training_experiment_name") != EXPERIMENT
            or checkpoint.get("vd18_tracking_profile") != tracking_profile()
            or checkpoint.get("vd13_mount_profile") != cfg.vd13_mount_profile
            or checkpoint.get("vd12_geometry_profile") != cfg.vd12_geometry_profile
            or not restore_curriculum):
        raise ValueError("VD18 accepts only matching VD18 checkpoints with saved curriculum")
    for key in ("model_state_dict", "discriminator_state_dict", "amp_normalizer_state_dict", "vd5_curriculum_state"):
        if key not in checkpoint or checkpoint[key] is None:
            raise ValueError(f"VD18 checkpoint lacks {key}")
    if load_optimizer and not checkpoint.get("optimizer_state_dict"):
        raise ValueError("VD18 training resume requires saved Adam state")
    iteration = checkpoint.get("iter")
    if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
        raise ValueError("Invalid VD18 iteration")
    amp = checkpoint["amp_normalizer_state_dict"]
    if (not isinstance(amp, dict) or any(amp.get(k) is None for k in ("mean", "var", "count"))
            or not math.isfinite(float(amp["count"])) or float(amp["count"]) <= 0):
        raise ValueError("VD18 needs the discriminator's saved AMP normalization")
