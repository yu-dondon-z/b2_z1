# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg,
)
from b2_z1.amp_config import MOTION_FILES


@configclass
class AMPAlgorithmCfg:
    amp_motion_files: list[str] = MOTION_FILES
    amp_reward_coef: float = 0.2
    amp_discr_hidden_dims: list[int] = [1024, 512]
    amp_task_reward_lerp: float = 0.8
    amp_num_preload_transitions: int = 200_000
    min_normalized_std: list[float] = [0.01] * 18


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 250
    experiment_name = "b2_z1_vd3_curve_amp"
    keep_last_checkpoints: int = 5
    empirical_normalization = False
    amp_cfg: AMPAlgorithmCfg = AMPAlgorithmCfg()
    policy = RslRlPpoActorCriticCfg(
        class_name="AMP_ActorCritic",
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="AMP_PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class VD3LegSymmetryCfg(RslRlSymmetryCfg):
    use_data_augmentation = False
    use_mirror_loss = True
    data_augmentation_func = (
        "b2_z1.tasks.manager_based.b2_z1.mdp.vd3_symmetry:vd3_left_right"
    )
    mirror_loss_coeff = 0.2
    # joint1 is index 8, so the twelve legs are not the first twelve actions.
    mirror_action_indices: list[int] = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12]


@configclass
class VD3LegSymmetryRunnerCfg(PPORunnerCfg):
    """Conservative fine-tuning profile; the original VD3 profile stays available."""

    max_iterations = 3000
    algorithm = PPORunnerCfg().algorithm.replace(
        learning_rate=5.0e-5, schedule="fixed", symmetry_cfg=VD3LegSymmetryCfg(),
    )


@configclass
class VD4PPORunnerCfg(PPORunnerCfg):
    """Separate experiment namespace for calibrated-front-camera training."""

    experiment_name = "b2_z1_vd4_front_calibrated_amp"


@configclass
class VD5PPORunnerCfg(VD3LegSymmetryRunnerCfg):
    """Seam-command fine-tuning retaining the deployed policy's leg symmetry."""

    experiment_name = "b2_z1_vd5_world_seam_amp"
    max_iterations = 20000


@configclass
class VD5StartupPPORunnerCfg(VD5PPORunnerCfg):
    """Separate logs and checkpoints for nominal-stand startup adaptation."""

    experiment_name = "b2_z1_vd5_startup_amp"


@configclass
class VD6PPORunnerCfg(VD5StartupPPORunnerCfg):
    """Isolated soft-landing and arm-continuity continuation experiment."""
    experiment_name = "b2_z1_vd6_smooth_amp"
    max_iterations = 1000


@configclass
class VD7PPORunnerCfg(VD5StartupPPORunnerCfg):
    experiment_name = 'b2_z1_vd7_tcp_amp'
    max_iterations = 100
    save_interval = 100
    keep_last_checkpoints = 0


@configclass
class VD8PPORunnerCfg(VD5StartupPPORunnerCfg):
    experiment_name = 'b2_z1_vd8_roll_landing_amp'
    max_iterations = 600
    save_interval = 100
    keep_last_checkpoints = 0


@configclass
class VD9PPORunnerCfg(VD5StartupPPORunnerCfg):
    """Fresh-optimizer VD5 warm start with staged convergence monitoring."""
    experiment_name = "b2_z1_vd9_physics_rate_amp"
    max_iterations = 1800
    save_interval = 100
    keep_last_checkpoints = 0


@configclass
class VD10LegSymmetryCfg(VD3LegSymmetryCfg):
    data_augmentation_func = "b2_z1.tasks.manager_based.b2_z1.mdp.vd3_symmetry:vd10_left_right"


@configclass
class VD10PPORunnerCfg(VD9PPORunnerCfg):
    """Measured tube task; original VD5/VD9 checkpoints and task stay intact."""
    experiment_name = "b2_z1_vd10_hollow_gun_amp"
    max_iterations = 4000
    algorithm = VD9PPORunnerCfg().algorithm.replace(symmetry_cfg=VD10LegSymmetryCfg())


@configclass
class VD11PPORunnerCfg(VD10PPORunnerCfg):
    """Isolated motion-quality candidate with fresh, conservative PPO state."""
    experiment_name = "b2_z1_vd11_motion_quality_amp"
    max_iterations = 6000
    algorithm = VD10PPORunnerCfg().algorithm.replace(
        learning_rate=2.0e-5, schedule="fixed", entropy_coef=0.002,
    )


@configclass
class VD12PPORunnerCfg(VD11PPORunnerCfg):
    """Separate measured-gun clearance experiment; no old task is replaced."""
    experiment_name = "b2_z1_vd12_geometry_guard_amp"
    max_iterations = 6000


@configclass
class VD13LegSymmetryCfg(VD3LegSymmetryCfg):
    data_augmentation_func = "b2_z1.tasks.manager_based.b2_z1.mdp.vd3_symmetry:vd13_left_right"


@configclass
class VD13PPORunnerCfg(VD12PPORunnerCfg):
    experiment_name = "b2_z1_vd13_mount75_amp"
    max_iterations = 6000
    algorithm = VD12PPORunnerCfg().algorithm.replace(symmetry_cfg=VD13LegSymmetryCfg())


@configclass
class VD14PPORunnerCfg(VD13PPORunnerCfg):
    """Only the task's posture rewards change; keep PPO/AMP hyperparameters."""
    experiment_name = "b2_z1_vd14_posture_amp"
    max_iterations = 6000


@configclass
class VD15PPORunnerCfg(VD14PPORunnerCfg):
    """Fixed gait objective, independent logs, unchanged PPO/AMP parameters."""
    experiment_name = "b2_z1_vd15_swing_rhythm_amp"
    max_iterations = 8000


@configclass
class VD16PPORunnerCfg(VD15PPORunnerCfg):
    """Fixed load/gait-balance objective; retain PPO/AMP hyperparameters."""
    experiment_name = "b2_z1_vd16_load_balance_amp"
    max_iterations = 10000


@configclass
class VD17PPORunnerCfg(PPORunnerCfg):
    """Return to dual_cmd PPO/AMP, not the conservative VD11--16 optimizer."""
    experiment_name = "b2_z1_vd17_amp_reference"
    max_iterations = 20000
    save_interval = 500
    keep_last_checkpoints = 0
    # 200k pairs is the only memory-budget change (upstream: 2M pairs).
    # Identical 19 motions, sampling distribution, dimensions and 20ms interval.
    algorithm = PPORunnerCfg().algorithm.replace(
        learning_rate=1.e-3, schedule="adaptive", entropy_coef=.01, symmetry_cfg=None)


@configclass
class VD18PPORunnerCfg(VD17PPORunnerCfg):
    """Same PPO/AMP as VD17; only the environment task signals differ."""
    experiment_name = "b2_z1_vd18_dense_tracking_amp"


@configclass
class VD19PPORunnerCfg(VD14PPORunnerCfg):
    """Conservative VD14 fine tuning, not VD17/18's fresh-training optimizer."""
    experiment_name = "b2_z1_vd19_clearance_heading_amp"
    max_iterations = 10000
    save_interval = 250
    keep_last_checkpoints = 0


@configclass
class VD20PPORunnerCfg(VD14PPORunnerCfg):
    """Alignment-only refinement; do not silently retune PPO or AMP."""
    experiment_name = "b2_z1_vd20_alignment_amp"
    max_iterations = 10000
    save_interval = 250
    keep_last_checkpoints = 0


@configclass
class VD21PPORunnerCfg(VD20PPORunnerCfg):
    """Same optimizer, AMP, and sampling as VD20."""
    experiment_name = "b2_z1_vd21_split_velocity_amp"


@configclass
class VD22PPORunnerCfg(VD21PPORunnerCfg):
    experiment_name = "b2_z1_vd22_staged_amp"


@configclass
class VE1LegSymmetryCfg(RslRlSymmetryCfg):
    """Left/right leg mirror consistency for VE1 19-DOF B2 + ROKAE AR5."""

    use_data_augmentation = False
    use_mirror_loss = True
    data_augmentation_func = (
        "b2_z1.tasks.manager_based.b2_z1.mdp.ve1_symmetry:ve1_left_right"
    )
    mirror_loss_coeff = 0.2
    # joint1 is at index 4 and joint2 at index 9; the 12 B2 legs occupy these indices.
    mirror_action_indices: list[int] = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13]


@configclass
class VE1PPORunnerCfg(PPORunnerCfg):
    """Fresh-training PPO+AMP runner for VE1 19-DOF B2 + ROKAE AR5."""

    experiment_name = "b2_ar5_ve1_staged_amp"
    max_iterations = 6000
    save_interval = 250
    keep_last_checkpoints = 0
    amp_cfg: AMPAlgorithmCfg = AMPAlgorithmCfg(
        min_normalized_std=[0.01] * 19,
        amp_task_reward_lerp=0.60,
    )
    algorithm = PPORunnerCfg().algorithm.replace(
        learning_rate=3.0e-4,
        schedule="adaptive",
        entropy_coef=0.01,
        symmetry_cfg=VE1LegSymmetryCfg(),
    )


@configclass
class VF1LegSymmetryCfg(RslRlSymmetryCfg):
    """Left/right leg mirror consistency for VF1 closed-loop 71-D B2 + ROKAE AR5."""

    use_data_augmentation = False
    use_mirror_loss = True
    data_augmentation_func = (
        "b2_z1.tasks.manager_based.b2_z1.mdp.vf1_symmetry:vf1_left_right"
    )
    mirror_loss_coeff = 0.2
    mirror_action_indices: list[int] = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13]


@configclass
class VF1PPORunnerCfg(VE1PPORunnerCfg):
    """Isolated PPO+AMP runner for VF1 closed-loop point-to-line tracking."""

    experiment_name = "b2_ar5_vf1_closed_loop_amp"
    algorithm = VE1PPORunnerCfg().algorithm.replace(
        symmetry_cfg=VF1LegSymmetryCfg(),
    )


@configclass
class VF3PPORunnerCfg(VF1PPORunnerCfg):
    """Isolated PPO+AMP runner for VF3 decoupled leg(66->12)/arm(74->7) closed-loop tracking."""

    experiment_name = "b2_ar5_vf3_split_closed_loop_amp"
    policy = VF1PPORunnerCfg().policy.replace(
        class_name="AMP_SplitLegArmActorCritic",
    )


@configclass
class VF4LegSymmetryCfg(VF1LegSymmetryCfg):
    """Left/right leg mirror consistency for VF4 77-D constant-speed policy observations."""

    data_augmentation_func = (
        "b2_z1.tasks.manager_based.b2_z1.mdp.vf4_symmetry:vf4_left_right"
    )


@configclass
class VF4PPORunnerCfg(VF3PPORunnerCfg):
    """Isolated PPO+AMP runner for VF4 decoupled leg(66->12)/arm(77->7) constant-speed tracking."""

    experiment_name = "b2_ar5_vf4_constant_speed_amp"
    algorithm = VF3PPORunnerCfg().algorithm.replace(
        symmetry_cfg=VF4LegSymmetryCfg(),
    )


