#!/usr/bin/env python3
"""Deterministic rollout / visual play for VE1 B2 + ROKAE AR5 checkpoints."""
from __future__ import annotations

import argparse
import os
import time

from isaaclab.app import AppLauncher

STAGE_TO_TASK = {
    "gait": "Unitree-b2ar5-VE1-Gait",
    "arm-small25": "Unitree-b2ar5-VE1-ArmSmall25",
    "arm-mid25": "Unitree-b2ar5-VE1-ArmMid25",
    "arm-full25": "Unitree-b2ar5-VE1-ArmFull25",
    "arm-full50": "Unitree-b2ar5-VE1-ArmFull50",
    "arm-full75": "Unitree-b2ar5-VE1-ArmFull75",
    "track": "Unitree-b2ar5-VE1-Track",
    "track-rear-fov": "Unitree-b2ar5-VE1-TrackRearFov",
}
EXERCISE_TO_ID = {"hold": 0, "move": 1, "seam": 2}

parser = argparse.ArgumentParser(description="Deterministic rollout / GUI play for VE1 B2 + ROKAE AR5.")
parser.add_argument("--stage", choices=tuple(STAGE_TO_TASK), default="gait")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to model_XXXX.pt checkpoint.")
parser.add_argument("--exercise", choices=tuple(EXERCISE_TO_ID), default=None, help="Force hold/move/seam mode.")
parser.add_argument(
    "--duration",
    type=float,
    default=None,
    help="Rollout duration in seconds (0 = unlimited; default: unlimited in GUI, stage episode length in headless).",
)
parser.add_argument("--curvature", type=float, default=None, help="Optional override for curve max/turn curvature (1/m).")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--real-time", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from isaaclab_tasks.utils import parse_env_cfg

import b2_z1.tasks  # noqa: F401
from b2_z1.rsl_rl.runners import AMP_OnPolicyRunner
from b2_z1.rsl_rl.wrappers import AMPRslRlVecEnvWrapper
from b2_z1.tasks.manager_based.b2_z1.agents.rsl_rl_ppo_cfg import VE1PPORunnerCfg
from b2_z1.tasks.manager_based.b2_z1.mdp.tcp_frame import tcp_pose_w


def main() -> int:
    task_id = STAGE_TO_TASK[args_cli.stage]
    env_cfg = parse_env_cfg(task_id, device=args_cli.device, num_envs=1)
    env_cfg.seed = args_cli.seed
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.events.push_robot = None
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.reference_state_initialization_prob = 0.0

    if args_cli.duration is None:
        duration_s = 0.0 if not args_cli.headless else float(env_cfg.episode_length_s)
    else:
        duration_s = float(args_cli.duration)

    if not args_cli.headless:
        # Long continuous curve per episode (120 s ≈ 25 m) and smooth auto-reset on unlimited playback.
        env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), 120.0)
        env_cfg.commands.base_velocity.trajectory_num_points = max(
            int(env_cfg.commands.base_velocity.trajectory_num_points), 384
        )
    elif duration_s > 0.0:
        env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), duration_s)

    # Keep extra lead-out ahead of the robot so the ground-truth curve never looks cut short.
    path_dur = float(env_cfg.episode_length_s) + 10.0
    env_cfg.commands.base_velocity.resampling_time_range = (path_dur, path_dur)
    if args_cli.curvature is not None:
        env_cfg.commands.base_velocity.max_curvature = float(args_cli.curvature)
        env_cfg.commands.base_velocity.turn_curvature = max(float(args_cli.curvature), 1e-6)
    if not args_cli.headless:
        env_cfg.commands.base_velocity.debug_vis = True
        env_cfg.commands.ee_target.debug_vis = True

    env = gym.make(task_id, cfg=env_cfg)
    base_cmd = env.unwrapped.command_manager.get_term("base_velocity")
    ee_cmd = env.unwrapped.command_manager.get_term("ee_target")
    if not args_cli.headless:
        # Hide chassis center arrows (heading & velocity vectors) and tip/curve dot clutter;
        # keep only the vivid continuous ground-truth curve ribbon and clean TCP pose frames.
        for term, attrs in (
            (base_cmd, ("heading_visualizer", "goal_vel_visualizer", "current_vel_visualizer")),
            (ee_cmd, ("tracked_trajectory_visualizer", "interpolation_curve_visualizer", "goal_pose_visualizer")),
        ):
            for attr in attrs:
                vis = getattr(term, attr, None)
                if vis is not None:
                    vis.set_visibility(False)

    if args_cli.exercise is not None:
        base_cmd.diagnostic_mode = EXERCISE_TO_ID[args_cli.exercise]
    agent_cfg = VE1PPORunnerCfg()
    vec_env = AMPRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = AMP_OnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(args_cli.checkpoint, load_optimizer=False, restore_curriculum=False)
    policy = runner.get_inference_policy(device=args_cli.device)

    obs, _ = vec_env.reset()
    robot = env.unwrapped.scene["robot"]
    dur_label = "unlimited (close window or Ctrl+C to stop)" if duration_s <= 0.0 else f"{duration_s:.1f}s"
    print(
        f"[VE1 PLAY] stage={args_cli.stage} exercise={args_cli.exercise or 'mixed'} "
        f"curvature={env_cfg.commands.base_velocity.max_curvature:.2f} 1/m "
        f"path_len={float(base_cmd.curve_path_length[0].item()):.2f} m "
        f"turns={int(base_cmd.curve_turn_count[0].item())} duration={dur_label}",
        flush=True,
    )
    max_steps = None if duration_s <= 0.0 else max(1, int(round(duration_s / env.unwrapped.step_dt)))
    tcp_errs, fwd_vels, min_clrs = [], [], []
    resets = 0
    step = 0

    try:
        while simulation_app.is_running() and (max_steps is None or step < max_steps):
            t0 = time.perf_counter()
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, dones, _ = vec_env.step(actions)
            step += 1
            if bool(dones.any()):
                resets += 1
            tcp_w, _ = tcp_pose_w(robot)
            target_w = ee_cmd._get_target_pos_w()
            tcp_errs.append(float((tcp_w[0] - target_w[0]).norm().item() * 1000.0))
            fwd_vels.append(float(robot.data.root_lin_vel_b[0, 0].item()))
            guard = getattr(env.unwrapped, "_vd12_gun_guard", None)
            if guard is not None:
                min_clrs.append(float(guard.window.minimum_m[0].item() * 1000.0))
            if args_cli.real_time and not args_cli.headless:
                dt_sleep = env.unwrapped.step_dt - (time.perf_counter() - t0)
                if dt_sleep > 0:
                    time.sleep(dt_sleep)
    except KeyboardInterrupt:
        pass

    if tcp_errs:
        errs_t = torch.tensor(tcp_errs)
        vels_t = torch.tensor(fwd_vels)
        print(
            f"[VE1 PLAY] stage={args_cli.stage} steps={step} resets={resets} "
            f"mean_vx={vels_t.mean():.3f} m/s tcp_err_p50={errs_t.median():.1f} mm "
            f"tcp_err_p95={torch.quantile(errs_t, 0.95):.1f} mm "
            f"min_rod_clr={min(min_clrs) if min_clrs else float('nan'):.1f} mm",
            flush=True,
        )
    env.close()
    return 0


if __name__ == "__main__":
    code = main()
    os._exit(code)
