#!/usr/bin/env python3
"""Deterministic rollout / GUI play for VF1 closed-loop point-to-line B2 + AR5 checkpoints."""
from __future__ import annotations

import argparse
import os
import time

from isaaclab.app import AppLauncher

STAGE_TO_TASK = {
    "gait": "Unitree-b2ar5-VF1-Gait",
    "arm-auto": "Unitree-b2ar5-VF3-ArmAuto",
    "arm-small25": "Unitree-b2ar5-VF1-ArmSmall25",
    "arm-mid25": "Unitree-b2ar5-VF1-ArmMid25",
    "arm-full25": "Unitree-b2ar5-VF1-ArmFull25",
    "arm-full50": "Unitree-b2ar5-VF1-ArmFull50",
    "arm-full75": "Unitree-b2ar5-VF1-ArmFull75",
    "track": "Unitree-b2ar5-VF1-Track",
    "track-stop": "Unitree-b2ar5-VF3-TrackStop",
    "speed-track": "Unitree-b2ar5-VF4-SpeedTrack",
    "track-rear-fov": "Unitree-b2ar5-VF1-TrackRearFov",
}
EXERCISE_TO_ID = {"hold": 0, "move": 1, "seam": 2}

parser = argparse.ArgumentParser(description="Deterministic rollout / GUI play for VF1/VF2/VF3/VF4 closed-loop B2 + AR5.")
parser.add_argument("--series", choices=("auto", "vf1", "vf3", "vf4"), default="auto", help="Policy series (auto detects from checkpoint).")
parser.add_argument("--stage", choices=tuple(STAGE_TO_TASK), default="track")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to VF1 model_XXXX.pt checkpoint.")
parser.add_argument("--exercise", choices=tuple(EXERCISE_TO_ID), default=None, help="Force hold/move/seam mode.")
parser.add_argument(
    "--duration",
    type=float,
    default=None,
    help="Rollout duration in seconds (0 = unlimited; default: unlimited in GUI, stage episode length in headless).",
)
parser.add_argument("--curvature", type=float, default=None, help="Optional override for curve max/turn curvature (1/m).")
parser.add_argument("--inject-bias-x", type=float, default=0.0, help="Inject static longitudinal TCP bias (m).")
parser.add_argument("--inject-bias-y", type=float, default=0.0, help="Inject static lateral TCP bias (m) for closed-loop test.")
parser.add_argument("--clearance", type=float, default=None, help="Optional working rim clearance override (m, >= 0.005).")
parser.add_argument("--noisy-sensor", action="store_true", default=False, help="Enable stage sensor latency/noise during play.")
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
from b2_z1.tasks.manager_based.b2_z1.agents.rsl_rl_ppo_cfg import (
    VF1PPORunnerCfg,
    VF3PPORunnerCfg,
    VF4PPORunnerCfg,
)


def _resolve_series(series: str, checkpoint_path: str) -> str:
    if series != "auto":
        return series
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    exp_name = ckpt.get("training_experiment_name")
    if exp_name == "b2_ar5_vf4_constant_speed_amp":
        return "vf4"
    if exp_name == "b2_ar5_vf3_split_closed_loop_amp":
        return "vf3"
    return "vf1"


def main() -> int:
    series = _resolve_series(args_cli.series, args_cli.checkpoint)
    if series == "vf4":
        task_id = "Unitree-b2ar5-VF4-SpeedTrack"
    else:
        task_id = STAGE_TO_TASK[args_cli.stage]
        if series == "vf3":
            task_id = task_id.replace("Unitree-b2ar5-VF1-", "Unitree-b2ar5-VF3-")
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
        env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), 120.0)
        env_cfg.commands.base_velocity.trajectory_num_points = max(
            int(env_cfg.commands.base_velocity.trajectory_num_points), 384
        )
    elif duration_s > 0.0:
        env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), duration_s)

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
    ee_cmd.eval_clean_sensor = not args_cli.noisy_sensor
    if args_cli.inject_bias_x != 0.0 or args_cli.inject_bias_y != 0.0:
        ee_cmd.eval_override_bias_b = torch.tensor(
            [args_cli.inject_bias_x, args_cli.inject_bias_y, 0.0], device=env.unwrapped.device
        )
    if args_cli.clearance is not None:
        ee_cmd.eval_override_clearance_m = max(0.005, float(args_cli.clearance))

    if not args_cli.headless:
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

    if series == "vf4":
        agent_cfg = VF4PPORunnerCfg()
    elif series == "vf3":
        agent_cfg = VF3PPORunnerCfg()
    else:
        agent_cfg = VF1PPORunnerCfg()
    vec_env = AMPRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = AMP_OnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(args_cli.checkpoint, load_optimizer=False, restore_curriculum=False)
    policy = runner.get_inference_policy(device=args_cli.device)

    obs, _ = vec_env.reset()
    robot = env.unwrapped.scene["robot"]
    dur_label = "unlimited (close window or Ctrl+C to stop)" if duration_s <= 0.0 else f"{duration_s:.1f}s"
    print(
        f"[VF1 PLAY] stage={args_cli.stage} exercise={args_cli.exercise or 'mixed'} "
        f"curvature={env_cfg.commands.base_velocity.max_curvature:.2f} 1/m "
        f"bias_xy=({args_cli.inject_bias_x*1000:.0f},{args_cli.inject_bias_y*1000:.0f})mm "
        f"clearance={float(ee_cmd.episode_clearance_m[0].item())*1000:.1f}mm "
        f"clean_sensor={ee_cmd.eval_clean_sensor} duration={dur_label}",
        flush=True,
    )
    max_steps = None if duration_s <= 0.0 else max(1, int(round(duration_s / env.unwrapped.step_dt)))
    lat_errs, z_errs, fwd_vels, min_clrs = [], [], [], []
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
            lat_errs.append(float(ee_cmd.true_lat_err[0].abs().item() * 1000.0))
            z_errs.append(float(ee_cmd.true_z_err[0].abs().item() * 1000.0))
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

    if lat_errs:
        lat_t = torch.tensor(lat_errs)
        z_t = torch.tensor(z_errs)
        vels_t = torch.tensor(fwd_vels)
        print(
            f"[VF1 PLAY] stage={args_cli.stage} steps={step} resets={resets} "
            f"mean_vx={vels_t.mean():.3f} m/s "
            f"lat_err_p50/p95={lat_t.median():.1f}/{torch.quantile(lat_t, 0.95):.1f} mm "
            f"z_err_p50/p95={z_t.median():.1f}/{torch.quantile(z_t, 0.95):.1f} mm "
            f"min_rod_clr={min(min_clrs) if min_clrs else float('nan'):.1f} mm",
            flush=True,
        )
    env.close()
    return 0


if __name__ == "__main__":
    code = main()
    os._exit(code)
