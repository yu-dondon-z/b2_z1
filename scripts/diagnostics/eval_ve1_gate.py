#!/usr/bin/env python3
"""Single-process 200 Hz deterministic gate evaluator for VE1 B2 + ROKAE AR5 checkpoints.

Loads the Isaac Lab environment once and runs deterministic rollouts across multiple
seeds and exercise modes (hold / move), then writes a machine-readable verdict.json
and exits with code 0 (PASS) or 2 (FAIL).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/b2_z1"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from isaaclab.app import AppLauncher
from ve1_gate_metrics import compute_rollout_metrics, score_rollout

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
ACTIVE_SWEEP_STAGES = {"arm-mid25", "arm-full25", "arm-full50", "arm-full75"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VE1 200 Hz hard-gate evaluator.")
    parser.add_argument("--stage", choices=tuple(STAGE_TO_TASK), required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--modes", type=str, default="hold,move", help="Comma-separated modes: hold,move")
    parser.add_argument("--seeds", type=str, default="42,43", help="Comma-separated deterministic seeds.")
    parser.add_argument("--duration", type=float, default=20.0, help="Rollout length in seconds (default 20s).")
    parser.add_argument("--warmup", type=float, default=3.0, help="Startup settling seconds excluded from stats.")
    parser.add_argument("--output-json", type=str, default="", help="Optional path to write verdict JSON.")
    parser.add_argument(
        "--require-move-phasor",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enforce MOVE sine-sweep gain/phase check (defaults to True on mid25/full25/full50/full75).",
    )
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    return args


def main() -> int:
    args = parse_args()
    ckpt_path = Path(args.checkpoint).resolve()
    if not ckpt_path.is_file():
        print(f"[VE1 GATE] Missing checkpoint: {ckpt_path}", file=sys.stderr, flush=True)
        return 1

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    require_phasor = (
        args.require_move_phasor
        if args.require_move_phasor is not None
        else (args.stage in ACTIVE_SWEEP_STAGES)
    )

    app_launcher = AppLauncher(args)
    _ = app_launcher.app

    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab.utils.math import euler_xyz_from_quat, quat_apply_inverse, yaw_quat
    from isaaclab_tasks.utils import parse_env_cfg

    import b2_z1.tasks  # noqa: F401
    from b2_z1.rsl_rl.runners import AMP_OnPolicyRunner
    from b2_z1.rsl_rl.wrappers import AMPRslRlVecEnvWrapper
    from b2_z1.tasks.manager_based.b2_z1.agents.rsl_rl_ppo_cfg import VE1PPORunnerCfg
    from b2_z1.tasks.manager_based.b2_z1.mdp.tcp_frame import tcp_pose_w

    task_id = STAGE_TO_TASK[args.stage]
    env_cfg = parse_env_cfg(task_id, device=args.device, num_envs=1)
    env_cfg.seed = seeds[0]
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.events.push_robot = None
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.reference_state_initialization_prob = 0.0

    env = gym.make(task_id, cfg=env_cfg)
    raw_env = env.unwrapped
    base_cmd = raw_env.command_manager.get_term("base_velocity")
    ee_cmd = raw_env.command_manager.get_term("ee_target")
    agent_cfg = VE1PPORunnerCfg()
    vec_env = AMPRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = AMP_OnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(str(ckpt_path), load_optimizer=False, restore_curriculum=False)
    policy = runner.get_inference_policy(device=args.device)

    robot = raw_env.scene["robot"]
    cs = raw_env.scene["contact_forces"]
    foot_names = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
    f_body_ids = [robot.find_bodies(n)[0][0] for n in foot_names]
    f_sens_ids = [cs.find_bodies(n)[0][0] for n in foot_names]
    arm_ids = [robot.find_joints(f"joint{i}")[0][0] for i in range(1, 8)]

    step_dt = float(raw_env.step_dt)
    physics_dt = float(raw_env.physics_dt)
    steps = max(1, int(round(args.duration / step_dt)))
    warmup_steps = int(round(args.warmup / step_dt))
    warmup_phys = int(round(args.warmup / physics_dt))

    results = []
    for seed in seeds:
        for mode in modes:
            torch.manual_seed(seed)
            np.random.seed(seed)
            base_cmd.diagnostic_mode = EXERCISE_TO_ID[mode]

            rec_200: list[tuple[float, ...]] = []

            def cb():
                fz = cs.data.net_forces_w[0, f_sens_ids, 2].detach().cpu().numpy()
                bz = float(robot.data.root_pos_w[0, 2].item())
                r, p, _ = euler_xyz_from_quat(robot.data.root_quat_w)
                foot_z = robot.data.body_pos_w[0, f_body_ids, 2].detach().cpu().numpy()
                rec_200.append((bz, math.degrees(float(r[0].item())), math.degrees(float(p[0].item())), *fz, *foot_z))

            raw_env._physics_step_callbacks.append(cb)
            with torch.no_grad():
                obs, _ = vec_env.reset()
                arm_period_s = float(base_cmd.exercise_period_s[0].item())
                arm_amp_m = float(base_cmd.exercise_amplitude_m[0].item())
                resets = 0
                vx_l, tz_l, terr_l, ya_l, yc_l, aq_l, clr_l = [], [], [], [], [], [], []
                for s in range(steps):
                    actions = policy(obs)
                    obs, _, dones, _ = vec_env.step(actions)
                    if bool(dones.any()):
                        resets += 1
                    if s >= warmup_steps:
                        vx_l.append(float(robot.data.root_lin_vel_b[0, 0].item()))
                        tw, _ = tcp_pose_w(robot)
                        tgt_w = ee_cmd._get_target_pos_w()
                        tz_l.append(float(tw[0, 2].item()))
                        terr_l.append(float((tw[0] - tgt_w[0]).norm().item()))
                        yq = yaw_quat(robot.data.root_quat_w[0])
                        ya_l.append(float(quat_apply_inverse(yq, tw[0] - robot.data.root_pos_w[0])[1].item()))
                        yc_l.append(float(quat_apply_inverse(yq, tgt_w[0] - robot.data.root_pos_w[0])[1].item()))
                        aq_l.append(robot.data.joint_pos[0, arm_ids].detach().cpu().numpy())
                        guard = getattr(raw_env, "_vd12_gun_guard", None)
                        if guard is not None:
                            clr_l.append(float(guard.window.minimum_m[0].item()))
            raw_env._physics_step_callbacks.remove(cb)

            arr = np.asarray(rec_200[warmup_phys:], dtype=np.float64)
            metrics = compute_rollout_metrics(
                physics_dt=physics_dt,
                step_dt=step_dt,
                resets=resets,
                base_z_m=arr[:, 0],
                roll_deg=arr[:, 1],
                pitch_deg=arr[:, 2],
                foot_fz_n=arr[:, 3:7],
                foot_z_m=arr[:, 7:11],
                vx_mps=np.asarray(vx_l),
                tcp_z_m=np.asarray(tz_l),
                tcp_err_m=np.asarray(terr_l),
                y_act_m=np.asarray(ya_l),
                y_cmd_m=np.asarray(yc_l),
                arm_q_deg=np.degrees(np.asarray(aq_l)),
                min_rod_clearance_m=min(clr_l) if clr_l else float("nan"),
                mode=mode,
                arm_period_s=arm_period_s,
            )
            metrics["seed"] = seed
            metrics["arm_amplitude_m"] = arm_amp_m
            metrics["arm_period_s"] = arm_period_s

            scored = score_rollout(metrics, require_move_phasor=require_phasor)
            results.append(scored)
            status = "PASS" if scored["pass"] else f"FAIL({','.join(scored['failed_checks'])})"
            phasor_str = ""
            if mode == "move" and "move_amplitude_gain" in metrics:
                phasor_str = (
                    f" gain={metrics['move_amplitude_gain']:.2f}"
                    f" phase={metrics['move_phase_lag_deg']:.1f}deg"
                    f" |y_err|={metrics['move_y_err_p50_mm']:.1f}mm"
                )
            print(
                f"[VE1 GATE] seed={seed} mode={mode:4s} {status} | "
                f"vx={metrics['mean_vx_mps']:.3f} bz_p2p={metrics['base_z_p2p_mm']:.1f}mm "
                f"pitch={metrics['pitch_p2p_deg']:.2f}deg rep={metrics['repeat_fraction']*100:.1f}% "
                f"beat={metrics['beat_spacing_ratio']:.2f} all4={metrics['all4_stance_fraction']:.2f} "
                f"err={metrics['tcp_err_p50_mm']:.1f}/{metrics['tcp_err_p95_mm']:.1f}mm "
                f"clr={metrics['min_rod_clearance_mm']:.1f}mm{phasor_str}",
                flush=True,
            )

    verdict = {
        "stage": args.stage,
        "task": task_id,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": _sha256(ckpt_path),
        "require_move_phasor": bool(require_phasor),
        "passed": all(r["pass"] for r in results),
        "rollouts": results,
    }
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(verdict, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(out)

    print(f"[VE1 GATE] OVERALL={'PASS' if verdict['passed'] else 'FAIL'} ({ckpt_path.name})", flush=True)
    env.close()
    return 0 if verdict["passed"] else 2


if __name__ == "__main__":
    code = main()
    os._exit(code)
