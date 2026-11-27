#!/usr/bin/env python3
"""Single-process 200 Hz deterministic Stage 3 (track) multi-checkpoint evaluator.

Starts Isaac Sim once, then evaluates one or more VE1 checkpoints apples-to-apples
under identical seeds across `hold`, `move`, and curved `seam` episodes with full
200 Hz gait, chassis, curve-tracking, TCP, pipe-rim clearance, and tool-force metrics.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/b2_z1"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from isaaclab.app import AppLauncher
from ve1_gate_metrics import compute_rollout_metrics

STAGE_TO_TASK = {
    "track": "Unitree-b2ar5-VE1-Track",
    "track-rear-fov": "Unitree-b2ar5-VE1-TrackRearFov",
}
EXERCISE_TO_ID = {"hold": 0, "move": 1, "seam": 2}
TERM_NAMES = ("tool_support", "base_contact", "bad_orientation", "vd12_gun_exclusion", "time_out")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VE1 Stage 3 200 Hz multi-checkpoint evaluator.")
    parser.add_argument("--stage", choices=tuple(STAGE_TO_TASK), default="track")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="Checkpoint paths to evaluate.")
    parser.add_argument("--modes", type=str, default="hold,move,seam", help="Comma-separated modes.")
    parser.add_argument("--num-envs", type=int, default=4, help="Parallel deterministic envs per mode.")
    parser.add_argument("--seed", type=int, default=42, help="Shared RNG seed per mode.")
    parser.add_argument("--hold-duration", type=float, default=18.0)
    parser.add_argument("--move-duration", type=float, default=20.0)
    parser.add_argument("--seam-duration", type=float, default=28.0)
    parser.add_argument("--warmup", type=float, default=3.0)
    parser.add_argument("--output-json", type=str, default="")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    return args


def _med(vals: list[float]) -> float:
    import numpy as np
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    return float(np.median(clean)) if clean else float("nan")


def _mean(vals: list[float]) -> float:
    import numpy as np
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    return float(np.mean(clean)) if clean else float("nan")


def main() -> int:
    args = parse_args()
    ckpts = [Path(p).resolve() for p in args.checkpoints]
    for p in ckpts:
        if not p.is_file():
            print(f"[VE1 TRACK EVAL] Missing checkpoint: {p}", file=sys.stderr, flush=True)
            return 1

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    durations = {"hold": args.hold_duration, "move": args.move_duration, "seam": args.seam_duration}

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
    from b2_z1.tasks.manager_based.b2_z1.mdp.tcp_frame import quat_apply, tcp_pose_w
    from b2_z1.tasks.manager_based.b2_z1.mdp.vd10_geometry import cylinder_surface_min_z

    task_id = STAGE_TO_TASK[args.stage]
    env_cfg = parse_env_cfg(task_id, device=args.device, num_envs=args.num_envs)
    env_cfg.seed = args.seed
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

    robot = raw_env.scene["robot"]
    cs = raw_env.scene["contact_forces"]
    foot_names = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
    f_body_ids = [robot.find_bodies(n)[0][0] for n in foot_names]
    f_sens_ids = [cs.find_bodies(n)[0][0] for n in foot_names]
    tool_sens_id = cs.find_bodies("ar5_link7")[0][0]
    arm_ids = [robot.find_joints(f"joint{i}")[0][0] for i in range(1, 8)]

    step_dt = float(raw_env.step_dt)
    physics_dt = float(raw_env.physics_dt)
    n_envs = args.num_envs
    x_unit = torch.tensor((1.0, 0.0, 0.0), device=args.device).expand(n_envs, 3)

    all_reports: list[dict] = []

    for ckpt in ckpts:
        runner.load(str(ckpt), load_optimizer=False, restore_curriculum=False)
        policy = runner.get_inference_policy(device=args.device)
        ckpt_report = {"checkpoint": str(ckpt), "name": ckpt.name, "modes": {}}
        print(f"\n================ {ckpt.name} ================", flush=True)

        for mode in modes:
            dur_s = durations[mode]
            steps = max(1, int(round(dur_s / step_dt)))
            warmup_steps = int(round(args.warmup / step_dt))
            warmup_phys = int(round(args.warmup / physics_dt))

            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            base_cmd.diagnostic_mode = EXERCISE_TO_ID[mode]

            rec_bz: list[np.ndarray] = []
            rec_roll: list[np.ndarray] = []
            rec_pitch: list[np.ndarray] = []
            rec_ffz: list[np.ndarray] = []
            rec_footz: list[np.ndarray] = []
            rec_toolfz: list[np.ndarray] = []

            def cb():
                rec_bz.append(robot.data.root_pos_w[:, 2].detach().cpu().numpy().copy())
                r, p, _ = euler_xyz_from_quat(robot.data.root_quat_w)
                rec_roll.append(np.degrees(r.detach().cpu().numpy()))
                rec_pitch.append(np.degrees(p.detach().cpu().numpy()))
                rec_ffz.append(cs.data.net_forces_w[:, f_sens_ids, 2].detach().cpu().numpy().copy())
                rec_footz.append(robot.data.body_pos_w[:, f_body_ids, 2].detach().cpu().numpy().copy())
                rec_toolfz.append(cs.data.net_forces_w[:, tool_sens_id, 2].detach().cpu().numpy().copy())

            raw_env._physics_step_callbacks.append(cb)
            with torch.no_grad():
                obs, _ = vec_env.reset()
                arm_periods = base_cmd.exercise_period_s.detach().cpu().numpy().copy()
                arm_amps = base_cmd.exercise_amplitude_m.detach().cpu().numpy().copy()
                turn_angles_deg = np.degrees(base_cmd.curve_turn_angles.detach().cpu().numpy().copy())
                turn_counts = base_cmd.curve_turn_count.detach().cpu().numpy().copy()

                resets = [0] * n_envs
                first_reset_s: list[float | None] = [None] * n_envs
                reset_reasons: list[str] = [""] * n_envs

                vx_l, tz_l, rim_l, terr_l = [], [], [], []
                ya_l, yc_l, aq_l, clr_l = [], [], [], []
                cte_l, hdg_l, axis_err_l = [], [], []

                for s in range(steps):
                    actions = policy(obs)
                    obs, _, dones, _ = vec_env.step(actions)
                    done_np = dones.detach().cpu().numpy().astype(bool)
                    if done_np.any():
                        term_flags = {}
                        for tname in TERM_NAMES:
                            if tname in raw_env.termination_manager.active_terms:
                                term_flags[tname] = (
                                    raw_env.termination_manager.get_term(tname).detach().cpu().numpy().astype(bool)
                                )
                        for e in range(n_envs):
                            if done_np[e]:
                                resets[e] += 1
                                if first_reset_s[e] is None:
                                    first_reset_s[e] = (s + 1) * step_dt
                                    hits = [tn for tn, arr in term_flags.items() if arr[e]]
                                    reset_reasons[e] = "+".join(hits) if hits else "unknown"

                    if s >= warmup_steps:
                        vx_l.append(robot.data.root_lin_vel_b[:, 0].detach().cpu().numpy().copy())
                        tw, tq = tcp_pose_w(robot)
                        tgt_w = ee_cmd._get_target_pos_w()
                        tgt_q = ee_cmd._get_target_quat_w()
                        axis_act = quat_apply(tq, x_unit)
                        axis_tgt = quat_apply(tgt_q, x_unit)
                        dot = (axis_act * axis_tgt).sum(dim=-1).clamp(-1.0, 1.0)
                        axis_err = torch.rad2deg(torch.acos(dot))
                        rim_z = cylinder_surface_min_z(tw, axis_act)

                        tz_l.append(tw[:, 2].detach().cpu().numpy().copy())
                        rim_l.append(rim_z.detach().cpu().numpy().copy())
                        terr_l.append((tw - tgt_w).norm(dim=-1).detach().cpu().numpy().copy())
                        axis_err_l.append(axis_err.detach().cpu().numpy().copy())

                        yq = yaw_quat(robot.data.root_quat_w)
                        rel_act = quat_apply_inverse(yq, tw - robot.data.root_pos_w)
                        rel_cmd = quat_apply_inverse(yq, tgt_w - robot.data.root_pos_w)
                        ya_l.append(rel_act[:, 1].detach().cpu().numpy().copy())
                        yc_l.append(rel_cmd[:, 1].detach().cpu().numpy().copy())
                        aq_l.append(np.degrees(robot.data.joint_pos[:, arm_ids].detach().cpu().numpy().copy()))
                        cte_l.append(base_cmd.lateral_error.abs().detach().cpu().numpy().copy())
                        hdg_l.append(np.degrees(base_cmd.heading_error.abs().detach().cpu().numpy().copy()))
                        guard = getattr(raw_env, "_vd12_gun_guard", None)
                        if guard is not None:
                            clr_l.append(guard.window.minimum_m.detach().cpu().numpy().copy())

            raw_env._physics_step_callbacks.remove(cb)

            bz_arr = np.asarray(rec_bz[warmup_phys:], dtype=np.float64)
            roll_arr = np.asarray(rec_roll[warmup_phys:], dtype=np.float64)
            pitch_arr = np.asarray(rec_pitch[warmup_phys:], dtype=np.float64)
            ffz_arr = np.asarray(rec_ffz[warmup_phys:], dtype=np.float64)
            footz_arr = np.asarray(rec_footz[warmup_phys:], dtype=np.float64)
            toolfz_arr = np.asarray(rec_toolfz[warmup_phys:], dtype=np.float64)

            vx_arr = np.asarray(vx_l, dtype=np.float64)
            tz_arr = np.asarray(tz_l, dtype=np.float64)
            rim_arr = np.asarray(rim_l, dtype=np.float64)
            terr_arr = np.asarray(terr_l, dtype=np.float64)
            ya_arr = np.asarray(ya_l, dtype=np.float64)
            yc_arr = np.asarray(yc_l, dtype=np.float64)
            aq_arr = np.asarray(aq_l, dtype=np.float64)
            cte_arr = np.asarray(cte_l, dtype=np.float64)
            hdg_arr = np.asarray(hdg_l, dtype=np.float64)
            axerr_arr = np.asarray(axis_err_l, dtype=np.float64)
            clr_arr = np.asarray(clr_l, dtype=np.float64) if clr_l else None

            env_metrics = []
            for e in range(n_envs):
                m = compute_rollout_metrics(
                    physics_dt=physics_dt,
                    step_dt=step_dt,
                    resets=resets[e],
                    base_z_m=bz_arr[:, e],
                    roll_deg=roll_arr[:, e],
                    pitch_deg=pitch_arr[:, e],
                    foot_fz_n=ffz_arr[:, e, :],
                    foot_z_m=footz_arr[:, e, :],
                    vx_mps=vx_arr[:, e],
                    tcp_z_m=tz_arr[:, e],
                    tcp_err_m=terr_arr[:, e],
                    y_act_m=ya_arr[:, e],
                    y_cmd_m=yc_arr[:, e],
                    arm_q_deg=aq_arr[:, e, :],
                    min_rod_clearance_m=float(clr_arr[:, e].min()) if clr_arr is not None else float("nan"),
                    mode=mode,
                    arm_period_s=float(arm_periods[e]),
                )
                m["env_idx"] = e
                m["first_reset_s"] = first_reset_s[e]
                m["reset_reason"] = reset_reasons[e]
                m["cte_p50_mm"] = float(np.median(cte_arr[:, e]) * 1000.0)
                m["cte_p95_mm"] = float(np.percentile(cte_arr[:, e], 95) * 1000.0)
                m["cte_max_mm"] = float(cte_arr[:, e].max() * 1000.0)
                m["hdg_p50_deg"] = float(np.median(hdg_arr[:, e]))
                m["hdg_p95_deg"] = float(np.percentile(hdg_arr[:, e], 95))
                m["rim_z_mean_mm"] = float(rim_arr[:, e].mean() * 1000.0)
                m["rim_z_p05_mm"] = float(np.percentile(rim_arr[:, e], 5) * 1000.0)
                m["rim_z_min_mm"] = float(rim_arr[:, e].min() * 1000.0)
                m["tcp_z_min_mm"] = float(tz_arr[:, e].min() * 1000.0)
                m["gun_axis_p50_deg"] = float(np.median(axerr_arr[:, e]))
                m["gun_axis_p95_deg"] = float(np.percentile(axerr_arr[:, e], 95))
                m["tool_fz_peak_n"] = float(toolfz_arr[:, e].max())
                m["tool_contact_frac"] = float((toolfz_arr[:, e] > 1.0).mean())
                m["arm_amp_mm"] = float(arm_amps[e] * 1000.0)
                m["turn_angles_deg"] = [round(float(x), 1) for x in turn_angles_deg[e]]
                m["turn_count"] = int(turn_counts[e])
                env_metrics.append(m)

            surv = [m for m in env_metrics if m["resets"] == 0]
            pool = surv if surv else env_metrics
            summary = {
                "survived": len(surv),
                "total": n_envs,
                "resets_detail": [
                    f"e{m['env_idx']}:{m['reset_reason']}@{m['first_reset_s']:.1f}s"
                    for m in env_metrics if m["resets"] > 0
                ],
                "vx_mps": _mean([m["mean_vx_mps"] for m in pool]),
                "bz_p2p_mm": _med([m["base_z_p2p_mm"] for m in pool]),
                "pitch_p2p_deg": _med([m["pitch_p2p_deg"] for m in pool]),
                "roll_p2p_deg": _med([m["roll_p2p_deg"] for m in pool]),
                "beat": _med([m["beat_spacing_ratio"] for m in pool]),
                "rep_pct": _med([m["repeat_fraction"] * 100.0 for m in pool]),
                "all4": _med([m["all4_stance_fraction"] for m in pool]),
                "err_p50_mm": _med([m["tcp_err_p50_mm"] for m in pool]),
                "err_p95_mm": _med([m["tcp_err_p95_mm"] for m in pool]),
                "rim_mean_mm": _med([m["rim_z_mean_mm"] for m in pool]),
                "rim_min_mm": float(min(m["rim_z_min_mm"] for m in pool)),
                "tool_fz_peak_n": float(max(m["tool_fz_peak_n"] for m in pool)),
                "tool_contact_pct": _mean([m["tool_contact_frac"] * 100.0 for m in pool]),
                "cte_p50_mm": _med([m["cte_p50_mm"] for m in pool]),
                "cte_p95_mm": _med([m["cte_p95_mm"] for m in pool]),
                "hdg_p50_deg": _med([m["hdg_p50_deg"] for m in pool]),
                "axis_p50_deg": _med([m["gun_axis_p50_deg"] for m in pool]),
                "clr_min_mm": float(min(m["min_rod_clearance_mm"] for m in pool)),
                "envs": env_metrics,
            }
            if mode == "move":
                summary["move_gain"] = _med([m.get("move_amplitude_gain") for m in pool])
                summary["move_phase_deg"] = _med([m.get("move_phase_lag_deg") for m in pool])
                summary["move_y_err_mm"] = _med([m.get("move_y_err_p50_mm") for m in pool])
            ckpt_report["modes"][mode] = summary

            extra = ""
            if mode == "move":
                extra = (
                    f" gain={summary['move_gain']:.2f} ph={summary['move_phase_deg']:.1f}d"
                    f" |y|={summary['move_y_err_mm']:.1f}mm"
                )
            elif mode == "seam":
                extra = (
                    f" cte={summary['cte_p50_mm']:.1f}/{summary['cte_p95_mm']:.1f}mm"
                    f" hdg={summary['hdg_p50_deg']:.1f}d ax={summary['axis_p50_deg']:.1f}d"
                    f" rim={summary['rim_mean_mm']:.1f}(min {summary['rim_min_mm']:.1f})mm"
                    f" fz={summary['tool_fz_peak_n']:.1f}N({summary['tool_contact_pct']:.1f}%)"
                )
            rst = f" RST[{','.join(summary['resets_detail'])}]" if summary["resets_detail"] else ""
            print(
                f"  [{mode:4s}] surv={summary['survived']}/{n_envs} vx={summary['vx_mps']:.3f} "
                f"bz={summary['bz_p2p_mm']:.1f}mm p/r={summary['pitch_p2p_deg']:.2f}/{summary['roll_p2p_deg']:.2f}d "
                f"beat={summary['beat']:.2f} rep={summary['rep_pct']:.1f}% all4={summary['all4']:.2f} "
                f"err={summary['err_p50_mm']:.1f}/{summary['err_p95_mm']:.1f}mm clr={summary['clr_min_mm']:.1f}mm"
                f"{extra}{rst}",
                flush=True,
            )

        all_reports.append(ckpt_report)

    print("\n================ STAGE 3 SUMMARY (SEAM 28s x 4 curves) ================", flush=True)
    print(
        f"{'ckpt':>14} | {'surv':>4} {'vx':>5} {'bz':>5} {'p/r':>9} {'beat':>4} {'rep%':>5} | "
        f"{'err50/95':>10} {'cte50/95':>10} {'rim_m/min':>10} {'fz_pk':>6} {'clr':>5} | {'M_gain':>6}",
        flush=True,
    )
    for rep in all_reports:
        sm = rep["modes"].get("seam")
        mv = rep["modes"].get("move")
        if not sm:
            continue
        mg = f"{mv['move_gain']:.2f}" if mv and math.isfinite(mv.get("move_gain", float("nan"))) else "  n/a"
        print(
            f"{rep['name']:>14} | {sm['survived']}/{sm['total']:>2} {sm['vx_mps']:5.3f} {sm['bz_p2p_mm']:5.1f} "
            f"{sm['pitch_p2p_deg']:4.2f}/{sm['roll_p2p_deg']:4.2f} {sm['beat']:4.2f} {sm['rep_pct']:5.1f} | "
            f"{sm['err_p50_mm']:4.1f}/{sm['err_p95_mm']:5.1f} {sm['cte_p50_mm']:4.1f}/{sm['cte_p95_mm']:5.1f} "
            f"{sm['rim_mean_mm']:4.1f}/{sm['rim_min_mm']:5.1f} {sm['tool_fz_peak_n']:6.1f} {sm['clr_min_mm']:5.1f} | {mg:>6}",
            flush=True,
        )

    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
        print(f"[VE1 TRACK EVAL] Saved JSON to {out}", flush=True)

    env.close()
    return 0


if __name__ == "__main__":
    code = main()
    os._exit(code)
