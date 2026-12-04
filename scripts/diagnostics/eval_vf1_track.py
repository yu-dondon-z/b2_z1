#!/usr/bin/env python3
"""Single-process 200 Hz deterministic evaluator for VF1 closed-loop checkpoints.

Evaluates one or more VF1 checkpoints across:
  - `hold`, `move`, `seam` (clean nominal)
  - `seam_bias` (closed-loop disturbance rejection: +40 mm unmodeled lateral tip bias
    and 25 mm shifted clearance — directly verifies true closed-loop error cancellation).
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
    "track": "Unitree-b2ar5-VF1-Track",
    "track-rear-fov": "Unitree-b2ar5-VF1-TrackRearFov",
    "speed-track": "Unitree-b2ar5-VF4-SpeedTrack",
}
EXERCISE_TO_ID = {"hold": 0, "move": 1, "seam": 2, "seam_bias": 2}
TERM_NAMES = ("tool_support", "base_contact", "bad_orientation", "vd12_gun_exclusion", "time_out")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VF1/VF2/VF3/VF4 200 Hz multi-checkpoint closed-loop evaluator.")
    parser.add_argument("--series", choices=("auto", "vf1", "vf3", "vf4"), default="auto", help="Policy series (auto detects from checkpoint).")
    parser.add_argument("--stage", choices=tuple(STAGE_TO_TASK), default="track")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="VF1/VF3/VF4 checkpoint paths to evaluate.")
    parser.add_argument("--modes", type=str, default="hold,move,seam,seam_bias", help="Comma-separated eval modes.")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--curvature", type=float, default=None, help="Optional curve max/turn curvature override (1/m).")
    parser.add_argument("--bias-y-m", type=float, default=0.040, help="Lateral TCP bias injected in seam_bias mode (m).")
    parser.add_argument("--bias-clearance-m", type=float, default=0.025, help="Shifted clearance in seam_bias mode (m).")
    parser.add_argument("--speed-scale", type=float, default=1.0, help="VF4 cruise speed scale multiplier (1.0 = 0.20 m/s).")
    parser.add_argument("--slip-scale", type=float, default=None, help="VF4 onboard estimator slip-scale override (e.g. 0.92).")
    parser.add_argument("--vel-bias-mps", type=float, default=None, help="VF4 onboard estimator velocity bias override (m/s, e.g. 0.025).")
    parser.add_argument("--hold-duration", type=float, default=18.0)
    parser.add_argument("--move-duration", type=float, default=20.0)
    parser.add_argument("--seam-duration", type=float, default=28.0)
    parser.add_argument("--warmup", type=float, default=3.0)
    parser.add_argument(
        "--noisy-sensor",
        action="store_true",
        help="Keep realistic 25 Hz ZOH, latency FIFO, Gaussian noise, and dropout active during eval.",
    )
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
            print(f"[VF1 TRACK EVAL] Missing checkpoint: {p}", file=sys.stderr, flush=True)
            return 1

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    durations = {
        "hold": args.hold_duration,
        "move": args.move_duration,
        "seam": args.seam_duration,
        "seam_bias": args.seam_duration,
    }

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
    from b2_z1.tasks.manager_based.b2_z1.agents.rsl_rl_ppo_cfg import (
        VF1PPORunnerCfg,
        VF3PPORunnerCfg,
        VF4PPORunnerCfg,
    )
    from b2_z1.tasks.manager_based.b2_z1.mdp.tcp_frame import quat_apply, tcp_pose_w, tcp_velocity_w
    from b2_z1.tasks.manager_based.b2_z1.mdp.vd10_geometry import cylinder_surface_min_z

    series = args.series
    if series == "auto":
        first_ckpt = torch.load(str(ckpts[0]), map_location="cpu", weights_only=False)
        exp_name = first_ckpt.get("training_experiment_name")
        if exp_name == "b2_ar5_vf4_constant_speed_amp":
            series = "vf4"
        elif exp_name == "b2_ar5_vf3_split_closed_loop_amp":
            series = "vf3"
        else:
            series = "vf1"

    if series == "vf4":
        task_id = "Unitree-b2ar5-VF4-SpeedTrack"
    else:
        task_id = STAGE_TO_TASK[args.stage]
        if series == "vf3":
            task_id = task_id.replace("Unitree-b2ar5-VF1-", "Unitree-b2ar5-VF3-")
    env_cfg = parse_env_cfg(task_id, device=args.device, num_envs=args.num_envs)
    env_cfg.seed = args.seed
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.events.push_robot = None
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.reference_state_initialization_prob = 0.0
    if args.curvature is not None:
        env_cfg.commands.base_velocity.max_curvature = float(args.curvature)
        env_cfg.commands.base_velocity.turn_curvature = max(float(args.curvature), 1e-6)

    env = gym.make(task_id, cfg=env_cfg)
    raw_env = env.unwrapped
    base_cmd = raw_env.command_manager.get_term("base_velocity")
    ee_cmd = raw_env.command_manager.get_term("ee_target")
    if series == "vf4":
        agent_cfg = VF4PPORunnerCfg()
    elif series == "vf3":
        agent_cfg = VF3PPORunnerCfg()
    else:
        agent_cfg = VF1PPORunnerCfg()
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
            if hasattr(base_cmd, "eval_stop_override"):
                base_cmd.eval_stop_override = {
                    "enabled": False,
                    "start_hold_s": 0.0,
                    "start_ramp_s": 1.5,
                    "cruise_speed_scale": float(args.speed_scale),
                }
            ee_cmd.eval_clean_sensor = not bool(args.noisy_sensor)
            if hasattr(ee_cmd, "eval_override_slip_scale"):
                ee_cmd.eval_override_slip_scale = args.slip_scale
                ee_cmd.eval_override_vel_bias_mps = args.vel_bias_mps
            if mode == "seam_bias":
                ee_cmd.eval_override_bias_b = torch.tensor([0.0, float(args.bias_y_m), 0.0], device=args.device)
                ee_cmd.eval_override_clearance_m = float(args.bias_clearance_m)
            else:
                ee_cmd.eval_override_bias_b = None
                ee_cmd.eval_override_clearance_m = None

            rec_bz, rec_roll, rec_pitch, rec_ffz, rec_footz, rec_toolfz = [], [], [], [], [], []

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

                resets = [0] * n_envs
                first_reset_s: list[float | None] = [None] * n_envs
                reset_reasons: list[str] = [""] * n_envs

                vx_l, tz_l, rim_l, terr_l, lat_l, zerr_l = [], [], [], [], [], []
                ya_l, yc_l, aq_l, clr_l, axis_err_l = [], [], [], [], []
                vtan_l, vtan_err_l, tcpx_l, vest_err_l = [], [], [], []

                for s in range(steps):
                    actions = policy(obs)
                    obs, _, dones, _ = vec_env.step(actions)
                    done_np = dones.detach().cpu().numpy().astype(bool)
                    if done_np.any():
                        term_flags = {
                            tn: raw_env.termination_manager.get_term(tn).detach().cpu().numpy().astype(bool)
                            for tn in TERM_NAMES
                            if tn in raw_env.termination_manager.active_terms
                        }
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
                        tgt_w = ee_cmd.true_target_pos_w
                        tgt_q = ee_cmd._get_target_quat_w()
                        axis_act = quat_apply(tq, x_unit)
                        axis_tgt = quat_apply(tgt_q, x_unit)
                        dot = (axis_act * axis_tgt).sum(dim=-1).clamp(-1.0, 1.0)
                        axis_err = torch.rad2deg(torch.acos(dot))
                        rim_z = cylinder_surface_min_z(tw, axis_act)

                        lat_abs = ee_cmd.true_lat_err.abs()
                        z_abs = ee_cmd.true_z_err.abs()
                        line_err = torch.hypot(lat_abs, z_abs)

                        tz_l.append(tw[:, 2].detach().cpu().numpy().copy())
                        rim_l.append(rim_z.detach().cpu().numpy().copy())
                        terr_l.append(line_err.detach().cpu().numpy().copy())
                        lat_l.append(lat_abs.detach().cpu().numpy().copy())
                        zerr_l.append(z_abs.detach().cpu().numpy().copy())
                        axis_err_l.append(axis_err.detach().cpu().numpy().copy())

                        yq = yaw_quat(robot.data.root_quat_w)
                        rel_act = quat_apply_inverse(yq, tw - robot.data.root_pos_w)
                        rel_cmd = quat_apply_inverse(yq, tgt_w - robot.data.root_pos_w)
                        ya_l.append(rel_act[:, 1].detach().cpu().numpy().copy())
                        yc_l.append(rel_cmd[:, 1].detach().cpu().numpy().copy())
                        tcpx_l.append(rel_act[:, 0].detach().cpu().numpy().copy())
                        v_tcp_w, _ = tcp_velocity_w(robot)
                        if hasattr(ee_cmd, "true_tangent_xy_w"):
                            tan_w = ee_cmd.true_tangent_xy_w
                        else:
                            tan_b3 = torch.zeros_like(tw)
                            tan_b3[:, :2] = ee_cmd.true_tangent_xy_b
                            tan_w = quat_apply(yq, tan_b3)[:, :2]
                        v_tan = (v_tcp_w[:, :2] * tan_w).sum(dim=-1)
                        v_tgt = torch.linalg.vector_norm(base_cmd.vel_command_b[:, :2], dim=-1)
                        vtan_l.append(v_tan.detach().cpu().numpy().copy())
                        vtan_err_l.append((v_tan - v_tgt).abs().detach().cpu().numpy().copy())
                        if hasattr(ee_cmd, "est_v_tcp_tan"):
                            vest_err_l.append((ee_cmd.est_v_tcp_tan - v_tan).abs().detach().cpu().numpy().copy())
                        aq_l.append(np.degrees(robot.data.joint_pos[:, arm_ids].detach().cpu().numpy().copy()))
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
            lat_arr = np.asarray(lat_l, dtype=np.float64)
            zerr_arr = np.asarray(zerr_l, dtype=np.float64)
            ya_arr = np.asarray(ya_l, dtype=np.float64)
            yc_arr = np.asarray(yc_l, dtype=np.float64)
            aq_arr = np.asarray(aq_l, dtype=np.float64)
            axerr_arr = np.asarray(axis_err_l, dtype=np.float64)
            clr_arr = np.asarray(clr_l, dtype=np.float64) if clr_l else None
            vtan_arr = np.asarray(vtan_l, dtype=np.float64)
            vtan_err_arr = np.asarray(vtan_err_l, dtype=np.float64)
            tcpx_arr = np.asarray(tcpx_l, dtype=np.float64)
            vest_err_arr = np.asarray(vest_err_l, dtype=np.float64) if vest_err_l else None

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
                    mode="seam" if mode == "seam_bias" else mode,
                    arm_period_s=float(arm_periods[e]),
                )
                m["env_idx"] = e
                m["first_reset_s"] = first_reset_s[e]
                m["reset_reason"] = reset_reasons[e]
                m["lat_p50_mm"] = float(np.median(lat_arr[:, e]) * 1000.0)
                m["lat_p95_mm"] = float(np.percentile(lat_arr[:, e], 95) * 1000.0)
                m["z_err_p50_mm"] = float(np.median(zerr_arr[:, e]) * 1000.0)
                m["z_err_p95_mm"] = float(np.percentile(zerr_arr[:, e], 95) * 1000.0)
                m["rim_z_mean_mm"] = float(rim_arr[:, e].mean() * 1000.0)
                m["rim_z_min_mm"] = float(rim_arr[:, e].min() * 1000.0)
                m["gun_axis_p50_deg"] = float(np.median(axerr_arr[:, e]))
                m["tool_fz_peak_n"] = float(toolfz_arr[:, e].max())
                vt_e = vtan_arr[:, e]
                vt_mean = float(vt_e.mean())
                vt_std = float(vt_e.std())
                m["v_tcp_tan_mean_mps"] = vt_mean
                m["v_tcp_tan_std_mps"] = vt_std
                m["v_tcp_tan_cv_pct"] = float(100.0 * vt_std / max(abs(vt_mean), 1e-4))
                m["v_tcp_tan_p05_mps"] = float(np.percentile(vt_e, 5))
                m["v_tcp_tan_p95_mps"] = float(np.percentile(vt_e, 95))
                m["v_tcp_tan_err_p50_mps"] = float(np.median(vtan_err_arr[:, e]))
                m["v_tcp_tan_err_p95_mps"] = float(np.percentile(vtan_err_arr[:, e], 95))
                m["tcp_x_b_mean_m"] = float(tcpx_arr[:, e].mean())
                m["tcp_x_b_span_mm"] = float((tcpx_arr[:, e].max() - tcpx_arr[:, e].min()) * 1000.0)
                if vest_err_arr is not None:
                    m["v_est_err_p50_mps"] = float(np.median(vest_err_arr[:, e]))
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
                "lat_p50_mm": _med([m["lat_p50_mm"] for m in pool]),
                "lat_p95_mm": _med([m["lat_p95_mm"] for m in pool]),
                "z_p50_mm": _med([m["z_err_p50_mm"] for m in pool]),
                "z_p95_mm": _med([m["z_err_p95_mm"] for m in pool]),
                "line_p50_mm": _med([m["tcp_err_p50_mm"] for m in pool]),
                "line_p95_mm": _med([m["tcp_err_p95_mm"] for m in pool]),
                "rim_mean_mm": _med([m["rim_z_mean_mm"] for m in pool]),
                "rim_min_mm": float(min(m["rim_z_min_mm"] for m in pool)),
                "tool_fz_peak_n": float(max(m["tool_fz_peak_n"] for m in pool)),
                "axis_p50_deg": _med([m["gun_axis_p50_deg"] for m in pool]),
                "clr_min_mm": float(min(m["min_rod_clearance_mm"] for m in pool)),
                "v_tan_mean_mps": _mean([m["v_tcp_tan_mean_mps"] for m in pool]),
                "v_tan_std_mps": _med([m["v_tcp_tan_std_mps"] for m in pool]),
                "v_tan_cv_pct": _med([m["v_tcp_tan_cv_pct"] for m in pool]),
                "v_tan_err_p50_mps": _med([m["v_tcp_tan_err_p50_mps"] for m in pool]),
                "v_tan_err_p95_mps": _med([m["v_tcp_tan_err_p95_mps"] for m in pool]),
                "tcp_x_b_mean_m": _mean([m["tcp_x_b_mean_m"] for m in pool]),
                "tcp_x_b_span_mm": _med([m["tcp_x_b_span_mm"] for m in pool]),
                "envs": env_metrics,
            }
            if vest_err_arr is not None:
                summary["v_est_err_p50_mps"] = _med([m["v_est_err_p50_mps"] for m in pool])
            if mode == "move":
                summary["move_gain"] = _med([m.get("move_amplitude_gain") for m in pool])
                summary["move_phase_deg"] = _med([m.get("move_phase_lag_deg") for m in pool])
            ckpt_report["modes"][mode] = summary

            rst = f" RST[{','.join(summary['resets_detail'])}]" if summary["resets_detail"] else ""
            print(
                f"  [{mode:9s}] surv={summary['survived']}/{n_envs} vx={summary['vx_mps']:.3f} "
                f"v_tan={summary['v_tan_mean_mps']:.3f}±{summary['v_tan_std_mps']:.3f}(CV={summary['v_tan_cv_pct']:.1f}%) "
                f"x_b={summary['tcp_x_b_mean_m']:.3f}({summary['tcp_x_b_span_mm']:.0f}mm) "
                f"bz={summary['bz_p2p_mm']:.1f}mm beat={summary['beat']:.2f} "
                f"lat={summary['lat_p50_mm']:.1f}/{summary['lat_p95_mm']:.1f}mm "
                f"z={summary['z_p50_mm']:.1f}/{summary['z_p95_mm']:.1f}mm "
                f"rim={summary['rim_mean_mm']:.1f}(min {summary['rim_min_mm']:.1f})mm "
                f"fz={summary['tool_fz_peak_n']:.1f}N clr={summary['clr_min_mm']:.1f}mm{rst}",
                flush=True,
            )

        all_reports.append(ckpt_report)

    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
        print(f"[VF1 TRACK EVAL] Saved JSON to {out}", flush=True)

    env.close()
    return 0


if __name__ == "__main__":
    code = main()
    os._exit(code)
