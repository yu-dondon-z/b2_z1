#!/usr/bin/env python3
"""Compare actual, pre-reset Isaac VD14/VD20 fixed-straight logs on a common horizon."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from review_vd15_stage import read_trace, score
from review_vd14_play import distribution, rotation_wxyz
from analyze_vd12_play import Settings, filtered_metrics, legacy_metrics


def read_case(path):
    manifest = json.loads((path / "manifest.json").read_text())
    if (manifest["task"] not in ("Unitree-b2z1-VD14-Velocity", "Unitree-b2z1-VD20-Velocity")
            or not manifest["fixed_straight"] or manifest["num_envs"] != 1
            or manifest["reset_mode"] != "nominal" or not manifest["real_terminations_retained"]):
        raise ValueError(f"Not a checked fixed-straight trial: {path}")
    trial = read_trace(path)
    with gzip.open(path / "physics_200hz.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    with gzip.open(path / "actor_50hz.jsonl.gz", "rt") as stream:
        actors = [json.loads(line) for line in stream]
    startup = manifest["startup_duration_s"]
    commands = [a["observations"][0][:3] for a in actors if a["time_s"] >= startup]
    if commands and not np.allclose(commands, [.2, 0., 0.], atol=1e-6, rtol=0):
        raise ValueError(f"Actor did not receive the fixed command after startup: {path}")
    for key in ("base_linear_velocity_b_m_s", "tcp_quaternion_wxyz"):
        trial["data"][key] = np.array([r[key][0] for r in rows])
    points = np.asarray(manifest["straight_polyline_w"])[0]
    tangent = points[-1, :2] - points[0, :2]
    tangent /= np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0]])
    if np.max(np.abs((points[:, :2] - points[0, :2]) @ normal)) > 1e-5:
        raise ValueError(f"Teacher path is not straight: {path}")
    return trial, manifest, points, tangent, normal


def report(trials):
    first = trials[0][1]
    settings = ("seed", "work_distance_m", "geometry_profile", "mount_profile", "posture_profile",
                "training_settings_verified", "startup_duration_s", "diagnostic_disabled_interval_events",
                "diagnostic_policy_noise_disabled", "physics_dt_s", "control_dt_s", "joint_names", "foot_names")
    for _, manifest, points, _, _ in trials[1:]:
        if (any(manifest[k] != first[k] for k in settings)
                or not np.allclose(points, trials[0][2], atol=1e-6, rtol=0)):
            raise ValueError("Trial setup or teacher path differs across checkpoints")
    end = min(case[0]["summary"]["duration_s"] for case in trials)
    if end < 6.:
        raise ValueError(f"Only {end:.3f} s of common data; inspect early stop without comparing steady gait")
    left, right = 3., end - 1.
    results = []
    filters = legacy_metrics()
    for trial, manifest, points, tangent, normal in trials:
        d, motion = trial["data"], score(trial, end)
        t = d["times"]
        mask = (t >= left - 1e-9) & (t <= right + 1e-9)
        base = d["base"][mask]
        vx, vy, _ = d["base_linear_velocity_b_m_s"][mask].T
        lateral_error = (base[:, :2] - points[0, :2]) @ normal
        orientation = np.array([rotation_wxyz(q) for q in d["quat"][mask]])
        gun = np.array([rotation_wxyz(q) for q in d["tcp_quaternion_wxyz"][mask]])
        heading = orientation[:, :2, 0]
        gun_axis = gun[:, :2, 0]
        gun_axis_base = np.einsum("nji,nj->ni", orientation, gun[:, :, 0])[:, :2]
        path_frame = np.array([[*tangent, 0.], [*normal, 0.], [0., 0., 1.]])
        common = t <= end + 1e-9
        path_motion = filtered_metrics(d["tcp"][common] @ path_frame.T, d["target"][common] @ path_frame.T,
                                       t[common], Settings(), filters)

        def directed_error(axis, direction, cross_axis):
            valid = np.linalg.norm(axis, axis=-1) > .05
            return distribution(np.abs(np.degrees(np.arctan2(
                axis[valid] @ cross_axis, axis[valid] @ direction))))

        results.append(dict(
            **{k: v for k, v in trial.items() if k != "data"},
            task=manifest["task"], mean_body_vx_mps=float(vx.mean()),
            mean_absolute_body_vy_mps=float(np.abs(vy).mean()),
            net_progress_along_path_m=float((base[-1, :2] - base[0, :2]) @ tangent),
            mean_path_progress_mps=float(((base[-1, :2] - base[0, :2]) @ tangent) / (t[mask][-1]-t[mask][0])),
            body_path_yaw_error_deg=directed_error(heading, tangent, normal),
            gun_path_yaw_error_deg=directed_error(gun_axis, -tangent, -normal),
            gun_body_yaw_error_deg=directed_error(gun_axis_base, np.array([-1., 0.]), np.array([0., -1.])),
            path_cross_track_error_m=distribution(np.abs(lateral_error)), motion=motion,
            tcp_path_normal_highpass_3hz_rms_mm=path_motion["actual_tcp_world_highpass_3hz"]["y_rms_mm"],
            tcp_tracking_path_normal_bandpass_0p5_3hz_rms_mm=path_motion["tracking_error_world_bandpass_0p5_3hz"]["y_rms_mm"],
        ))
    return dict(common_horizon_s=end, steady_window_s=[left, right], command_after_startup=[.2, 0., 0.],
                checked_setup={k: first[k] for k in settings}, results=results,
                scope="Single nominal first episode per policy, no observation noise or interval pushes; "
                      "200 Hz samples, no training or vision; gait events from 2 s onward; "
                      "same time, not necessarily same speed. No deployment acceptance.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, nargs=3, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = report([read_case(p) for p in args.logs])
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
