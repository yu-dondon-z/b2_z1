#!/usr/bin/env python3
"""Replay VD15 event logic on existing 200 Hz foot logs, without a simulator.

Physics-only logs lack the live velocity command: this deliberately assumes a
moving command after startup. It audits event detection, not exact training
reward totals or visual-wait gating. No contact labels are invented.
"""
import argparse
import gzip
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "source/b2_z1/b2_z1"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def replay(path, profile, tracker_type):
    tracker = tracker_type(1, "cpu", .005, profile)
    peaks = [[] for _ in range(4)]
    repeats = np.zeros(4, dtype=int)
    costs = np.zeros(3)
    count, previous_time, previous_episode = 0, None, None
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            time = row["time_s"]
            if previous_time is not None and not np.isclose(time - previous_time, .005, atol=1e-6):
                raise ValueError("Expected complete, evenly sampled 200 Hz log")
            previous_time = time
            episode = row.get("episode_actor_step")
            if isinstance(episode, list):
                if len(episode) != 1:
                    raise ValueError("Offline replay currently requires a single-environment log")
                episode = episode[0]
            if episode is not None and previous_episode is not None and episode < previous_episode:
                tracker.reset()
            previous_episode = episode
            force = np.asarray(row.get("foot_contact_force_w", row.get("foot_force_world_n")))
            if force.ndim == 3:
                force = force[0]
            if "foot_surface_height_m" in row:
                clearance = np.asarray(row["foot_surface_height_m"]).reshape(4)
            else:
                clearance = np.array(row["foot_position_world_m"])[:, 2] - profile["foot_radius_m"]
            age_s = time if episode is None else episode * .02
            active = torch.tensor([age_s >= profile["active_after_s"]])
            result = tracker.step(torch.as_tensor(np.asarray(clearance)[None], dtype=torch.float),
                                  torch.tensor(force, dtype=torch.float)[None, :, 2], active)
            for j in range(4):
                if result["landing"][0, j]:
                    peaks[j].append(float(result["peak_at_landing_m"][0, j]) * 1000)
            repeats += result["repeat_cost"][0].numpy().astype(int)
            costs[0] += float(result["clearance_cost"].mean())
            costs[1] += float(result["repeat_cost"].mean())
            costs[2] += float(result["overdue_cost"].mean()) * .005
            count += 1
    return {
        "source": str(path.resolve()), "samples": count, "duration_s": count * .005,
        "note": "Measured force and position; assumes moving command, not exact command-gated reward replay.",
        "feet": {name: {"landing_count": len(values), "repeat_count": int(repeats[j]),
                         "peak_clearance_mm_q10_q50_q90": np.quantile(values, [.1, .5, .9]).tolist() if values else None,
                         "below_25mm_fraction": float(np.mean(np.asarray(values) < 25)) if values else None}
                 for j, (name, values) in enumerate(zip(profile["foot_names"], peaks))},
        "hypothetical_integrated_weighted_cost": {
            "clearance": float(costs[0] * profile["clearance_weight"]),
            "rhythm_repeat_plus_overdue": float((costs[1] + costs[2]) * profile["rhythm_weight"]),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    package = ModuleType("vd15_offline_assets")
    package.__path__ = [str(SOURCE / "assets")]
    sys.modules[package.__name__] = package
    contract = load("vd15_offline_assets.vd15_contract", SOURCE / "assets/vd15_contract.py")
    gait = load("vd15_offline_gait", SOURCE / "tasks/manager_based/b2_z1/mdp/vd15_gait.py")
    result = {"profile": contract.gait_profile(), "logs": [replay(p, contract.gait_profile(), gait.SwingTracker)
                                                         for p in args.logs]}
    formatted = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(formatted + "\n")
    print(formatted)


if __name__ == "__main__":
    main()
