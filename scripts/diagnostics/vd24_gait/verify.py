"""Predefined held-out test sets for R5k-SIM with paired stock R5j comparisons."""

import argparse
from dataclasses import replace
import json

import numpy as np

from bench import Case, matrix
from supervisor import R5K
from r5k_sim import OUT

DELAYS = (0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40)
CANDIDATE = R5K


def paired(case, folder=None):
    return [
        (name, case, cfg, None if folder is None else folder / name)
        for name, cfg in [("R5j", None), ("R5k", CANDIDATE)]
    ]


def runs(name):
    jobs = []
    if name == "matched":
        for delay in DELAYS:
            jobs.extend(paired(Case(delay_ms=delay), OUT / "matched" / str(delay)))
    elif name == "range":
        for delay in DELAYS:
            for index in range(10):
                case = Case(
                    delay_ms=delay,
                    mass=(0.65, 0.8, 1.0, 1.2, 1.45)[index % 5],
                    friction=0.75 if index < 5 else 1.08,
                    lag_ms=100 if index % 2 else 140,
                )
                jobs.extend(paired(case))
    elif name in ("clock", "clock_cross"):
        for delay in (4, 12, 20):
            for index in range(10):
                case = Case(
                    timing="jitter",
                    delay_ms=delay,
                    mass=0.82 + 0.04 * index,
                    seed=601 + index,
                    stop_s=9.0 + index * 0.06,
                    road=("straight", "left", "right")[index % 3],
                )
                adjusted = replace(case, timing="scheduled")
                if name == "clock_cross":
                    jobs.extend([("R5j", adjusted, None, None), ("R5k", case, CANDIDATE, None)])
                else:
                    jobs.extend([("R5j", case, None, None), ("R5k", adjusted, CANDIDATE, None)])
    elif name == "interrupt":
        for reason in ("gap", "repeat", "stale", "brake_gap", "impact", "brake_impact", "vision", "burst"):
            for index in range(10):
                case = Case(
                    timing="scheduled",
                    delay_ms=(4, 12, 16, 20, 24)[index % 5],
                    mass=0.75 + 0.06 * index,
                    seed=771 + index,
                    stop_s=6.4 + index * 0.11,
                    road=("straight", "left", "right")[index % 3],
                    fault=reason,
                )
                jobs.append(("R5k", case, CANDIDATE, None))
    elif name == "braking":
        for stop_s in (0.2, 0.6, 1.0, 1.4, 1.8, 2.4, 3.6, 5.5, 6.04, 6.30):
            for delay in (0, 8, 16, 24, 32):
                jobs.extend(paired(Case(stop_s=stop_s, delay_ms=delay)))
    elif name == "steady":
        for index, delay in enumerate((0, 0, 4, 4, 8, 8, 12, 12, 16, 20)):
            case = Case(road="straight", timing="scheduled", seed=1487 + index, delay_ms=delay, stop_s=60.0)
            jobs.extend(paired(case))
    elif name == "unseen":
        rng = np.random.default_rng(768311)
        for index in range(100):
            case = Case(
                timing="scheduled",
                delay_ms=int(rng.choice(np.arange(0, 22, 2))),
                mass=float(rng.uniform(0.6, 1.5)),
                friction=float(rng.uniform(0.65, 1.15)),
                lag_ms=int(rng.choice(np.arange(90, 162, 2))),
                seed=8011 + index,
                stop_s=float(rng.uniform(5.0, 13.0)),
                road=("straight", "left", "right")[index % 3],
            )
            jobs.extend(paired(case))
    else:
        raise ValueError(name)
    return jobs


def motion_ok(row):
    return bool(
        row["stable_stop"]
        and row["stop_reason"] == "X"
        and row["trip"] is None
        and row["walk_speed"] is not None
        and row["walk_speed"] >= 0.12
        and row["min_clearance_mm"] >= 5.0
        and row["qd_peak"] < 11.5
        and row["rapid_return_chain"] < 2
        and row["stop_travel_m"] <= 0.20
        and row["settled_after_s"] <= 1.5
    )


def checks(data):
    return {
        version: dict(
            count=len(rows),
            finished=sum(row["stable_stop"] and not row["early"] for row in rows),
            motion=sum(motion_ok(row) for row in rows),
            stopped=sum(row["stable_stop"] for row in rows),
            faults=sum(row["error"] is not None for row in rows),
            contacts=sum(bool(row["contacts"]) for row in rows),
            triggered=sum(row["trip"] is not None for row in rows),
            max_jump=round(max(row["max_jump"] for row in rows), 3),
            worst_qd=round(max(row["qd_peak"] for row in rows), 2),
        )
        for version in dict.fromkeys(row["version"] for row in data)
        for rows in [[row for row in data if row["version"] == version]]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--prefix", default="final_")
    parser.add_argument("--candidate-only", action="store_true")
    args = parser.parse_args()
    for group in args.groups:
        jobs = runs(group)
        jobs = [
            (
                name,
                case,
                cfg,
                OUT / (args.prefix + "matched") / str(case.delay_ms) / name if folder else None,
            )
            for name, case, cfg, folder in jobs
            if cfg is not None or not args.candidate_only
        ]
        items = matrix(jobs, args.prefix + group, workers=args.workers)
        print(group, json.dumps(checks(items)), flush=True)
