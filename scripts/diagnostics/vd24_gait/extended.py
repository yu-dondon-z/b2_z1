"""Independent runs with both rendered cameras, actual neural detector and synthetic jitter."""

import argparse
from plant import Case
from vision_test import run
from verify import CANDIDATE


def jobs():
    delays = (0, 4, 8, 12, 16, 20, 4, 8, 12, 16)
    sides = (
        "straight",
        "left",
        "right",
        "straight",
        "left",
        "right",
        "straight",
        "right",
        "left",
        "straight",
    )
    for index, delay in enumerate(delays):
        case = Case(
            road=sides[index],
            seed=963 + index,
            timing="scheduled",
            delay_ms=delay,
            stop_s=24.0 if index < 6 else 20.0,
        )
        opts = dict(
            offset=(0.0, -0.01, 0.01)[index % 3],
            yaw=(0.0, 0.7, -0.7)[index % 3],
            save=True,
            curve_start=-0.30,
            curvature=0.22,
            period=0.30,
            lag=0.37,
        )
        yield f"extended_{index:02}", CANDIDATE, case, opts


def endurance(version):
    """Stay in closed loop long enough to pass the first full six-metre bend."""
    config = CANDIDATE if version == "R5k" else None
    for index, delay in enumerate((0, 0, 4, 4, 8, 8, 12, 12, 16, 20)):
        road = ("straight", "left", "right", "left", "straight", "right", "left", "right", "left", "right")[
            index
        ]
        case = Case(road=road, seed=1487 + index, timing="scheduled", delay_ms=delay, stop_s=60.0)
        opts = dict(
            offset=(0.0, 0.01, -0.01)[index % 3],
            yaw=(0.0, -0.7, 0.7)[index % 3],
            save=True,
            curve_start=-0.30,
            curvature=0.22,
            period=0.30,
            lag=0.37,
        )
        yield f"long_{version}_{index:02}", config, case, opts


def holdout():
    """Fresh paired cases for front re-fit verification after the original suite."""
    for i in range(10):
        case = Case(
            road=("left", "right")[i % 2],
            seed=53021 + i,
            timing="scheduled",
            delay_ms=(0, 4, 8, 12, 16)[i // 2],
            stop_s=38.0,
        )
        opts = dict(
            offset=(0.015, -0.010, 0.005, -0.02, 0.01)[i % 5],
            yaw=(-1.0, 0.8, 0.5, -0.6, 1.0)[i % 5],
            save=True,
            curve_start=-0.25,
            curvature=0.26,
            period=(0.28, 0.30, 0.32)[i % 3],
            lag=(0.33, 0.36, 0.39, 0.42)[i % 4],
        )
        yield f"holdout_R5k_{i:02}", CANDIDATE, case, opts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=10)
    parser.add_argument("--long-version", choices=("R5j", "R5k"))
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    selected = endurance(args.long_version) if args.long_version else jobs()
    if args.holdout:
        selected = holdout()
    run(list(selected)[args.start : args.end])
