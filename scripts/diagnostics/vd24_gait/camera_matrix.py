"""Paired end-to-end camera runs. Only simulated inputs and simulated buttons."""

import argparse

from plant import Case
from vision_test import run
from verify import CANDIDATE


def groups():
    for index in range(10):
        side = (
            "straight",
            "left",
            "right",
            "straight",
            "left",
            "right",
            "straight",
            "left",
            "right",
            "straight",
        )[index]
        delay = (0, 4, 4, 8, 8, 12, 12, 16, 16, 20)[index]
        case = Case(
            road=side,
            seed=565 + index,
            timing="field",
            delay_ms=delay,
            stop_s=12.0 if side == "straight" else 15.0,
        )
        opts = dict(
            offset=(0.0, -0.015, 0.015, 0.025, 0.0)[index % 5],
            yaw=(0.0, 1.0, -1.0, -1.0, 1.0)[index % 5],
            save=True,
            curve_start=-0.40,
            curvature=0.30,
            period=0.28 + 0.02 * (index % 3),
            lag=0.32 + 0.03 * (index % 4),
        )
        yield (index, case, opts)
    for index, delay in enumerate((28, 36, 40, 44)):
        yield (
            10 + index,
            Case(road="straight", seed=861 + index, timing="field", delay_ms=delay, stop_s=10.0),
            dict(save=True),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("R5j", "R5k"), required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=14)
    parser.add_argument("--prefix", default="final_")
    args = parser.parse_args()
    config = CANDIDATE if args.version == "R5k" else None
    run(
        [
            (f"{args.prefix}{args.version}_{number:02}", config, case, opts)
            for number, case, opts in groups()
            if args.start <= number < args.end
        ]
    )
