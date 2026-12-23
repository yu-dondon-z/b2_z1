"""Camera-only A/B check inside the standalone simulator. No field files are modified.

The ordinary VD12 fit can use another candidate when the first one is rejected.
Only the rear-occlusion fallback in R5j repeats the forward fit with one candidate.
Try the original ranked method there, and only after that precise failure.
"""

import argparse
from collections import Counter
from unittest.mock import patch

from vision_test import run, baseline
from extended import endurance, jobs, holdout
from camera_matrix import groups
from verify import CANDIDATE
from r5k_sim import OUT
from front_geometry import NoMotionBoardVisualController
import vd5_visual_control
import json

STOCK_FRONT = vd5_visual_control.front_visual_command
FIT_ERROR = "front seam has insufficient robust inlier support"


class FitCheck(NoMotionBoardVisualController):
    events = []

    def _validate(self, packet, now):
        def on_rear_fallback(points, plane, speed):
            try:
                return STOCK_FRONT(points, plane, speed)
            except ValueError as exc:
                if str(exc) != FIT_ERROR:
                    raise
                result = self._front_visual_command(points, plane)
                command, detail = result
                self.events.append(
                    dict(
                        sequence=packet["front"]["sequence"],
                        stamp=packet["front"]["capture_timestamp"],
                        rank=detail["front_fit_candidate_rank"],
                        support=detail["front_fit_inlier_count"],
                        span=detail["front_fit_inlier_span_m"],
                        yaw_rate=float(command[2]),
                    )
                )
                return result

        # The stock method uses a function-local import for this second fit.
        # VD12's usual method uses its own unmodified reference. Scoped to one
        # synchronous invocation in the simulator's single control thread.
        with patch.object(vd5_visual_control, "front_visual_command", on_rear_fallback):
            return super()._validate(packet, now)


def trials(name):
    if name == "holdout":
        return list(holdout())
    if name == "long":
        return list(endurance("R5k"))
    if name == "extended":
        return list(jobs())
    if name == "short":
        return [(f"final_R5k_{index:02}", CANDIDATE, case, opts) for index, case, opts in groups()]
    raise ValueError(name)


def experiment(name, start, end):
    for key, cfg, case, opts in trials(name)[start:end]:
        target = "fit_" + key
        FitCheck.events = []
        with patch.object(baseline.board, "NoMotionBoardVisualController", FitCheck):
            result = run([(target, cfg, case, opts)])[0]
        if baseline.board.NoMotionBoardVisualController is not NoMotionBoardVisualController:
            raise RuntimeError("unrestored controller")
        events = {event["sequence"]: event for event in FitCheck.events}
        result["fit_check"] = dict(
            attempts=len(FitCheck.events),
            ranks=dict(Counter(e["rank"] for e in events.values())),
            events=list(events.values()),
        )
        (OUT / "vision" / target / "summary.json").write_text(json.dumps(result, allow_nan=False, indent=2))
        print("FIT", key, len(events), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("short", "extended", "long", "holdout"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=14)
    args = parser.parse_args()
    experiment(args.group, args.start, args.end)
