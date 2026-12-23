"""Repeat the R5S fault injections on an offline VD25 speed actor."""

from experiment import WORK, closed, B, sha, ACTOR_HASH, run_closed
from faults import inject
from tempfile import TemporaryDirectory
import json, sys
import torch

PREPARE = ["missing_static", "moving_static", "arm_unsteady", "old_static", "verification_depth"]
WALK = ["missing_moving", "misaligned", "camera_reset"]


def check(pipe, advance, tag, fault):
    dest = WORK / "faults" / tag / fault
    p = dest / "end" / tag / "offset_+0" / "long_00"
    with inject(fault):
        run_closed(pipe, advance, tag, "end", 0, 0, dest)
    reg = json.loads((p / "registration.json").read_text())
    result = dict(fault=fault, calls=reg["calls"])
    if fault in WALK:
        summary = json.loads((p / "summary.json").read_text())
        assert 0 < reg["calls"] and 0.0 < summary["stop_s"] < 6 and summary["stop_reason"] != "X"
        assert (
            summary["stop_completed"]
            and summary["final_mode"] == "prone_hold"
            and not summary["all_contacts"]
        )
        result.update(
            stop_time=summary["stop_s"],
            why=summary["stop_reason"],
            end=summary["final_mode"],
            clear=summary["all_minimum_gap_mm"],
        )
    else:
        assert reg["calls"] == 0 and (p / "error.txt").exists()
        assert not any(r["state"] == "frozen" for r in reg["frames"])
        result.update(why=reg["frames"][-1]["reason"], end="rejected")
    (dest / "check.json").write_text(json.dumps(result, indent=1))
    print(result)


if __name__ == "__main__":
    tag = sys.argv[1]
    assert (
        tag.isidentifier()
        and sha(B / "policy.pt") == ACTOR_HASH
        and not json.loads((B / "profile.json").read_text())["live_entry_available"]
    )
    closed.sim.scenes.cv2.setNumThreads(1)
    torch.set_num_threads(1)
    closed.rig.r5k_sim.verify_inputs()
    with TemporaryDirectory() as build, torch.inference_mode():
        pipe = closed.load(B)
        advance = closed.rig.baseline.replay.native_filter(build)
        for name in sys.argv[2:] or PREPARE + WALK:
            assert name in PREPARE + WALK
            check(pipe, advance, tag, name)
