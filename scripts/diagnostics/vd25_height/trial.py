"""Run one isolated MuJoCo evaluation using a frozen VD25 actor."""

from contextlib import contextmanager, nullcontext
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os, sys
import torch
from paths import OUT, BASE, HERE, SRC, B, read, save, digest
import experiment as ex
from feedback_trace import Dispatch, with_speed
from assist import Camera


def actorinfo():
    folder = BASE / "models/depth1"
    model = read(folder / "model.json")
    assert model["simulation_only"] and not model["live_entry_available"] and model["depth_feedback"]
    assert digest(folder / "policy.pt") == model["sha256"]
    return folder, model["sha256"]


def sources():
    return {
        p.name: digest(p)
        for p in [
            HERE / "assist.py",
            HERE / "sleeve.py",
            HERE / "trial.py",
            SRC / "feedback_trace.py",
            SRC / "velocity.py",
            SRC / "depth_gate.py",
            SRC / "rim_sensor.py",
            B / "vd24_tool_audit.py",
        ]
    }


def identity(tag, scene, i, offset, group, mode, roads):
    return dict(
        experiment=tag,
        scene=scene,
        index=i,
        offset_mm=offset,
        group=group,
        auxiliary=mode,
        new_roads=str(roads),
        actor=actorinfo()[1],
        weights="depth1",
        simulation_only=True,
        live_entry_available=False,
        baseline_bundle=B.name,
        code=sources(),
    )


def check():
    assert ex.closed.BUNDLE == ex.B == B and digest(B / "policy.pt") == ex.ACTOR_HASH
    assert read(B / "profile.json")["live_entry_available"] is False
    ex.closed.sim.scenes.cv2.setNumThreads(1)
    torch.set_num_threads(1)
    ex.closed.rig.r5k_sim.verify_inputs()
    actorinfo()


@contextmanager
def mount_model(mode):
    @contextmanager
    def model(label, log):
        import vd24_mount as mount

        assert label in ("arc6", "arc3")
        fn = Dispatch(actorinfo()[0])
        fn.depth = Camera(mode=mode, early=(label == "arc3"))
        with patch.object(mount, "paired_actions", fn), with_speed(
            ex.closed.vt, fn, log
        ), fn.depth.recording(log):
            yield

    with patch.object(ex, "model", model):
        yield


def run(pipe, advance, tag, scene, i, offset, group, mode, roads):
    assert all(x.isidentifier() for x in (tag, scene, group, mode))
    assert str(roads) == os.environ.get("R5S_NEW_ROADS", "0")
    meta = identity(tag, scene, i, offset, group, mode, roads)
    dest = OUT / group
    fault = mode.startswith("fault_")
    if fault:
        from faults import inject
    with mount_model("normal" if fault else mode), inject(mode[6:]) if fault else nullcontext():
        ex.run_closed(pipe, advance, tag, scene, i, offset, dest)
    p = dest / scene / tag / f"offset_{offset:+d}" / f"long_{i:02d}"
    assert meta == identity(tag, scene, i, offset, group, mode, roads)
    save(p / "experiment.json", meta)
    print(p.relative_to(OUT))
    a = read(p / "rim.json")
    print(
        len(a["records"]),
        sum(not r["reject"] for r in a["records"]),
        max((x["gain"] for x in a["used"]), default=0),
    )
    if (p / "summary.json").exists():
        b = read(p / "summary.json")
        print(b["stop_s"], b["stop_reason"], b["all_minimum_gap_mm"])


if __name__ == "__main__":
    check()
    tag, scene, i, off, group, mode, roads = sys.argv[1:]
    with TemporaryDirectory() as build, torch.inference_mode():
        pipe = ex.closed.load(B)
        advance = ex.closed.rig.baseline.replay.native_filter(build)
        run(pipe, advance, tag, scene, int(i), int(off), group, mode, int(roads))
