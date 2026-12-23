"""VD25 experiments, wired only to the R5S offline MuJoCo rig."""

from pathlib import Path
from contextlib import contextmanager, nullcontext
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import sys
import hashlib
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "outputs/vd25_split_20261222"
S = ROOT / "outputs/vd24_board/r5s_20261222"
B = S / "offline/vd24_pc4_20261222_r5s"
ACTOR_HASH = "12b3d637642529b85a41ce5676d09e815a2e1ed1f1b94d8d56addce9386f26c8"
ARM = [8, 13, 14, 15, 16, 17]
LEGS = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12]
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vd24_r5s"))
import closed
import physical
import archive


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def ref_model(x, z, scale=1.0, strafe=1.0, width=18, height=185):
    import vd24_mount as mount

    raw = mount.paired_actions

    def dispatch(infer, obs, mirror, blend, *unused):
        count = [0]

        def evaluate(pair):
            count[0] += 1
            if count[0] == 1:
                leg = pair[0].copy()
                leg[3:10] = [-x * 0.001, 0.0, -z * 0.001, 0.0, -0.5315, 0.0, 0.8470]
                leg[0] *= scale
                leg[2] *= strafe
                return infer(np.stack([leg, mirror(leg)]))
            return infer(pair)

        with patch.object(mount, "ARM_LATERAL_M", width * 0.001), patch.object(
            mount, "ARM_HEIGHT_M", height * 0.001
        ):
            return raw(evaluate, obs, mirror, blend)

    return dispatch


@contextmanager
def model(label, log=None):
    import vd24_mount as mount

    if label == "reference":
        yield
        return
    if label.startswith("anchor"):
        args = list(map(int, label[6:].split("x")))
        x, z, scale, turn, *arm = args
        fn = ref_model(x, z, scale * 0.01, turn * 0.01, *arm)
    else:
        from policy import deployment

        path = WORK / "models" / label
        if "speed_enabled" in json.loads((path / "model.json").read_text()):
            from feedback_trace import Dispatch, with_speed

            fn = Dispatch(path)
            observer = nullcontext()
            if json.loads((path / "model.json").read_text()).get("depth_feedback"):
                from depth_gate import DepthGate

                mode = next(
                    (
                        k
                        for k in ("missing", "interrupted", "noisy", "stale")
                        if "rim_" + k + "_" + label in log.parts
                    ),
                    "normal",
                )
                fn.depth = DepthGate(mode)
                observer = fn.depth.recording(log)
            with patch.object(mount, "paired_actions", fn), with_speed(closed.vt, fn, log), observer:
                yield
            return
        fn = deployment(path)
    with patch.object(mount, "paired_actions", fn):
        yield


def run_closed(pipe, advance, tag, scene, i, offset, dest):
    folder = dest / scene / tag / f"offset_{offset:+d}" / f"long_{i:02d}"
    if folder.exists():
        raise FileExistsError(folder)
    extra = nullcontext()
    if dest.name.startswith(("heldout", "duration")):
        from heldout import roads

        extra = roads(
            physical, i, int(dest.name.split("_")[1]), 60.0 if dest.name.startswith("duration") else 18.0
        )
    with model(tag, folder / "velocity"), extra:
        physical.run(pipe, advance, tag, scene, i, offset, dest=dest, mount=closed.registered)
    meta = {
        "experiment": tag,
        "baseline_bundle": B.name,
        "actor": ACTOR_HASH,
        "simulation_only": True,
        "new_roads": os.getenv("R5S_NEW_ROADS", "0"),
    }
    if (WORK / "models" / tag / "policy.pt").is_file():
        meta["actor"] = sha(WORK / "models" / tag / "policy.pt")
    (folder / "experiment.json").write_text(json.dumps(meta, indent=2))


def main():
    assert closed.BUNDLE == B and sha(B / "policy.pt") == ACTOR_HASH
    assert json.loads((B / "profile.json").read_text())["live_entry_available"] is False
    closed.sim.scenes.cv2.setNumThreads(1)
    torch.set_num_threads(1)
    closed.rig.r5k_sim.verify_inputs()
    group = sys.argv[1]
    assert group.isidentifier() and len(sys.argv) >= 3
    dest = WORK / group
    fixed = group.startswith("fixed")

    def cpu_only(*a, **kw):
        return closed.vt.sim.Pipeline("cpu", load_actor=False)

    with TemporaryDirectory() as build, torch.inference_mode():
        with patch.object(closed.rig.baseline.sim, "detector", cpu_only) if fixed else nullcontext():
            pipe = closed.load(B)
        advance = closed.rig.baseline.replay.native_filter(build)
        for arg in sys.argv[2:]:
            fields = arg.split(",")
            if fixed:
                tag, delay, mu = fields
                assert (dest / "packets.json").read_bytes() == (S / "archive/packets.json").read_bytes()
                speedfile = (
                    dest / tag / "sensor" / f"velocity_{int(delay):02d}_{int(round(100*float(mu))):03d}"
                )
                with patch.object(archive, "DEST", dest), model(tag, speedfile):
                    archive.fixed(pipe, advance, tag, int(delay), float(mu))
            else:
                tag, scene, i, *offset = fields
                run_closed(pipe, advance, tag, scene, int(i), int(offset[0]) if offset else 0, dest)


if __name__ == "__main__":
    main()
