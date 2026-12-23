"""Sensitivity to assumed rear geometry in a fixed-packet MuJoCo replay.

Fit two hypotheses to static, pre-preview floor samples only. No pose export,
no live access. Recorded pixels remain exogenous even after simulated motion
diverges. The model's tool is not the measured geometry of the field tool.
"""

from tempfile import TemporaryDirectory
from unittest.mock import patch
import csv
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from foot_simulation import sim, vt, rig, OUT, BUNDLE
import field_packets
from training_probe import entry_probe

ROOT = OUT / "training_decision"
CACHE = ROOT / "sensor_replay"
MODES = ("logged", "rerun", "rot", "plane")


def read(path):
    return json.loads(path.read_text())


def correction():
    from vd25_calibration import plane_fit
    return plane_fit()


def preprocess(pipe):
    from vd24_replay import load_pair

    v, w, dd, rot = correction()
    seqs = sorted({r["rear_sequence"] for r in field_packets.CameraHistory().rows})
    assert seqs == list(range(146, 190))
    CACHE.mkdir(exist_ok=True, parents=True)
    result = []
    for mode in MODES[1:]:
        packets = {}
        for seq in seqs:
            folder = field_packets.RUN / "vision/pairs" / f"{seq:08d}"
            orig = read(folder / "packet.json")
            _, _, rm, ri, z = load_pair(folder)
            if mode != "rerun":
                mat = np.array(rm["T_base_camera"])
                mat[:3, :3] = rot @ mat[:3, :3]
                if mode == "plane":
                    mat[2, 3] += (dd + (v - w) @ mat[:3, 3]) / w[2]
                rm = dict(rm, T_base_camera=mat.tolist())
            rear = pipe.perception.process_rear(rm, ri, z)
            for k in ("sequence", "capture_timestamp", "capture_generation"):
                assert rm[k] == orig["rear"][k]
                rear[k] = rm[k]
            packets[seq] = rear
            baseline = np.asarray(orig["rear"]["points_b"])
            seg = np.asarray(rear.get("points_b", []))
            mismatch = np.max(abs(seg - baseline)) if seg.shape == baseline.shape else None
            result.append(
                dict(
                    mode=mode,
                    seq=seq,
                    valid=bool(rear["valid"]),
                    reason=rear.get("reason"),
                    plane=rear.get("ground_plane_b"),
                    n=len(seg),
                    max_point_delta_m=mismatch,
                )
            )
        (CACHE / (mode + ".json")).write_text(json.dumps(packets, allow_nan=False) + "\n")
        rows = [x for x in result if x["mode"] == mode]
        print(
            mode,
            len(rows),
            sum(r["valid"] for r in rows),
            [r["seq"] for r in rows if not r["valid"]],
            np.round(np.median([r["plane"] for r in rows[:11] if r["plane"] is not None], axis=0), 4),
            sum(r["max_point_delta_m"] == 0.0 for r in rows),
        )
    (CACHE / "audit.json").write_text(json.dumps(result, allow_nan=False, indent=1) + "\n")


def one(pipe, advance, mode, ms, mu):
    assert mode in MODES or mode in ("rerun_entry", "plane_entry")
    root = CACHE / mode
    root.mkdir(exist_ok=True, parents=True)
    prepare = field_packets.CameraHistory.prepare
    rear = {} if mode == "logged" else read(CACHE / (mode.split("_")[0] + ".json"))
    physics = vt.Rig.physics
    instances = []

    def fill(hist, origin):
        prepare(hist, origin)
        if not rear:
            return
        for seq, pkt in hist.packets.items():
            item = dict(rear[str(seq)])
            assert item["capture_generation"] == pkt["rear"]["capture_generation"]
            assert item["capture_timestamp"] + (origin - hist.start) == pkt["rear"]["capture_timestamp"]
            item["capture_timestamp"] = pkt["rear"]["capture_timestamp"]
            pkt["rear"] = item
            pkt["valid"] = bool(pkt["front"]["valid"] and item["valid"])

    def step(obj):
        if not instances:
            instances.append(obj)
        physics(obj)

    with entry_probe(mode.endswith("_entry")), patch.object(field_packets, "OUT", root), patch.object(
        field_packets.CameraHistory, "prepare", fill
    ), patch.object(vt.Rig, "physics", step):
        field_packets.experiment(pipe, advance, ms, mu, 1)
    machine = instances[0]
    file = root / "replay" / f"packets_{ms:02d}_{int(round(mu*100)):03d}_1.npz"
    with np.load(file) as a, np.load(OUT / "replay" / file.name) as b:
        common = min(len(a["t"]), len(b["t"]))
        for k in ("seq", "stamp", "t", "base_command"):
            np.testing.assert_array_equal(a[k][:common], b[k][:common])
        if mode == "logged":
            for k in a.files:
                np.testing.assert_array_equal(a[k], b[k])
        sel = a["t"] > 2.4
        median = np.median(a["tcp"][sel, :3], axis=0) if sel.any() else None
    info = read(file.with_suffix(".json"))
    info.update(
        variant=mode,
        contact_steps=machine.touched,
        min_gap_mm=machine.minimum_gap * 1000.0,
        median_goal_m=median.tolist() if median is not None else None,
    )
    file.with_suffix(".json").write_text(json.dumps(info, allow_nan=False, indent=1) + "\n")
    print(
        "checked",
        mode,
        ms,
        mu,
        info["count"],
        info["contact_steps"],
        round(info["min_gap_mm"], 1),
        flush=True,
    )


def main():
    sim.scenes.cv2.setNumThreads(1)
    sim.scenes.torch.set_num_threads(1)
    rig.r5k_sim.verify_inputs()
    with TemporaryDirectory() as build, sim.scenes.torch.inference_mode():
        pipe, _ = sim.use_bundle(BUNDLE)
        advance = rig.baseline.replay.native_filter(build)
        for item in sys.argv[1:]:
            if item == "prepare":
                preprocess(pipe)
                continue
            mode, ms, mu = item.split(",")
            one(pipe, advance, mode, int(ms), float(mu))


if __name__ == "__main__":
    main()
