"""Offline R5R counterfactual with a fixed camera sequence, no robot transport."""

import sys
import json
from pathlib import Path
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vd24_r5r"))
from foot_simulation import vt, rig, sim, BUNDLE, OUT
import field_packets
from decision_replay import correction

WORK = ROOT / "outputs/vd24_board/r5s_20261222"


def save(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, indent=1, default=lambda v: v.tolist()) + "\n")


@contextmanager
def isolate(pipe, mode):
    from live_control import mirror_observation70

    source = vt.engine_for
    v, w, dd, Q = correction()
    axes = np.array([c in mode for c in "xyz"])
    strength = 0.5 if "half" in mode else 1.0

    def factory(*args, **kw):
        eng = source(*args, **kw)
        tick = eng.tick
        infer = pipe.infer_batch

        def step(now, sensor, *args, **kw):
            visual = kw.get("visual")

            def split(pair):
                a = infer(pair).copy()
                if eng.mode != "tracking":
                    return a
                assert pair.shape == (2, 70) and np.array_equal(pair[1], mirror_observation70(pair[0]))
                y = pair[0].copy()
                goal = eng.tool_pose[:3]
                n = np.array(visual["source_status"]["ground_plane_b"][:3])
                blend = visual["startup_blend"]
                delta = Q @ goal - goal + dd * (Q @ n)
                adjusted = goal + strength * blend * axes * delta
                y[3:6] = adjusted
                b = infer(np.stack([y, mirror_observation70(y)]))
                a[:, vt.LEGS] = b[:, vt.LEGS]
                return a

            with patch.object(pipe, "infer_batch", split):
                return tick(now, sensor, *args, **kw)

        eng.tick = step
        return eng

    with patch.object(vt, "engine_for", factory):
        yield


def run(pipe, advance, mode, ms, mu, folder):
    root = folder / mode
    root.mkdir(parents=True, exist_ok=True)
    physics = vt.Rig.physics
    instances = []

    def track(obj):
        if not instances:
            instances.append(obj)
        physics(obj)

    with patch.object(field_packets, "OUT", root), patch.object(vt.Rig, "physics", track):
        field_packets.experiment(pipe, advance, ms, mu, 1)
    machine = instances[0]
    file = root / "replay" / f"packets_{ms:02d}_{int(round(mu*100)):03d}_1.npz"
    with np.load(file) as a, np.load(OUT / "replay" / file.name) as b:
        common = min(len(a["t"]), len(b["t"]))
        for k in ("seq", "stamp", "t", "base_command", "tcp"):
            np.testing.assert_array_equal(a[k][:common], b[k][:common])
        if mode == "raw":
            for k in b.files:
                np.testing.assert_array_equal(a[k], b[k])
    info = json.loads(file.with_suffix(".json").read_text())
    info.update(variant=mode, contact_steps=machine.touched, min_gap_mm=1000 * machine.minimum_gap)
    save(file.with_suffix(".json"), info)
    print("match", mode, ms, mu, info["count"], info["min_gap_mm"], flush=True)


def main():
    sim.scenes.cv2.setNumThreads(1)
    sim.scenes.torch.set_num_threads(1)
    rig.r5k_sim.verify_inputs()
    with TemporaryDirectory() as build, sim.scenes.torch.inference_mode():
        pipe, _ = sim.use_bundle(BUNDLE)
        advance = rig.baseline.replay.native_filter(build)
        for spec in sys.argv[1:]:
            mode, mu = spec.split(",")
            with isolate(pipe, mode):
                for ms in (0, 4, 8, 12, 16):
                    run(pipe, advance, mode, ms, float(mu), WORK / "screen")


if __name__ == "__main__":
    main()
