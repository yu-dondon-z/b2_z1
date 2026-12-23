"""Collect foot kinematics for the existing MuJoCo R5R regression, without changing input."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
import numpy as np

import importlib.util

spec = importlib.util.spec_from_file_location("r5r_scenes", Path(__file__).with_name("simulation.py"))
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)

rig = sim.rig
vt = rig.vt
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/vd24_board/r5r/analysis_gemec5ff"
REFERENCE = ROOT / "outputs/vd24_board/r5r_20261222/sim"
BUNDLE = ROOT / "releases/vd24_pc4_20261222_r5r"


def collect(pipe, advance, name):
    data = []
    step = vt.Trace.add
    capture = vt.Rig.capture
    stored = {}

    def observe(machine, tick):
        state = machine.data
        obs = capture(machine, tick)
        stored[tick] = np.r_[state.qpos[:7], obs["q"], -obs["gravity_b"]]
        return obs

    def add(trace, engine, machine, now, obs, command, key):
        if engine.mode == "tracking":
            t = now
            match = [
                (idx, val)
                for idx, val in stored.items()
                if np.array_equal(val[7:15], obs["q"][:8])
                and np.array_equal(val[-3:], -obs["gravity_b"])
            ]
            if not match:
                raise ValueError("could not match sampled posture")
            stamp, val = match[-1]
            for index in list(stored):
                if index < stamp:
                    del stored[index]
            data.append(
                dict(
                    t=float(t),
                    stamp=float(stamp * vt.DT),
                    q=obs["q"].tolist(),
                    n=(-obs["gravity_b"]).tolist(),
                    base=val[:7].tolist(),
                    requested=engine.last_base.tolist(),
                    command=command["q"].tolist(),
                    limit=engine.monitor.bound,
                    innovation=engine.monitor.innovation,
                    qd=obs["qd"].tolist(),
                )
            )
        return step(trace, engine, machine, now, obs, command, key)

    jobs = {item[0]: item for item in rig.matrix()}
    kind, id_ = name.split("_")
    with TemporaryDirectory() as temp, patch.object(vt.Trace, "add", add), patch.object(
        vt.Rig, "capture", observe
    ):
        folder = Path(temp)
        sim.scenes.run(pipe, advance, folder, jobs["clean_" + id_], kind, False)
        dest = folder / name
        for file in ("inputs.json", "events.json", "motion.json", "summary.json"):
            original = (REFERENCE / name / file).read_bytes()
            assert original == (dest / file).read_bytes(), (name, file)
    assert len(data) > 400
    out = OUT / "sim"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / (name + ".npz"), **{k: np.asarray([r[k] for r in data]) for k in data[0]})
    print(name, len(data), "trace reproduced", flush=True)


def main():
    sim.scenes.cv2.setNumThreads(1)
    sim.scenes.torch.set_num_threads(1)
    rig.r5k_sim.verify_inputs()
    with TemporaryDirectory() as build, sim.scenes.torch.inference_mode():
        pipe, counts = sim.use_bundle(BUNDLE)
        advance = rig.baseline.replay.native_filter(build)
        for name in sys.argv[1:]:
            collect(pipe, advance, name)


if __name__ == "__main__":
    main()
