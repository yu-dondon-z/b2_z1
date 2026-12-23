"""Offline decision aid for VD24 R5R. Only affects in-memory MuJoCo copies.

No sensor transport, robot interface, model export or training. See decision_metrics.py
for evaluation. Examples: fixed,dx085,0,1.0 closed,dy040,02,-90
"""

from contextlib import contextmanager
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from foot_simulation import sim, vt, rig, OUT, BUNDLE, REFERENCE
import field_packets

ROOT = OUT / "training_decision"
MODES = ("control", "dx085", "dx170", "dy040", "dy060", "lp120", "lp250")
START = 1.10
END = 2.40
GEOMETRY = ("geo0", "geoN", "geoR")


@contextmanager
def entry_probe(enabled):
    """Bound the rate of change of the shared reference during initial descent."""
    from front_geometry import NoMotionBoardVisualController as Controller

    original = Controller._stabilize_tool_pose
    if not enabled:
        yield
        return

    def bounded(obj, result, dt):
        previous = obj.real_tool_slew_mps
        assert previous == 0.25
        elapsed = result["status"]["startup_elapsed_s"]
        u = min(max((elapsed - 2.4) / 0.6, 0.0), 1.0)
        obj.real_tool_slew_mps = 0.20 + 0.05 * u * u * (3 - 2 * u)
        try:
            return original(obj, result, dt)
        finally:
            obj.real_tool_slew_mps = previous

    with patch.object(Controller, "_stabilize_tool_pose", bounded):
        yield


@contextmanager
def geometry(pipe, mode):
    """Synthetic errors in a COPY of the estimator's assumed camera extrinsics.

    The physical camera, intrinsics, renderer, terrain, policy and limits stay
    the same. A single plane does not identify the real camera pose. This is
    just one perturbation giving a similar static plane discrepancy.
    """
    rows = []
    if mode not in GEOMETRY:
        yield rows
        return
    matrix = np.eye(3)
    dz = dd = 0.0
    if mode != "geo0":
        key = dict(geoN="r5n", geoR="r5r")[mode]
        logs = json.loads((ROOT / "planes.json").read_text())["logs"]
        stats = next(r["stats"] for r in logs if r["version"] == key)
        dx, dy, dd = (stats[k]["p50"] for k in ("dx", "dy", "dd"))
        new_up = np.array([dx, dy, np.sqrt(1 - dx * dx - dy * dy)])
        axis = np.cross([0.0, 0.0, 1.0], new_up)
        matrix = Rotation.from_rotvec(axis * np.arccos(new_up[2]) / np.linalg.norm(axis)).as_matrix()
    packet = pipe.packet

    def perturb(fm, fi, rm, ri, z):
        nonlocal dz
        if mode != "geo0":
            t = np.asarray(rm["T_base_camera"], dtype=float).copy()
            dz = ((np.array([0.0, 0.0, 1.0]) - new_up) @ t[:3, 3] - dd) / new_up[2]
            t[:3, :3] = matrix @ t[:3, :3]
            t[2, 3] += dz
            rm = dict(rm, T_base_camera=t.tolist())
        v = packet(fm, fi, rm, ri, z)
        rear = v["rear"]
        rows.append(
            dict(
                sequence=int(rm["sequence"]),
                valid=bool(rear["valid"]),
                reason=rear.get("reason"),
                plane=rear.get("ground_plane_b"),
                front=fm.get("ground_plane_b"),
                offset_z_m=dz,
            )
        )
        return v

    with patch.object(pipe, "packet", perturb):
        yield rows


@contextmanager
def isolate(pipe, mode):
    from live_control import mirror_observation70

    assert mode in MODES
    factory = vt.engine_for
    changes = []

    def make(*args, **kwargs):
        eng = factory(*args, **kwargs)
        tick = eng.tick
        infer = pipe.infer_batch
        last_t, smooth = None, None
        assert not eng.arm_obs_decoupled and not eng.chassis_priority

        def call(now, sensor, *args, **kwargs):
            def evaluate(pair):
                nonlocal last_t, smooth
                a = infer(pair).copy()
                if eng.mode != "tracking":
                    return a
                assert eng.entry_mirror_full_s == float("inf")
                assert not eng.arm_degraded and eng.leg_action_ema == 1.0
                t = now - eng.s.policy_started
                x = pair[0].copy()
                assert pair.shape == (2, 70) and np.array_equal(pair[1], mirror_observation70(x))
                assert np.max(np.abs(x[3:6] - eng.tool_pose[:3])) < 1.0e-6
                u = min(max((t - START) / (END - START), 0.0), 1.0)
                w = u * u * (3 - 2 * u)
                if mode.startswith("dx"):
                    x[3] += w * float(mode[2:]) * 0.001
                elif mode.startswith("dy"):
                    cap = float(mode[2:]) * 0.001
                    x[4] += w * (np.clip(x[4], -cap, cap) - x[4])
                elif mode.startswith("lp"):
                    tau = float(mode[2:]) * 0.001
                    if last_t is None:
                        smooth = float(x[4])
                    else:
                        assert 0.0 < t - last_t < 0.1
                        smooth += (1 - np.exp(-(t - last_t) / tau)) * (x[4] - smooth)
                    last_t = t
                    x[4] += w * (smooth - x[4])
                assert np.array_equal(x[:3], pair[0, :3]) and np.array_equal(x[5:], pair[0, 5:])
                b = infer(np.stack([x, mirror_observation70(x)]))
                if mode == "control" or t <= START:
                    assert np.array_equal(a, b)
                changes.append([t, *pair[0, 3:5], *x[3:5], np.max(abs(a[:, vt.LEGS] - b[:, vt.LEGS]))])
                # The original Z1 outputs are retained for this state. Subsequent
                # joint states may of course differ when the legs have moved.
                a[:, vt.LEGS] = b[:, vt.LEGS]
                return a

            with patch.object(pipe, "infer_batch", evaluate):
                return tick(now, sensor, *args, **kwargs)

        eng.tick = call
        return eng

    with patch.object(vt, "engine_for", make):
        yield changes


def fixed(pipe, advance, mode, ms, mu):
    root = ROOT / "fixed" / mode
    root.mkdir(parents=True, exist_ok=True)
    with isolate(pipe, mode) as changes, patch.object(field_packets, "OUT", root):
        field_packets.experiment(pipe, advance, ms, mu, 1)
    stem = f"packets_{ms:02d}_{int(round(mu*100)):03d}_1"
    path = root / "replay" / (stem + ".npz")
    with np.load(path) as a, np.load(OUT / "replay" / path.name) as b:
        common = min(len(a["t"]), len(b["t"]))
        for k in ("t", "stamp", "seq", "base_command", "tcp"):
            np.testing.assert_array_equal(a[k][:common], b[k][:common])
        warm = int(np.searchsorted(a["t"], START - 1.0e-6))
        n = common if mode == "control" else warm
        for k in ("q", "base", "command"):
            np.testing.assert_array_equal(a[k][:n], b[k][:n])
        if mode == "control":
            assert len(a["q"]) == len(b["q"])
    np.save(root / (stem + ".npy"), changes)
    info = json.loads(path.with_suffix(".json").read_text())
    info.update(variant=mode, same_inputs=common, same_initial_steps=warm)
    path.with_suffix(".json").write_text(json.dumps(info, indent=1, allow_nan=False) + "\n")
    print("verified", mode, stem, common, flush=True)


def closed(pipe, advance, mode, idx, mm):
    job = next(j for j in rig.matrix() if j[0] == "clean_" + idx)
    if mode == "leg_center":
        import gait_closed_loop

        assert mm == 0
        ref = OUT / "rendered" / mode / ("long_" + idx)
        with patch.object(gait_closed_loop, "OUT", ROOT / "check"):
            gait_closed_loop.experiment(pipe, advance, job, mode)
        dest = ROOT / "check/rendered" / mode / ref.name
        for f in ("motion.json", "summary.json", "events.json", "inputs.json"):
            assert (ref / f).read_bytes() == (dest / f).read_bytes()
        with np.load(ref / "feet.npz") as a, np.load(dest / "feet.npz") as b:
            for k in a.files:
                np.testing.assert_array_equal(a[k], b[k])
        print("verified", mode, idx, flush=True)
        return
    ref = REFERENCE
    group = "regular"
    if mm:
        assert abs(mm) == 90
        name, case, cfg, fault = job
        job = name, case, dict(cfg, offset=mm * 0.001), fault
        group = f"offset_{mm:+d}mm"
        ref = OUT / group / "full"
    root = ROOT / "closed" / mode / group
    root.mkdir(exist_ok=True, parents=True)
    record = []
    step = vt.Trace.add

    def collect(trace, engine, machine, seconds, obs, command, key):
        if engine.mode == "tracking":
            record.append(
                dict(
                    t=seconds,
                    q=obs["q"].copy(),
                    n=-obs["gravity_b"],
                    cmd=command["q"].copy(),
                    tool=engine.tool_pose.copy(),
                    world_feet=machine.data.geom_xpos[machine.feet].copy(),
                    world_tcp=machine.data.site("tool_tcp").xpos.copy(),
                    qd=obs["qd"].copy(),
                    requested=engine.monitor.innovation,
                )
            )
        return step(trace, engine, machine, seconds, obs, command, key)

    folder = root / ("long_" + idx)
    original = ref / folder.name
    variant = "control" if mode in GEOMETRY or mode == "entry" else mode
    with entry_probe(mode == "entry"), geometry(pipe, mode) as planes, isolate(
        pipe, variant
    ) as changes, patch.object(vt.Trace, "add", collect):
        try:
            sim.scenes.run(pipe, advance, root, job, "long", False)
        except RuntimeError as exc:
            if mode not in GEOMETRY or not str(exc).startswith(
                ("preview blocked:", "handover rejected:")
            ):
                raise
            (folder / "error.txt").write_text(str(exc) + "\n")
            print("rejected", mode, group, idx, str(exc)[:80], flush=True)
            return
        finally:
            if planes:
                (folder / "planes.json").write_text(json.dumps(planes, allow_nan=False) + "\n")
    if mode in ("control", "geo0"):
        for f in ("motion.json", "summary.json", "events.json", "inputs.json"):
            assert (folder / f).read_bytes() == (original / f).read_bytes(), f
    a = json.loads((folder / "motion.json").read_text())
    b = json.loads((original / "motion.json").read_text())
    for u, v in zip(a, b):
        if mode in GEOMETRY or mode == "entry" or u["t"] >= START - 1.0e-6:
            break
        assert u == v, (u, v)
    assert len(record) > 50
    np.savez_compressed(
        folder / "feet.npz", **{k: np.asarray([r[k] for r in record]) for k in record[0]}
    )
    np.save(folder / "effect.npy", changes)
    print("verified", mode, group, idx, len(record), flush=True)


def main():
    sim.scenes.cv2.setNumThreads(1)
    sim.scenes.torch.set_num_threads(1)
    rig.r5k_sim.verify_inputs()
    with TemporaryDirectory() as build, sim.scenes.torch.inference_mode():
        pipe, _ = sim.use_bundle(BUNDLE)
        advance = rig.baseline.replay.native_filter(build)
        for job in sys.argv[1:]:
            family, mode, name, value = job.split(",")
            if family == "fixed":
                fixed(pipe, advance, mode, int(name), float(value))
            elif family == "closed":
                closed(pipe, advance, mode, name, int(value))
            else:
                raise ValueError(job)


if __name__ == "__main__":
    main()
