"""Independent offline replay of the 44 rear frames used at entry and in motion."""

from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
import json
import numpy as np
from closed import BUNDLE, load, WORK, sim, rig, vt, save
from screen import field_packets as field
from physical import scene, kit
from pathlib import Path

DEST = WORK / "archive"
RUN = field.RUN


def read(p):
    return json.loads(p.read_text())


def rerun(pipe):
    from vd24_replay import load_pair
    from check_installation import audit

    history = field.CameraHistory()
    ids = sorted(set(r["rear_sequence"] for r in history.rows))
    assert ids == list(range(146, 190))
    report, fit = audit(RUN, BUNDLE)
    assert (
        max(
            report["training_sequences"]
            + [next(r["sequence"] for r in report["frames"] if r["held_out"])]
        )
        < ids[0]
    )
    details = []
    packets = {}
    for method in ("original", "aligned"):
        for seq in ids:
            folder = RUN / "vision/pairs" / f"{seq:08d}"
            orig = read(folder / "packet.json")["rear"]
            _, _, rm, ri, z = load_pair(folder)
            raw = rm["T_base_camera"]
            if method == "aligned":
                rm = dict(rm, T_base_camera=fit.corrected(raw).tolist(), unregistered_T_base_camera=raw)
            rear = pipe.perception.process_rear(rm, ri, z)
            for k in ("capture_generation", "sequence", "capture_timestamp"):
                assert rm[k] == orig[k]
                rear[k] = rm[k]
            v = np.array(orig.get("points_b", []))
            u = np.array(rear.get("points_b", []))
            same_shape = u.shape == v.shape
            err = float(np.max(abs(v - u))) if same_shape and u.size else None
            if method == "original":
                assert same_shape and err is not None and err < 1.0e-10
            else:
                packets[seq] = rear
            details.append(
                dict(
                    seq=seq,
                    method=method,
                    valid=rear["valid"],
                    reason=rear.get("reason"),
                    n=len(u),
                    max_abs_delta_m=err,
                    plane=rear.get("ground_plane_b"),
                    camera_source_time=rm["capture_timestamp"],
                    length=rear.get("path_length_m"),
                )
            )
        a = [r for r in details if r["method"] == method]
        print(
            method,
            len(a),
            sum(bool(r["valid"]) for r in a),
            [r["seq"] for r in a if not r["valid"]],
            flush=True,
        )
    save(DEST / "checks.json", details)
    save(DEST / "packets.json", packets)


def fixed(pipe, advance, variant, delay, mu):
    """Recordings are exogenous. The static gyro here is measured in MuJoCo only.

    The registration step uses a real, measured pose/ground pair and synthetic
    static gyroscope signals from the simulation. It is not a live qualification.
    """
    if variant != "original":
        from check_installation import controls
        from vd24_mount import HoverCamera
        from vd14_motion_compensation import LegKinematics
    prepare = field.CameraHistory.prepare
    original = vt.Rig.physics
    get_ready = vt.get_ready
    traces = []
    machines = []
    root = DEST / variant
    root.mkdir(exist_ok=True, parents=True)
    profile = json.loads((DEST / "packets.json").read_text())
    calibration = read(WORK / "audit" / "live_gemec5ff_full.json")
    samples = calibration["training_sequences"] + [
        next(r["sequence"] for r in calibration["frames"] if r["held_out"])
    ]
    assert samples == list(range(130, 136))
    if variant != "original":
        rows = controls(RUN)
        cam = HoverCamera(LegKinematics(BUNDLE / "model/robot.urdf", pipe.cfg["joint_names"]))

    def ready(*a, **kw):
        plant, eng = get_ready(*a, **kw)
        traces.append((plant, eng))
        return plant, eng

    def sensor_at(m):
        t = m["capture_timestamp"]
        row = min(rows, key=lambda r: abs(r["b2_receipt"] - t))
        return dict(
            q=np.array(row["q"]),
            qd=np.array(row["qd"]),
            gravity_b=-np.array(row["clearance"]["plane_b"][:3]),
            b2_receipt=row["b2_receipt"],
            z1_receipt=row["z1_receipt"],
            fault=bool(row["leg_fault"] or row["arm_fault"] or row["arm_degraded"]),
        )

    def fill(hist, origin):
        prepare(hist, origin)
        plant, engine = traces[0]
        if variant == "original":
            return
        assert engine.hover_since == pipe.epoch and pipe.epoch >= 0.0
        for seq in samples:
            path = RUN / "vision/pairs" / f"{seq:08d}"
            pair = read(path / "packet.json")
            rm = read(path / "metadata.json")
            fm = read(path / "front_metadata.json")
            sensor = sensor_at(rm)
            # The original log contains no gyroscope. Simulated static yaw/tilt
            # rates are confined to this offline fixed-input experiment.
            sensor["gyro_b"] = plant.sample(plant.now)["gyro_b"]

            def static(*a):
                rear = pair["rear"]
                if seq == samples[-1]:
                    rear = dict(
                        rear,
                        ground_plane_b=cam.session.fit.reproject(
                            rm["T_base_camera"], rear["ground_plane_b"]
                        ).tolist(),
                    )
                return dict(pair, rear=rear)

            out, _ = cam.capture(static, fm, None, rm, None, None, sensor, pipe.epoch)
        assert out["r5s_floor"]["state"] == "frozen"
        assert abs(cam.session.fit.angle_deg - calibration["angle_deg"]) < 1.0e-8
        for seq, pkt in hist.packets.items():
            item = profile[str(seq)]
            path = RUN / "vision/pairs" / f"{seq:08d}"
            rm = read(path / "metadata.json")
            fm = read(path / "front_metadata.json")
            sensor = sensor_at(rm)
            assert item["capture_generation"] == pkt["rear"]["capture_generation"]
            assert item["capture_timestamp"] + (origin - hist.start) == pkt["rear"]["capture_timestamp"]

            # These frames already passed through the corrected detector.
            def current(*a):
                return dict(pkt, rear=item, valid=bool(pkt["front"]["valid"] and item["valid"]))

            p, _ = cam.capture(current, fm, None, rm, None, None, sensor, pipe.epoch)
            p["rear"] = dict(p["rear"], capture_timestamp=pkt["rear"]["capture_timestamp"])
            if p["r5s_floor"]["state"] != "frozen":
                raise RuntimeError((seq, p["r5s_floor"]))
            pkt.update(p)

    def physics(m):
        if not machines:
            machines.append(m)
        original(m)

    with TemporaryDirectory() as tmp, patch.object(
        vt.full, "whole_model", lambda *a: kit.physical(scene("end"), Path(tmp))
    ), patch.object(vt, "get_ready", ready), patch.object(vt.Rig, "physics", physics), patch.object(
        field, "OUT", root
    ), patch.object(
        field.CameraHistory, "prepare", fill
    ):
        field.experiment(pipe, advance, delay, mu, 1)
    file = root / "replay" / f"packets_{delay:02d}_{int(round(mu*100)):03d}_1.npz"
    with np.load(file) as a, np.load(field.OUT / "replay" / file.name) as b:
        common = min(len(a["t"]), len(b["t"]))
        for k in ("seq", "stamp", "t", "base_command"):
            np.testing.assert_array_equal(a[k][:common], b[k][:common])
    info = read(file.with_suffix(".json"))
    info.update(
        gap_mm=machines[0].minimum_gap * 1000.0,
        contacts=machines[0].touched,
        simulated_gyro=variant != "original",
        exogenous_images=True,
    )
    save(file.with_suffix(".json"), info)
    print(variant, delay, mu, info["reason"], info["count"], round(info["gap_mm"], 2), flush=True)


def main():
    sim.scenes.cv2.setNumThreads(1)
    sim.scenes.torch.set_num_threads(1)
    rig.r5k_sim.verify_inputs()
    DEST.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as build, sim.scenes.torch.inference_mode():
        args = sys.argv[1:]
        pipe = (
            sim.use_bundle(__import__("screen").BUNDLE)[0]
            if args[0].startswith("original,")
            else load(BUNDLE)
        )
        advance = rig.baseline.replay.native_filter(build)
        for arg in args:
            if arg == "rerun":
                rerun(pipe)
                continue
            name, ms, mu = arg.split(",")
            assert (name == "original") == args[0].startswith("original,")
            fixed(pipe, advance, name, int(ms), float(mu))


if __name__ == "__main__":
    main()
