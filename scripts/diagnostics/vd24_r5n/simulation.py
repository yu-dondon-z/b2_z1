"""Run one package per process, using the saved MuJoCo regression scenes only.

No camera, SDK, network or actuator is used. Fault injection changes the provided
visual packet, after detection, without patching the controller under test.
"""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "scripts/diagnostics/vd24_gait"
sys.path[:0] = [str(HERE), str(HERE.parent)]
import vision_test as vt
import r5k_sim
from fit_check import trials
from plant import Case

baseline = vt.baseline


def use_bundle(folder):
    # Keep the scene and data classes from the historical harness; reimport
    # every control and vision module from the supplied package in this process.
    for name, module in tuple(sys.modules.items()):
        f = getattr(module, "__file__", None)
        if f and r5k_sim.RELEASE in Path(f).resolve().parents:
            del sys.modules[name]
    sys.path[:] = [s for s in sys.path if s and not str(s).startswith(str(r5k_sim.RELEASE))]
    sys.path.insert(0, str(folder))
    import board
    import run_real
    import front_geometry
    import arm_preparation
    import vd24_board
    import vd24_preview
    import vd24_gait_control
    import vd24_step_guard
    import rear_hold
    import live_control
    import vd12_visual_control
    import vd5_visual_control

    modules = (
        board,
        run_real,
        front_geometry,
        arm_preparation,
        vd24_board,
        vd24_preview,
        vd24_gait_control,
        vd24_step_guard,
        rear_hold,
        live_control,
        vd12_visual_control,
        vd5_visual_control,
    )
    for m in modules:
        assert folder in Path(m.__file__).resolve().parents, (folder, m.__file__)
    assert run_real.make_control is vd24_gait_control.make_control
    for name in ("policy.pt", "rhanet.pth", "model/robot.urdf"):
        assert (folder / name).read_bytes() == (r5k_sim.RELEASE / name).read_bytes()

    def engine(pipe, guard, cfg):
        return run_real.make_control(
            pipe,
            pipe.bounds.copy(),
            guard,
            arm_cycle=True,
            prepare_only=False,
            stand_only=False,
            policy_arm=True,
            chassis_priority=False,
        )

    vt.engine_for = engine
    vt.ReferenceUnfoldGuard = vd24_preview.PreviewGuard
    vt.ReferencePreparation = arm_preparation.ReferencePreparation
    vt.dual_camera_input = vd24_board.dual_camera_input
    vt.full.URDF = baseline.replay.URDF = folder / "model/robot.urdf"
    baseline.R5 = baseline.replay.BOARD = folder
    baseline.visual_reference = run_real.visual_reference
    baseline.board = board
    baseline.BoardRearPerception = vt.sim.BoardRearPerception = front_geometry.BoardRearPerception
    vt.sim.Pipeline = board.Pipeline
    vt.sim.metadata_with_imu = front_geometry.metadata_with_imu
    pipe = baseline.make_pipe()
    assert type(pipe) is board.Pipeline
    assert type(pipe.perception) is front_geometry.BoardRearPerception
    assert pipe.cfg["release"] == folder.name
    return pipe


def weak_points(plane):
    x = np.r_[np.linspace(0.62, 0.915, 5), 1.0, 1.08, 1.16, 1.24]
    y = np.r_[np.zeros(5), 0.10, -0.10, 0.10, -0.10]
    a, b, c, d = plane
    return np.c_[x, y, -(d + a * x + b * y) / c].tolist()


def matrix():
    for group in ("short", "extended", "long", "holdout"):
        for key, cfg, case, opts in trials(group):
            yield key, case, dict(opts, save=False), "clean"
    for fault in (
        "clean",
        "one",
        "two",
        "missing",
        "both",
        "freeze",
        "spike",
        "combined",
        "contradiction",
    ):
        for i in range(10):
            side = ("straight", "left", "right")[i % 3]
            case = Case(road=side, seed=2564 + i, timing="scheduled", delay_ms=4 * (i % 5), stop_s=8.0)
            options = dict(
                offset=(0.0, -0.012, 0.012)[i % 3],
                yaw=(0.0, 0.7, -0.7)[i % 3],
                curve_start=-0.30,
                curvature=0.22,
                period=0.30,
                lag=0.35,
                save=False,
            )
            yield f"{fault}_{i:02d}", case, options, fault
    for name, _, case, opts in trials("holdout"):
        for kind, fault in (("curve", "bend"), ("baseline", "clean")):
            yield (kind + name[-3:], replace(case, stop_s=14.0), dict(opts, save=False), fault)


def run_case(pipe, advance, dest, job, save):
    name, case, opts, fault = job
    out = dest / name
    out.mkdir(parents=True, exist_ok=True)
    opts["save"] = save
    events = []
    arm_errors = []
    changes = []
    sent = []
    cls = vt.sim.Cameras
    capture = cls.capture
    acquire = vt.acquire
    add = vt.Trace.add
    start = [None]
    target = [None]
    latest = [None]
    inject = [None]

    def observed(cam, physics, stamp, gravity, joints):
        packet, front, rear = capture(cam, physics, stamp, gravity, joints)
        seq = packet["front"]["sequence"]
        if save:
            assert baseline.cv2.imwrite(str(out / f"front_{seq:03d}.png"), front)
            assert baseline.cv2.imwrite(str(out / f"rear_{seq:03d}.png"), rear)
        when = 9.0 if fault == "bend" else 1.35
        if fault != "clean" and start[0] and stamp - 10.0 - start[0] >= when:
            if inject[0] is None:
                inject[0] = seq
            offset = seq - inject[0]
            if offset == 0 or (offset == 1 and fault in ("two", "combined", "contradiction")):
                f = packet["front"]
                assert f["valid"] and packet["rear"]["valid"], name
                if (
                    fault in ("one", "two", "both", "freeze", "bend")
                    or (fault == "combined" and offset == 1)
                    or (fault == "contradiction" and offset == 0)
                ):
                    f["points_b"] = weak_points(f["ground_plane_b"])
                    if fault == "both":
                        packet["rear"]["points_b"] = []
                elif fault == "missing":
                    packet["valid"] = False
                    f.update(
                        valid=False,
                        points_b=[],
                        reason="front seam has no reachable near-ground component",
                    )
                elif fault in ("spike", "combined", "contradiction"):
                    for p in f["points_b"]:
                        p[1] += 0.14
        if save:
            (out / f"frame_{seq:03d}.json").write_text(
                json.dumps(
                    dict(
                        seq=seq,
                        ground=packet["front"].get("ground_plane_b"),
                        points=packet["front"].get("points_b"),
                        valid=packet["front"]["valid"],
                        capture=stamp - 10.0,
                        injected=inject[0],
                    ),
                    allow_nan=False,
                )
            )
        return packet, front, rear

    def gate(vision, engine, sensor, data, now, key, pump):
        if key == "2":
            start[0] = now
        if (
            fault == "freeze"
            and inject[0]
            and vision.packet
            and vision.packet["front"]["sequence"] == inject[0]
        ):
            vision.queue.clear()
        result = acquire(vision, engine, sensor, data, now, key, pump)
        if start[0] is not None:
            v = result[1] or {}
            s = v.get("source_status") or {}
            seq = vision.packet["front"]["sequence"] if vision.packet else None
            pause = bool(v.get("r5_front_pause"))
            latest[0] = pause
            state = (
                "X"
                if key == "9"
                else (
                    "pause"
                    if pause
                    else (
                        "ramp"
                        if v.get("r5_recovering")
                        else "rejected" if not v else "rear" if v.get("r5_rear_pause") else "measured"
                    )
                )
            )
            target[0] = engine.s.target[vt.ARM].copy()
            events.append(
                dict(
                    t=now - start[0],
                    seq=seq,
                    state=state,
                    raw=s.get("yaw_rate_rps"),
                    blend=v.get("startup_blend"),
                    base=v.get("base_command_b"),
                    history=s.get("front_history"),
                    fit_rank=s.get("front_fit_candidate_rank"),
                    age=v.get("capture_age_s"),
                    measured=v.get("measurement_valid"),
                )
            )
        return result

    def record(trace, engine, rig, now, obs, command, key):
        if latest[0] and engine.mode == "tracking":
            arm_errors.append(float(np.max(abs(command["q"][vt.ARM] - target[0]))))
            sent.append(float(np.max(abs(engine.last_base))))
        add(trace, engine, rig, now, obs, command, key)
        if events and abs(events[-1]["t"] - now) < 1e-5:
            events[-1].update(mode=engine.mode, requested=engine.last_base.tolist())
        changes.append(
            dict(
                t=now,
                mode=engine.mode,
                x=float(rig.data.qpos[0]),
                y=float(rig.data.qpos[1]),
                yawr=float(obs["gyro_b"][2]),
                command=engine.last_base.tolist(),
            )
        )
        latest[0] = False

    with TemporaryDirectory() as tmp, patch.object(cls, "capture", observed), patch.object(
        vt, "acquire", gate
    ), patch.object(vt.Trace, "add", record):
        row = vt.trial(pipe, advance, None, case, Path(tmp), out, **opts)
    assert max(arm_errors + sent + [0.0]) == 0.0, "pause did not freeze the submitted targets"
    row.update(
        key=name,
        injected=fault,
        injected_seq=inject[0],
        release=pipe.cfg["release"],
        paused_ticks=len(sent),
        max_pause_arm_change=max(arm_errors or [0.0]),
        max_pause_base=max(sent or [0.0]),
        states=Counter(v["state"] for v in events),
    )
    for filename, value in (("events", events), ("motion", changes), ("summary", row)):
        (out / (filename + ".json")).write_text(json.dumps(value, indent=1, allow_nan=False))
    print(
        name,
        row["final_mode"],
        row.get("stop_reason"),
        row.get("trip"),
        row.get("gt_p95_mm"),
        row["all_minimum_gap_mm"],
        row.get("states"),
        flush=True,
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("folder", type=Path)
    arg.add_argument("dest", type=Path)
    arg.add_argument("names", nargs="+")
    arg.add_argument("--save", action="store_true")
    args = arg.parse_args()
    torch.set_num_threads(1)
    baseline.cv2.setNumThreads(1)
    r5k_sim.verify_inputs()
    jobs = {job[0]: job for job in matrix()}
    with TemporaryDirectory() as build, torch.inference_mode():
        pipe = use_bundle(args.folder.resolve())
        advance = baseline.replay.native_filter(build)
        for name in args.names:
            run_case(pipe, advance, args.dest, jobs[name], args.save)
