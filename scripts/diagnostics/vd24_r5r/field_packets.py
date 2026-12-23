"""Offline R5R sensitivity check with the real paired camera packets and control schedule.

Visual inputs are replayed exogenously. Joint angles, IMU and dynamic response
come only from MuJoCo. No hardware, network or actual drive commands.
"""

from tempfile import TemporaryDirectory
from types import SimpleNamespace
from threading import Lock
from unittest.mock import patch
import json
import sys
import numpy as np
from foot_simulation import sim, vt, rig, OUT, BUNDLE

RUN = OUT.parent / "live_gemec5ff_full"


class CameraHistory:
    def __init__(self):
        raw = (RUN / "control.jsonl").read_bytes()
        self.rows = [json.loads(r) for r in raw[: raw.rfind(b"\n")].splitlines()]
        i = next(i for i, r in enumerate(self.rows) if r["mode"] == "tracking")
        self.motion = [r for r in self.rows if r["mode"] == "tracking"]
        self.first = i
        self.start = self.rows[i]["time"]
        self.packets = {}
        self.rows = self.rows[i - 150 : i + len(self.motion)]
        self.steps = np.rint([(r["time"] - self.start) / vt.DT for r in self.motion]).astype(int)
        self.frames = np.rint([(r["b2_receipt"] - self.start) / vt.DT for r in self.motion]).astype(int)
        self.dispatch = np.rint(
            [
                (r["b2_receipt"] + r["b2_age_at_dispatch_ms"] * 0.001 - self.start) / vt.DT
                for r in self.motion
            ]
        ).astype(int)
        assert (self.frames <= self.steps).all() and np.all(np.diff(self.frames) > 0)
        assert len(self.motion) == 468 and np.all(np.diff(self.dispatch) > 0)

    def prepare(self, origin):
        for row in self.rows:
            seq = row["rear_sequence"]
            if seq in self.packets:
                continue
            pkt = json.loads((RUN / "vision/pairs" / f"{seq:08d}" / "packet.json").read_text())
            assert pkt["valid"] and row["vision_valid"]
            for side in ("front", "rear"):
                pkt[side]["capture_timestamp"] += origin - self.start
            pkt["front"]["imu_host_receive_timestamp"] += origin - self.start
            self.packets[seq] = pkt

    def sense(self, idx, pipe, pump, engine, obs, now):
        row = self.rows[idx + 150]
        key = "2" if idx == 0 else None
        packet = self.packets[row["rear_sequence"]]
        visual = rig.baseline.visual_reference(pipe, pump, packet, obs, now)
        key, visual = vt.dual_camera_input(engine, obs, key, packet, visual, now)
        if visual is None or not visual["valid"]:
            raise RuntimeError(("missing image", idx, now, engine.mode, visual))
        return key, visual


def experiment(pipe, advance, delay, mu, add_dispatch, variant="full"):
    assert variant in (
        "full",
        "no_turn",
        "center",
        "both",
        "flip_y",
        "half_y",
        "leg_center",
        "arm_center",
        "split_full",
        "split_center",
    )
    hist = CameraHistory()
    pipe.controller = None
    history = getattr(pipe.perception, "front_continuity", None)
    if history is not None:
        history.reset()
    plant, engine = vt.get_ready(pipe, advance, None, 0.0, 0.0)
    origin = plant.now + 3.0
    hist.prepare(origin)
    pump = SimpleNamespace(allow_motion=False, lock=Lock(), motion_error=None)
    for idx in range(-150, 0):
        obs = plant.sample(plant.now)
        key, visual = hist.sense(idx, pipe, pump, engine, obs, plant.now)
        engine.tick(plant.now, obs, key=key, visual=visual)
        plant.step(engine.s, "hover")
    assert engine.balance.ready, (engine.mode, engine.reason)
    case = vt.Case(delay_ms=delay, friction=mu)
    robot = vt.Rig(case, advance, plant.m, plant.d, plant.state, plant.inputs, plant.bias)
    robot.model.geom_friction[[robot.floor] + robot.feet, 0] = mu
    robot.active = tuple(v[vt.LEGS].copy() for v in (engine.s.target, engine.s.kp, engine.s.kd))
    for index, target in enumerate(plant.delay):
        robot.arm_ticks.append((index * 10, target.copy()))
    robot.sample_at = set(hist.frames)
    rows = []
    for idx, (tick, stamp, submit, r) in enumerate(
        zip(hist.steps, hist.frames, hist.dispatch, hist.motion)
    ):
        seconds = tick * vt.DT
        now = origin + seconds
        obs = robot.sample(tick, stamp)
        obs["z1_receipt"] += origin
        obs["b2_receipt"] += origin
        key, visual = hist.sense(idx, pipe, pump, engine, obs, now)
        # Counterfactuals only in this simulation. Leave the packet, controller
        # state, release and safety envelope unmodified. The preview is identical.
        if variant != "full":
            pose = np.array(visual["tool_pose_b"], copy=True)
            velocity = np.array(visual["base_command_b"], copy=True)
            if variant in ("no_turn", "both"):
                velocity[2] = 0.0
            if variant in ("center", "both", "flip_y", "half_y"):
                # Crossfade to the test lateral reference in the first second.
                u = min(seconds, 1.0)
                factor = {"center": 0.0, "both": 0.0, "flip_y": -1.0, "half_y": 0.5}[variant]
                pose[1] *= 1 + (factor - 1.0) * u * u * (3 - 2 * u)
            visual = dict(visual, tool_pose_b=pose, base_command_b=velocity)
        if add_dispatch:
            # Replicate the archived duration from signal read to limiter evaluation.
            guard = r["gait_guard"]
            engine.s.clock = lambda: obs["b2_receipt"] + guard["reference_age_ms"] * 0.001
        if variant in ("leg_center", "arm_center", "split_full", "split_center"):
            # Diagnostic only. Keep the same joint state, memory, yaw and tool
            # orientation for both calls. Re-evaluate the mirrored pair with
            # the lateral reference faded out for one group of outputs.
            infer = pipe.infer_batch
            groups = {
                "leg_center": vt.LEGS,
                "arm_center": vt.ARM,
                "split_full": np.arange(0),
                "split_center": np.arange(18),
            }

            def separate(x):
                assert x.shape == (2, 70) and abs(x[0, 4] + x[1, 4]) < 1e-7
                modified = x.copy()
                u = min(seconds, 1.0)
                # Use the same float64-to-float32 path as the all-output control.
                if u > 0:
                    y = visual["tool_pose_b"][1]
                    assert abs(x[0, 4] - y) < 1.0e-6
                    centered = y * (1.0 - u * u * (3.0 - 2.0 * u))
                    modified[:, 4] = [centered, -centered]
                normal = infer(x).copy()
                isolated = infer(modified)
                axes = groups[variant]
                normal[:, axes] = isolated[:, axes]
                return normal

            with patch.object(pipe, "infer_batch", separate):
                command = engine.tick(now, obs, key=key, visual=visual)
        else:
            command = engine.tick(now, obs, key=key, visual=visual)
        if engine.mode != "tracking" or engine.arm_degraded:
            print("stopped", idx, engine.mode, engine.reason, engine.monitor.reason, flush=True)
            break
        assert visual["sequence"] == r["rear_sequence"]
        rows.append(
            dict(
                t=seconds,
                stamp=stamp * vt.DT,
                q=obs["q"],
                n=-obs["gravity_b"],
                qd=obs["qd"],
                command=command["q"].copy(),
                limit=engine.monitor.bound,
                innovation=engine.monitor.innovation,
                base_command=engine.last_base.copy(),
                yaw_error=visual["source_status"]["yaw_rate_rps"] - r["visual_status"]["yaw_rate_rps"],
                seq=visual["sequence"],
                base=robot.data.qpos[:7].copy(),
                tcp=visual["tool_pose_b"],
            )
        )
        robot.leg_wait = round(delay * 0.001 / vt.DT) + (submit - tick if add_dispatch else 0)
        robot.issue(command)
        if add_dispatch:
            engine.s.last_send = origin + submit * vt.DT
    assert len(rows) > 50
    dst = OUT / ("replay" if variant == "full" else "contrast")
    dst.mkdir(exist_ok=True)
    result = dict(
        variant=variant,
        delay_ms=delay,
        mu=mu,
        dispatch=bool(add_dispatch),
        count=len(rows),
        reason=engine.monitor.reason or engine.mode,
        peak_yaw_difference=float(np.max(np.abs([r["yaw_error"] for r in rows]))),
        peak_speed=float(robot.peak_qd),
        nominal_kg=1.0,
    )
    name = f"packets_{delay:02d}_{int(round(mu*100)):03d}_{int(add_dispatch)}"
    if variant != "full":
        name = variant + "_" + name
    np.savez_compressed(dst / f"{name}.npz", **{k: np.asarray([r[k] for r in rows]) for k in rows[0]})
    (dst / f"{name}.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(result, flush=True)


def main():
    sim.scenes.cv2.setNumThreads(1)
    sim.scenes.torch.set_num_threads(1)
    rig.r5k_sim.verify_inputs()
    with TemporaryDirectory() as build, sim.scenes.torch.inference_mode():
        pipe, _ = sim.use_bundle(BUNDLE)
        advance = rig.baseline.replay.native_filter(build)
        for job in sys.argv[1:]:
            ms, fr, disp, *mode = job.split(",")
            experiment(pipe, advance, int(ms), float(fr), int(disp), *mode)


if __name__ == "__main__":
    main()
