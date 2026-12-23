"""New R5R/S held-out MuJoCo rig. Rendering and dynamics share a displaced tube.

The fitted scenarios are hypotheses. None is a validated field transform.
"""

from contextlib import ExitStack, contextmanager
from tempfile import TemporaryDirectory
from unittest.mock import patch
from dataclasses import dataclass, replace
from pathlib import Path
import sys, json
import os
import numpy as np
import cv2

from screen import WORK, sim, rig, vt, BUNDLE, correction, save

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vd24_holder"))
import fixture as kit


@dataclass(frozen=True)
class Scene(kit.Holder):
    camera_shift: float = 0.0

    @property
    def camera_R(self):
        return np.eye(3) if self.camera == "original" else correction()[3]


def scene(label):
    if label == "base":
        return Scene(label)
    if label == "tilt":
        return Scene(label, camera="fitted", camera_shift=0.030)
    if label == "lever":
        return Scene(label, 24, 1.5, camera="fitted", camera_shift=0.030)
    if label == "end":
        axis = kit.direction(24, 1.5)
        shift = tuple(np.array([0.774, 0.025, -0.262]) - kit.CLAMP - 0.75 * axis)
        return Scene(label, 24, 1.5, shift=shift, camera="fitted", camera_shift=0.030)
    # Vary assembly and tool mass independently of the actor. Deliberately
    # include a setup with an extended rim and a different holder position.
    tolerance = {
        "recent": (24.67, 1.16, (0.777, 0.025, -0.269), 1.0),
        "shorter": (21.82, 0.07, (0.763, 0.015, -0.207), 1.0),
        "longer": (26.0, 1.5, (0.794, 0.025, -0.288), 1.0),
        "lighter": (24.0, 1.5, (0.774, 0.025, -0.262), 0.8),
        "heavier": (24.0, 1.5, (0.774, 0.025, -0.262), 1.2),
    }
    if label in tolerance:
        down, side, tip, mass = tolerance[label]
        shift = tuple(np.array(tip) - kit.CLAMP - 0.75 * kit.direction(down, side))
        return Scene(label, down, side, shift=shift, camera="fitted", camera_shift=0.030, mass=mass)
    raise ValueError(label)


@contextmanager
def physical_camera(spec, folder, images, history, calibrated=False):
    if spec.name == "base":
        yield
        return

    class Camera(vt.sim.Cameras):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            kit.RenderPose(self.model).put(spec)
            self.model.camera(kit.CAM).pos[2] += spec.camera_shift
            kit.verify_pose(self.model, self.data, spec, True)
            if calibrated:
                M = np.array(self.meta[1]["T_base_camera"]).copy()
                M[:3, :3] = spec.camera_R @ M[:3, :3]
                M[2, 3] += spec.camera_shift
                self.meta[1] = dict(self.meta[1], T_base_camera=M.tolist())

        def capture(self, *args, **kwargs):
            packet, front, back = super().capture(*args, **kwargs)
            r = packet["rear"]
            history.append(
                dict(
                    seq=self.sequence,
                    valid=bool(r["valid"]),
                    why=r.get("reason"),
                    plane=r.get("ground_plane_b"),
                    path=r.get("path_length_m"),
                    front=bool(packet["front"]["valid"]),
                )
            )
            if self.sequence in (7, 17, 21, 26, 39) and images is not None:
                images[self.sequence] = back.copy()
            return packet, front, back

    with patch.object(vt.sim, "Cameras", Camera), patch.object(
        vt.full, "whole_model", lambda *a: kit.physical(spec, folder)
    ):
        yield


@contextmanager
def change(pipe, variant):
    if variant in ("original", "calibrated"):
        yield
        return
    from live_control import mirror_observation70
    from front_geometry import NoMotionBoardVisualController as Ctrl

    if variant.startswith("arm"):
        factory = vt.engine_for

        def create(*args, **kw):
            engine = factory(*args, **kw)
            tick = engine.tick
            infer = pipe.infer_batch

            def step(now, sensor, *args, **kw):
                visual = kw.get("visual")

                def separate(pair):
                    normal = infer(pair).copy()
                    if engine.mode != "tracking":
                        return normal
                    h, *side = map(float, variant[3:].split("y"))
                    y = pair[0].copy()
                    y[5] += h * 0.001 * float(visual["startup_blend"])
                    if side:
                        y[4] = np.clip(
                            y[4] + side[0] * 0.001 * float(visual["startup_blend"]), -0.08, 0.08
                        )
                    altered = infer(np.stack((y, mirror_observation70(y))))
                    normal[:, vt.ARM] = altered[:, vt.ARM]
                    return normal

                with patch.object(pipe, "infer_batch", separate):
                    return tick(now, sensor, *args, **kw)

            engine.tick = step
            return engine

        with patch.object(vt, "engine_for", create):
            yield
        return
    if variant.startswith("ref"):
        step = Ctrl._stabilize_tool_pose

        def bounded(ctrl, result, dt):
            y = np.array(result["tool_pose_b"])
            y[2] += float(variant[3:]) * 0.001 * result["status"]["startup_blend"]
            adjusted = dict(result, tool_pose_b=y.tolist())
            return step(ctrl, adjusted, dt)

        with patch.object(Ctrl, "_stabilize_tool_pose", bounded):
            yield
        return
    raise ValueError(variant)


def run(pipe, advance, variant, pose, i, mm=0, dest=None, mount=None):
    spec = scene(pose)
    job = next(j for j in rig.matrix() if j[0] == f"clean_{i:02d}")
    independent = os.environ.get("R5S_NEW_ROADS") in ("1", "2")
    if independent:
        assert not mm and 0 <= i < 10
        name, case, cfg, fault = job
        sign = -1 if i % 2 else 1
        side = ("straight", "right", "left", "right", "left")[i % 5]
        case = replace(case, seed=7140 + i, road=side, delay_ms=(i * 6) % 18)
        cfg = dict(
            cfg,
            offset=sign * (0.03 + 0.01 * (i % 4)),
            yaw=sign * (-1 if i % 3 == 0 else 1) * (1 + i % 3),
            curve_start=-0.3,
            curvature=0.30 if i < 5 else 0.40,
        )
        if os.environ.get("R5S_NEW_ROADS") == "2":
            case = replace(case, seed=8210 + i, road="right" if i % 2 else "left", delay_ms=(i * 4) % 20)
            cfg.update(
                offset=sign * (0.08 + 0.01 * (i % 5)),
                yaw=sign * (1 if i < 6 else -1) * (4 + i % 3),
                curvature=0.50,
                curve_start=-0.60,
            )
        job = name, case, cfg, fault
    if mm:
        name, case, cfg, fault = job
        job = name, case, dict(cfg, offset=mm * 0.001), fault
    where = (dest or WORK / "physical") / pose / variant / f"offset_{mm:+d}"
    dest = where / f"long_{i:02d}"
    dest.mkdir(exist_ok=True, parents=True)
    if independent:
        stations, _ = vt.sim.vd22_tape_profile(cfg["curvature"], case.seed)
        stations[:, 0] += cfg["curve_start"] - 2.0
        if case.road == "right":
            stations[:, 1] *= -1.0
        if case.road == "straight":
            stations[:, 1] = 0.0
        np.save(dest / "ground.npy", stations)
        save(dest / "settings.json", dict(seed=case.seed, road=case.road, delay_ms=case.delay_ms, **cfg))
    history = []
    record = []
    pictures = {} if i == 0 else None
    plant = []
    step = vt.Trace.add
    last = vt.full.Plant

    class State(last):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            kit.verify_pose(self.m, self.d, spec)
            plant.append(self)

    def collect(trace, engine, machine, t, obs, command, key):
        if engine.mode == "tracking":
            q = obs["q"].copy()
            record.append(
                dict(
                    t=t,
                    q=q,
                    n=-obs["gravity_b"],
                    cmd=command["q"].copy(),
                    tool=engine.tool_pose.copy(),
                    world_feet=machine.data.geom_xpos[machine.feet].copy(),
                    world_tcp=machine.data.site("tool_tcp").xpos.copy(),
                    qd=obs["qd"].copy(),
                    requested=engine.monitor.innovation,
                )
            )
        return step(trace, engine, machine, t, obs, command, key)

    pipe.controller = None
    pipe.previous = np.zeros(18)
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        if os.environ.get("R5S_CONTACTS") == "1":
            from contact import observe

            stack.enter_context(observe(vt, dest, frames=i in (0, 4, 9) and not mm))
        stack.enter_context(
            physical_camera(spec, Path(tmp), pictures, history, mount is None and variant != "original")
        )
        stack.enter_context(patch.object(vt.full, "Plant", State))
        stack.enter_context(patch.object(vt.Trace, "add", collect))
        stack.enter_context(change(pipe, variant) if mount is None else mount(pipe, plant, dest))
        try:
            sim.scenes.run(pipe, advance, where, job, "long", False)
        except (ValueError, RuntimeError) as e:
            if not str(e).startswith(("preview blocked:", "handover rejected:", "preparation timeout")):
                raise
            (dest / "error.txt").write_text(str(e) + "\n")
            print("rejected", variant, pose, i, str(e)[:135], flush=True)
        finally:
            save(dest / "rear.json", history)
            save(dest / "scene.json", spec.describe())
            if pictures:
                for k, img in pictures.items():
                    assert cv2.imwrite(str(dest / f"rear_{k:02d}.png"), img)
            if record:
                np.savez_compressed(
                    dest / "feet.npz", **{k: np.asarray([r[k] for r in record]) for k in record[0]}
                )
            if plant and plant[0].gaps:
                print("preparation", len(plant[0].gaps), round(min(plant[0].gaps), 1), plant[0].contacts)
    if (dest / "summary.json").exists():
        r = json.loads((dest / "summary.json").read_text())
        print(
            "result",
            variant,
            pose,
            i,
            r["stop_s"],
            r["stop_reason"],
            r["all_contacts"],
            r["all_minimum_gap_mm"],
            r["gt_p95_mm"],
            flush=True,
        )


def main():
    sim.scenes.cv2.setNumThreads(1)
    sim.scenes.torch.set_num_threads(1)
    rig.r5k_sim.verify_inputs()
    with TemporaryDirectory() as build, sim.scenes.torch.inference_mode():
        pipe, _ = sim.use_bundle(BUNDLE)
        advance = rig.baseline.replay.native_filter(build)
        for arg in sys.argv[1:]:
            mode, scene_name, i, *mm = arg.split(",")
            run(
                pipe,
                advance,
                mode,
                scene_name,
                int(i),
                int(mm[0]) if mm else 0,
                dest=WORK / os.environ.get("R5S_TRIALS", "physical"),
            )


if __name__ == "__main__":
    main()
