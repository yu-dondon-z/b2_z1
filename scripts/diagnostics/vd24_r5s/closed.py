"""Verify the actual R5S vision and policy adapters in the R5R closed-loop rig."""

from contextlib import contextmanager, nullcontext, ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
import os
import numpy as np
from physical import run, rig, vt, sim, WORK, save

NAME = "vd24_pc4_20261222_r5s"
BUNDLE = Path(os.environ.get("R5S_BUNDLE", WORK / "offline" / NAME)).resolve()


def load(folder):
    pipe = rig.use_bundle(folder)
    from vd24_cycle import SameFrameFit
    import vd24_mount

    if folder.parent.name == "frozen":
        from vd24_cycle import WalkingGuard
    else:
        from vd24_mount_guard import MountedWalkingGuard as WalkingGuard
    assert folder.name == NAME and Path(vd24_mount.__file__).parent == folder
    assert pipe.cfg["r5s_offline_adapter"] is True
    pipe.frame_fit_factory = SameFrameFit
    engine_for = vt.engine_for
    vt.ReferenceUnfoldGuard = WalkingGuard

    def factory(*args, **kw):
        engine = engine_for(*args, **kw)
        assert isinstance(args[1], WalkingGuard) and engine.mount_adapter
        pipe.epoch = engine.hover_since = -1.0
        tick = engine.tick

        def step(*a, **k):
            with args[1].walking_tick() if engine.mode in ("tracking", "braking") else nullcontext():
                result = tick(*a, **k)
                pipe.epoch = engine.hover_since = vd24_mount.hover_epoch(
                    engine.hover_since, engine.mode, engine.preparation.phase, a[0] if a else k["now"]
                )
                return result

        engine.tick = step
        return engine

    vt.engine_for = factory
    return pipe


@contextmanager
def registered(pipe, plant, folder):
    """Use encoder/IMU samples and rendered images only. No simulated surface or camera pose."""
    from vd14_motion_compensation import LegKinematics
    import vd24_mount as mount

    camera = mount.HoverCamera(LegKinematics(BUNDLE / "model/robot.urdf", pipe.cfg["joint_names"]))
    original = vt.sim.Cameras.capture
    calls = []
    relief = []
    records = []
    adapt = mount.paired_actions

    def trace(infer, obs, mirror, blend, *extra):
        acts = adapt(infer, obs, mirror, blend, *extra)
        relief.append(float(extra[0]) if extra else 0.0)
        calls.append(float(blend))
        return acts

    def capture(cam, physics, stamp, gravity, joints):
        sample = dict(
            q=joints.copy(),
            qd=physics.qvel[plant[0].v].copy(),
            gravity_b=gravity.copy(),
            gyro_b=physics.qvel[3:6].copy(),
            b2_receipt=stamp,
            z1_receipt=stamp,
            fault=False,
        )
        original_packet = pipe.packet

        def process(fm, fi, rm, ri, z):
            packet, meta = camera.capture(original_packet, fm, fi, rm, ri, z, sample, pipe.epoch)
            rec = dict(
                packet["r5s_floor"],
                t=stamp,
                qd_max=float(np.max(abs(sample["qd"]))),
                gyro_norm=float(np.linalg.norm(sample["gyro_b"])),
            )
            if len(records) < 10:
                rec.update(
                    arm=sample["q"][mount.ARM_IDS],
                    ground={k: v for k, v in packet["rear"].items() if k.startswith("ground_")},
                )
            records.append(rec)
            return packet

        with patch.object(pipe, "packet", process):
            return original(cam, physics, stamp, gravity, joints)

    try:
        with patch.object(vt.sim.Cameras, "capture", capture), patch.object(
            mount, "paired_actions", trace
        ):
            yield
    finally:
        save(
            folder / "registration.json",
            dict(
                frames=records,
                calls=len(calls),
                max_blend=max(calls, default=0.0),
                max_relief=max(relief, default=0.0),
                relief_ticks=sum(a > 0 for a in relief),
            ),
        )


def main():
    sim.scenes.cv2.setNumThreads(1)
    sim.scenes.torch.set_num_threads(1)
    rig.r5k_sim.verify_inputs()
    with TemporaryDirectory() as build, sim.scenes.torch.inference_mode():
        pipe = load(BUNDLE)
        advance = rig.baseline.replay.native_filter(build)
        for arg in sys.argv[1:]:
            mode, scene_name, i, *mm = arg.split(",")
            with ExitStack() as stack:
                if mode.startswith(("sweep", "limit")):
                    import vd24_mount as mount

                    pair, *limits = mode[5:].split("l")
                    h, y = map(int, pair.split("y"))
                    stack.enter_context(patch.object(mount, "ARM_HEIGHT_M", h * 0.001))
                    stack.enter_context(patch.object(mount, "ARM_LATERAL_M", y * 0.001))
                    if mode.startswith("limit"):
                        adapted = mount.paired_actions

                        def isolated(infer, x, mirror, blend):
                            calls = [0]

                            def bounded(pair):
                                calls[0] += 1
                                if calls[0] == 1:
                                    pair = pair.copy()
                                    limit = float(limits[0]) * 0.001
                                    pair[:, 4] = np.clip(pair[:, 4], -limit, limit)
                                return infer(pair)

                            return adapted(bounded, x, mirror, blend)

                        stack.enter_context(patch.object(mount, "paired_actions", isolated))
                if mode.startswith(("ly", "turn", "adaptive", "recover", "sat")):
                    from compare import trial

                    stack.enter_context(trial(mode))
                destination = WORK / os.environ.get("R5S_TRIALS", "physical")
                run(
                    pipe,
                    advance,
                    mode,
                    scene_name,
                    int(i),
                    int(mm[0]) if mm else 0,
                    dest=destination,
                    mount=registered,
                )


if __name__ == "__main__":
    main()
