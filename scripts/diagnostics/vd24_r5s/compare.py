"""Offline only. Replay the archived stream with one-at-a-time input changes."""

from contextlib import contextmanager
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
import numpy as np

import archive
from closed import BUNDLE, load, sim, rig, vt


@contextmanager
def trial(tag):
    import vd24_mount as mount

    if tag.startswith("arm"):
        height, lateral = map(int, tag[3:].split("y"))
        with patch.object(mount, "ARM_HEIGHT_M", height / 1000.0), patch.object(
            mount, "ARM_LATERAL_M", lateral / 1000.0
        ):
            yield
        return
    raw = mount.paired_actions
    from vd24_balance import Balance

    original_scale = Balance.scale
    weights = [0.0, 0.0, 0.0]
    sat = [None, 0.0]
    if tag.startswith("recover"):
        from vd14_motion_compensation import LegKinematics
        from recovery import Recovery
        import json

        profile = json.loads((BUNDLE / "profile.json").read_text())
        legs = LegKinematics(BUNDLE / "model/robot.urdf", profile["joint_names"])
        rec = Recovery(legs, *[int(v) / 1000.0 for v in tag[7:].split("x")])
        q0 = None
        base_tick = vt.engine_for

        def build(*args, **kw):
            nonlocal q0
            q0 = args[0].q0
            return base_tick(*args, **kw)

    def smooth(balance, obs, elapsed):
        if elapsed <= weights[0]:
            weights[:] = [0.0, 0.0, 0.0]
        dt = np.clip(elapsed - weights[0], 0.0, 0.05)
        weights[0] = elapsed
        if tag.startswith("sat"):
            dwell, ramp, turn = map(int, tag[3:].split("x"))
            weights[1] += (-np.expm1(-dt)) * (float(obs[2]) - weights[1])
            if dt == 0.0 or abs(float(obs[4])) < 0.075:
                sat[0] = None
            elif sat[0] is None:
                sat[0] = elapsed
            ramping = sat[0] is not None and elapsed - sat[0] >= 0.001 * dwell
            sat[1] = np.clip(sat[1] + dt * (1.0 if ramping else -0.5) / (0.001 * ramp), 0.0, 1.0)
            u = max(sat[1], np.clip((abs(weights[1]) - 0.001 * turn) / 0.1, 0.0, 1.0))
            weights[2] = u * u * (3.0 - 2.0 * u)
        elif tag.startswith("recover"):
            weights[2] = rec.step(elapsed, obs[16:34] + q0, -obs[13:16])
        elif tag.startswith("adaptive"):
            limit, tau, minimum = map(int, tag[8:].split("x"))
            weights[1] += (-np.expm1(-dt / (tau * 0.001))) * (float(obs[2]) - weights[1])
            u = np.clip((abs(weights[1]) - limit * 0.001) / 0.100, 0.0, 1.0)
            weights[2] = u * u * (3.0 - 2.0 * u) * (1.0 - 0.01 * minimum)
        return original_scale(balance, obs, elapsed)

    def adapt(infer, obs, mirror, blend):
        a = obs.copy()
        if tag.startswith("lz"):
            a[5] += float(tag[2:]) * 0.001 * blend
        elif tag.startswith("lx"):
            a[3] += float(tag[2:]) * 0.001 * blend
        elif tag.startswith("ly"):
            a[4] *= 1.0 + (float(tag[2:]) * 0.01 - 1.0) * blend
        elif tag.startswith(("adaptive", "recover", "sat")):
            a[4] *= 1.0 - weights[2] * blend
        elif tag.startswith("turn"):
            # Scale only the leg input for a large angular request. Use the
            # actual post-scale policy command, not the earlier camera request.
            scale = float(tag[4:]) * 0.01
            w = np.clip((abs(float(a[2])) - 0.045) / 0.045, 0.0, 1.0)
            a[4] *= 1.0 + (scale - 1.0) * blend * w * w * (3.0 - 2.0 * w)
        elif tag.startswith("pace"):
            scale = float(tag[4:]) * 0.01
            a[0] *= 1.0 + (scale - 1.0) * blend
        elif tag.startswith("yaw"):
            a[2] *= 1.0 + (float(tag[3:]) * 0.01 - 1.0) * blend
        else:
            raise ValueError(tag)
        count = [0]

        def evaluate(pair):
            count[0] += 1
            return infer(np.stack((a, mirror(a))) if count[0] == 1 else pair)

        return raw(evaluate, obs, mirror, blend)

    with patch.object(mount, "paired_actions", adapt), patch.object(
        Balance, "scale", smooth
    ), patch.object(vt, "engine_for", build if tag.startswith("recover") else vt.engine_for):
        yield


def main():
    sim.scenes.cv2.setNumThreads(1)
    sim.scenes.torch.set_num_threads(1)
    rig.r5k_sim.verify_inputs()
    with TemporaryDirectory() as build, sim.scenes.torch.inference_mode():
        # Detector is unused here. Load on CPU to avoid interfering with graphics tasks.
        def cpu_only(*a, **kw):
            return vt.sim.Pipeline("cpu", load_actor=False)

        with patch.object(rig.baseline.sim, "detector", cpu_only):
            pipe = load(BUNDLE)
        advance = rig.baseline.replay.native_filter(build)
        for arg in sys.argv[1:]:
            name, ms, mu = arg.split(",")
            with trial(name):
                archive.fixed(pipe, advance, name, int(ms), float(mu))


if __name__ == "__main__":
    main()
