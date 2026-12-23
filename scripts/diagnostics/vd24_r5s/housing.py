"""Offline camera housing sensitivity along a simulated R5R reference, with nominal guards."""

from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path
import sys
import numpy as np
from physical import sim, vt, rig, BUNDLE, WORK, scene, kit, save
from screen import ROOT


def main():
    sys.path.insert(0, str(ROOT / "deployment/vd24/r5s"))
    sim.scenes.cv2.setNumThreads(1)
    sim.scenes.torch.set_num_threads(1)
    pipe, _ = sim.use_bundle(BUNDLE)
    from live_geometry import (
        REAR_CAMERA_CENTER_B as c,
        REAR_CAMERA_HALF_M as h,
        tube_primitive_lower_bound,
    )
    from vd24_mount_guard import STATIONS, COVER_M, SLEEVE_END_M, SLEEVE_AXIS
    from vd5_gun_mask import EncoderGunMask

    k = EncoderGunMask(BUNDLE / "model/robot.urdf")
    spec = scene("end")
    options = [
        ("nominal", c, np.eye(3), h),
        ("padded", c, np.eye(3), h + 0.013),
        ("fitted", c + [0, 0, 0.03], spec.camera_R, h),
        ("envelope", c, np.eye(3), h + np.array([0.013, 0.013, 0.073])),
    ]
    records = []

    def observe(t, mode, q, label):
        p, R = k.link_pose(q[vt.ARM])
        u = R @ SLEEVE_AXIS
        end = p + R @ SLEEVE_END_M
        pts = end - STATIONS * u
        rec = dict(t=t, q=q[vt.ARM], label=label, phase=mode)
        for name, cam, M, H in options:
            residual = np.maximum(0.0, np.abs((pts - cam) @ M) - H)
            rec[name] = float(np.linalg.norm(residual, axis=1).min() - COVER_M)
            if rec[name] < 0.05:
                rec[name] = tube_primitive_lower_bound(
                    end - 0.55 * u, u, 0.028, 1.1, pts[::-1], cam, M, "box", H
                )
        records.append(rec)

    original = vt.engine_for

    def factory(*a, **kw):
        engine = original(*a, **kw)
        tick = engine.tick

        def step(t, sensor, *args, **kwargs):
            result = tick(t, sensor, *args, **kwargs)
            for obj, label in [(sensor, "measured"), (result, "issued")]:
                observe(t, engine.mode, obj["q"], label)
            return result

        engine.tick = step
        return engine

    with TemporaryDirectory() as temp, patch.object(vt, "engine_for", factory), patch.object(
        vt.full, "whole_model", lambda *a: kit.physical(spec, Path(temp))
    ), sim.scenes.torch.inference_mode():
        advance = rig.baseline.replay.native_filter(temp)
        vt.get_ready(pipe, advance, None, 0.0, 0.0)
    save(WORK / "audit" / "housing.json", records)
    for label, *_ in options:
        for kind in ("measured", "issued"):
            worst = min([r for r in records if r["label"] == kind], key=lambda r: r[label])
            print(
                label,
                kind,
                round(worst[label] * 1000.0, 1),
                worst["phase"],
                worst["t"],
                np.round(worst["q"], 2),
            )


if __name__ == "__main__":
    main()
