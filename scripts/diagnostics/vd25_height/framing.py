"""Physical rear-camera framing sensitivity in simulation, no changes to images.

Rotate about the horizontal axis of the camera, preserving its optical center.
The unchanged floor registration must estimate the change from a static preview.
The decision policy, release calibration files, and the forward camera are frozen.
"""

import sys
import runpy
from unittest.mock import patch
import numpy as np
from paths import HERE, OUT, read, digest, save
import trial
import reserved


def change_view(R, nominal, deg):
    from scipy.spatial.transform import Rotation

    turn = Rotation.from_euler("x", deg, degrees=True).as_matrix()
    return R @ nominal @ turn @ nominal.T


def run():
    tag, scene, i, off, group, mode, roads = sys.argv[1:]
    degrees = int(group.split("_")[1]) / 10.0
    assert tag == "trim2" and degrees in (1.5, 3.0) and off == "0" and mode == "normal"
    assert group == f"framing_{int(degrees*10)}_trim2"
    spec = trial.ex.physical
    existing = spec.Scene.camera_R.fget
    nominal = spec.kit.setup()[-1][:3, :3]

    def rotate(scene):
        return change_view(existing(scene), nominal, degrees)

    start = trial.run
    story = trial.identity

    def identity(*args):
        result = story(*args)
        result["extra_pitch"] = degrees
        result["code"]["framing.py"] = digest(HERE / "framing.py")
        return result

    def trial_with_camera(pipe, advance, version, fixture, index, offset, where, aux, routes):
        assert where == "reserved_trim2"
        start(pipe, advance, version, fixture, index, offset, group, aux, routes)

    with patch.object(spec.Scene, "camera_R", property(rotate)), patch.object(trial, "identity", identity):
        if scene in reserved.GROUPS:
            assert roads == "0"
            with patch.object(trial, "run", trial_with_camera), patch.object(
                sys, "argv", [*sys.argv[:5], "reserved_trim2", mode, roads]
            ):
                reserved.run()
            base = "reserved_trim2"
        else:
            runpy.run_path(str(HERE / "stabilized.py"), run_name="__main__")
            base = "challenge_trim2" if roads == "2" else "pair_trim2"
    key = f"{scene}/trim2/offset_+0/long_{int(i):02d}"
    dest = OUT / group / key
    old = read(OUT / base / key / "scene.json")
    new = read(dest / "scene.json")
    expected = change_view(np.array(old.pop("camera_rotation")), nominal, degrees)
    np.testing.assert_allclose(expected, new.pop("camera_rotation"), atol=1.0e-8)
    assert old == new
    signature = dict(
        offset_deg=degrees,
        pair=base + "/" + key,
        same_fixture=True,
        old_sha=digest(OUT / base / key / "scene.json"),
        new_sha=digest(dest / "scene.json"),
    )
    save(dest / "mount_check.json", signature)


if __name__ == "__main__":
    run()
