"""Run the guarded sensor and optional trained arm-only adaptation in simulation."""

import sys
from tempfile import TemporaryDirectory
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import torch
from paths import HERE, OUT, BASE, B, read, digest
import trial
from trial import Dispatch, with_speed, ex
from scale_guard import Auxiliary

# Fixture stress cases for testing only. They never reach the actor. The
# tube and the rendered image are always changed together.
EXTRA = {
    "shift_down": (24.0, 1.5, (0.789, 0.025, -0.283), 1.0),
    "mid_down": (25.3, 0.6, (0.784, 0.018, -0.277), 1.15),
    "mid_up": (23.4, 1.0, (0.770, 0.010, -0.254), 0.9),
}


def weight(tag):
    if tag == "scale3":
        return BASE / "models/depth1"
    if tag == "scale6":
        return BASE / "models/depth1"
    assert tag in ("steady1", "steady2")
    return OUT / "models" / tag


@contextmanager
def context(tag):
    modeldir = weight(tag)
    info = read(modeldir / "model.json")
    assert info["live_entry_available"] is False and info["simulation_only"] is True
    assert info["sha256"] == digest(modeldir / "policy.pt")
    base = trial.identity
    make_scene = ex.physical.scene

    def configured(label):
        if label not in EXTRA:
            return make_scene(label)
        down, side, tip, mass = EXTRA[label]
        kit = ex.physical.kit
        shift = tuple(np.asarray(tip) - kit.CLAMP - 0.75 * kit.direction(down, side))
        return ex.physical.Scene(
            label, down, side, shift=shift, camera="fitted", camera_shift=0.030, mass=mass
        )

    def identity(*args):
        entry = base(*args)
        entry.update(actor=info["sha256"], weights=info["version"], check_width=True)
        for name in ("advanced.py", "scale_guard.py", "residual.py"):
            entry["code"][name] = digest(HERE / name)
        return entry

    @contextmanager
    def mount_model(mode):
        import vd24_mount as mount

        @contextmanager
        def model(label, log):
            assert label == tag
            fn = Dispatch(modeldir)
            fn.depth = Auxiliary(mode=mode, early=tag != "scale6")
            with patch.object(mount, "paired_actions", fn), with_speed(
                ex.closed.vt, fn, log
            ), fn.depth.recording(log):
                yield

        with patch.object(ex, "model", model):
            yield

    with patch.object(trial, "identity", identity), patch.object(
        trial, "mount_model", mount_model
    ), patch.object(ex.physical, "scene", configured):
        yield


if __name__ == "__main__":
    trial.check()
    tag, scene, i, off, group, mode, roads = sys.argv[1:]
    with TemporaryDirectory() as build, torch.inference_mode(), context(tag):
        pipe = ex.closed.load(B)
        advance = ex.closed.rig.baseline.replay.native_filter(build)
        trial.run(pipe, advance, tag, scene, int(i), int(off), group, mode, int(roads))
