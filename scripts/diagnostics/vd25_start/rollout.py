"""One isolated simulation per invocation. No live entry point."""
import os
import sys
from contextlib import ExitStack, contextmanager
from tempfile import TemporaryDirectory
from unittest.mock import patch
from functools import partial
import numpy as np
import torch

from study import HERE, HEIGHT, SRC, TRIALS, BASE, B, POLICY, EXPECTED, digest, read, save, folder
import trial
import advanced
from entry import EntryCamera
from stabilized import Gated


@contextmanager
def mounted(tag, raw, *, make=None):
    assert digest(POLICY / "policy.pt") == EXPECTED
    assert read(POLICY / "model.json")["formula"] == digest(HEIGHT / "trim.py")
    original = trial.identity
    if make is None:
        height_tag = {"bend0": "trim2", "bend2": "start2", "bend3": "start3", "bend4":"start3"}.get(tag, tag)
        if tag.startswith("bendp"):
            height_tag="start3"
        make = Gated if height_tag == "trim2" else partial(EntryCamera, version=height_tag)

    def identity(*args):
        out = original(*args)
        for name in ("trim.py", "stabilized.py", "outline.py", "local_mask.py"):
            out["code"][name] = digest(HEIGHT / name)
        out.update(clipped_width=True, signed_trim=True, lift_hysteresis=True)
        out["entry_code"] = {name: digest(HERE / name) for name in ("arc.py", "entry.py")}
        if tag.startswith("bend"):
            out["entry_code"]["corridor.py"] = digest(HERE/"corridor.py")
        if tag=="bend4":
            out["entry_code"]["near_strip.py"]=digest(HERE/"near_strip.py")
        if tag.startswith("bendp"):
            out["entry_code"]["lag_experiment.py"]=digest(HERE/"lag_experiment.py")
            out["leg_input_prediction_ms"]=int(tag[5:])
        if out["group"].startswith(("reserved_fresh_", "attack_", "reserved_lag")):
            out["entry_code"]["validation.py"] = digest(HERE/"validation.py")
        if out["group"].startswith("reserved_lag"):
            out["entry_code"]["delay_probe.py"]=digest(HERE/"delay_probe.py")
        return out

    with patch.object(advanced, "weight", lambda _: POLICY), patch.object(
        advanced, "Auxiliary", make
    ), patch.object(trial, "identity", identity), patch.object(trial, "OUT", raw), advanced.context(tag):
        yield


@contextmanager
def extra(job):
    """Modify the fixture and its images together. The agent never sees these parameters."""
    tag, scene, i, off, group, mode, roads = job
    import assist
    import heldout
    trace = None
    with ExitStack() as stack:
        if group.startswith("reserved_"):
            import reserved
            from validation import fresh
            if group.startswith("reserved_lag"):
                from delay_probe import spec as ms_spec
                spec=ms_spec(group,scene,i)
            else:
                spec = (fresh if group.startswith("reserved_fresh_") else reserved.specification)(scene, i)
            route = {k: spec[k] for k in ("seed", "delay_ms", "lag_ms", "road", "offset", "yaw",
                                          "curve_start", "curvature")}
            physical = trial.ex.physical
            kit = physical.kit

            def configure(label):
                assert label == scene
                shift = tuple(np.array(spec["tip"]) - kit.CLAMP - .75 * kit.direction(spec["down"], spec["side"]))
                return physical.Scene(label, spec["down"], spec["side"], shift=shift, camera="fitted",
                                      camera_shift=spec["camera_shift"], mass=spec["mass"])

            def road(index, lag):
                assert index == i and lag == spec["lag_ms"]
                return route.copy()

            stack.enter_context(patch.object(heldout, "specification", road))
            stack.enter_context(heldout.roads(physical, i, spec["lag_ms"]))
            stack.enter_context(patch.object(physical, "scene", configure))
        if group.startswith(("transfer_", "refine_")):
            from transfer import Transfer
            trace = Transfer(i)
            stack.enter_context(patch.object(assist, "perturb", trace.apply))
        if mode in ("minus10", "plus10"):
            def bias(name, seq, z, im, meta):
                return z + (.010 if name == "plus10" else -.010), im, meta
            stack.enter_context(patch.object(assist, "perturb", bias))
        yield
        if trace is not None:
            save(folder(job) / "transfer.json", trace.history)


def one(job):
    tag, scene, i, off, group, mode, roads = job
    trial.check()
    assert read(B / "profile.json")["motion_enabled"] is False
    with TemporaryDirectory() as build, torch.inference_mode(), extra(job), mounted(tag, TRIALS):
        engine = trial.ex.closed
        pipe = engine.load(B)
        advance = engine.rig.baseline.replay.native_filter(build)
        with ExitStack() as stack:
            if tag.startswith("bend"):
                from corridor import continuation
                stack.enter_context(continuation())
            if tag=="bend4":
                from near_strip import recover
                stack.enter_context(recover(folder(job,TRIALS)))
            if tag.startswith("bendp"):
                from lag_experiment import probe
                stack.enter_context(probe(tag))
            if group.startswith("attack_"):
                from validation import disturbance
                stack.enter_context(disturbance(job,folder(job)))
            if group.startswith("reserved_lag"):
                from delay_probe import observe
                stack.enter_context(observe(job))
            trial.run(pipe, advance, *job)


if __name__ == "__main__":
    tag, scene, index, off, group, mode, roads = sys.argv[1:]
    os.environ["R5S_NEW_ROADS"] = roads
    one((tag, scene, int(index), int(off), group, mode, int(roads)))
