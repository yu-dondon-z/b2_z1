"""MuJoCo comparison on the same R5Q scenes. No live camera or control transport."""

from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import importlib.util
import json

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("q_scenes", here.parent / "vd24_r5q/simulation.py")
scenes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scenes)
rig = scenes.rig


def use_bundle(folder):
    pipe = rig.use_bundle(folder)
    from vd24_cycle import SameFrameFit, WalkingGuard

    assert folder.name == "vd24_pc4_20261222_r5r"
    pipe.frame_fit_factory = SameFrameFit
    original = rig.vt.engine_for
    rig.vt.ReferenceUnfoldGuard = WalkingGuard
    counts = Counter()

    def factory(pipe, guard, cfg):
        assert isinstance(guard, WalkingGuard)
        engine = original(pipe, guard, cfg)
        step = engine.tick

        def tick(*args, **kwargs):
            walking = engine.mode in ("tracking", "braking")
            with guard.walking_tick() if walking else nullcontext():
                result = step(*args, **kwargs)
            if walking:
                counts["ticks"] += 1
                counts["checks"] += len(guard.check_ms)
                counts["full"] += guard.audits
                fit = getattr(pipe.controller, "front_fit", None)
                if kwargs.get("visual") and fit and fit.reused:
                    counts["reuse"] += 1
            return result

        engine.tick = tick
        return engine

    rig.vt.engine_for = factory
    return pipe, counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    scenes.cv2.setNumThreads(1)
    scenes.torch.set_num_threads(1)
    rig.r5k_sim.verify_inputs()
    jobs = {job[0]: job for job in rig.matrix()}
    with TemporaryDirectory() as build, scenes.torch.inference_mode():
        pipe, counts = use_bundle(args.bundle.resolve())
        advance = rig.baseline.replay.native_filter(build)
        for name in args.names:
            counts.clear()
            kind, idx = name.rsplit("_", 1)
            job = jobs[("missing_" if kind == "missing" else "clean_") + idx]
            scenes.run(pipe, advance, args.out, job, kind, False)
            assert counts["ticks"] and counts["full"] and counts["checks"] and counts["reuse"], counts
            (args.out / name / "cycle.json").write_text(json.dumps(counts) + "\n")


if __name__ == "__main__":
    main()
