"""Independent frozen paired test. All scene data remain in the simulation.

Thirty additional trajectories with simultaneous mount, mass, starting-pose,
curvature and delay changes, generated only after freezing the models.
"""

import sys
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from paths import HERE, SRC, OUT, BASE, B, digest, read, save

GROUPS = ("upper_field", "center_field", "lower_field")


def specification(scene, i):
    group = GROUPS.index(scene)
    assert 0 <= i < 10
    index = 10 * group + i
    rng = np.random.default_rng(65710 + index)

    def draw(a, b, n=4):
        return round(float(rng.uniform(a, b)), n)

    down, side, tip = (
        (23.4, 1.0, (0.770, 0.010, -0.254)),
        (24.67, 1.16, (0.777, 0.025, -0.269)),
        (26.0, 1.5, (0.794, 0.025, -0.288)),
    )[group]
    return dict(
        seed=65710 + index,
        delay_ms=int(rng.integers(0, 9)) * 2,
        lag_ms=(80, 120, 160)[index % 3],
        road=("straight", "right", "left", "right", "left")[i % 5],
        offset=draw(-0.060, 0.060),
        yaw=draw(-3.5, 3.5, 3),
        curve_start=draw(-0.49, -0.24),
        curvature=draw(0.23, 0.43),
        model=scene,
        down=down + draw(-0.45, 0.45),
        side=side + draw(-0.45, 0.45),
        tip=[round(x + draw(-0.004, 0.004), 4) for x in tip],
        mass=draw(0.80, 1.2),
        camera_shift=draw(0.025, 0.035),
    )


def plan():
    data = dict(
        actors={
            tag: digest(p / "models" / tag / "policy.pt")
            for tag, p in (("depth1", BASE), ("steady1", OUT), ("trim1", OUT))
        },
        code={
            name: digest(HERE / name)
            for name in (
                "sleeve.py",
                "assist.py",
                "scale_guard.py",
                "trim.py",
                "stabilized.py",
                "outline.py",
                "reserved.py",
            )
        },
        cases=[specification(s, i) for s in GROUPS for i in range(10)],
    )
    path = OUT / "reserved_plan.json"
    if path.exists():
        assert read(path) == data
    else:
        save(path, data)
    return digest(path)


def run():
    import trial, torch, heldout, advanced
    from stabilized import Gated

    trial.check()
    tag, scene, idx, off, group, mode, roads = sys.argv[1:]
    i = int(idx)
    assert off == "0" and roads == "0" and mode == "normal" and group == "reserved_" + tag
    assert tag in ("trim2", "steady1", "depth1")
    spec = specification(scene, i)
    route = {
        k: spec[k]
        for k in ("seed", "delay_ms", "lag_ms", "road", "offset", "yaw", "curve_start", "curvature")
    }
    plan_sha = plan()
    engine = trial.ex.closed
    physical = trial.ex.physical
    kit = physical.kit

    def configure(label):
        assert label == scene
        shift = tuple(np.array(spec["tip"]) - kit.CLAMP - 0.75 * kit.direction(spec["down"], spec["side"]))
        return physical.Scene(
            label,
            spec["down"],
            spec["side"],
            shift=shift,
            camera="fitted",
            camera_shift=spec["camera_shift"],
            mass=spec["mass"],
        )

    def road(j, lag):
        assert j == i and lag == spec["lag_ms"]
        return route.copy()

    orig = trial.identity

    def mark(*args):
        d = orig(*args)
        d.update(plan_sha=plan_sha, held_parameters=spec)
        d["code"]["reserved.py"] = digest(HERE / "reserved.py")
        d["code"]["heldout.py"] = digest(SRC / "heldout.py")
        if tag == "trim2":
            for n in ("trim.py", "stabilized.py", "outline.py"):
                d["code"][n] = digest(HERE / n)
            d.update(clipped_width=True, signed_trim=True, lift_hysteresis=True)
        return d

    with TemporaryDirectory() as build, torch.inference_mode(), ExitStack() as stack:
        stack.enter_context(patch.object(heldout, "specification", road))
        stack.enter_context(heldout.roads(physical, i, spec["lag_ms"]))
        stack.enter_context(patch.object(physical, "scene", configure))
        stack.enter_context(patch.object(trial, "identity", mark))
        pipe = engine.load(B)
        advance = engine.rig.baseline.replay.native_filter(build)
        if tag == "depth1":
            trial.ex.run_closed(pipe, advance, tag, scene, i, 0, OUT / group)
            d = mark(tag, scene, i, 0, group, mode, 0)
            save(OUT / group / scene / tag / "offset_+0" / f"long_{i:02d}" / "experiment.json", d)
            return
        if tag == "trim2":
            stack.enter_context(patch.object(advanced, "weight", lambda _: OUT / "models/trim1"))
            stack.enter_context(patch.object(advanced, "Auxiliary", Gated))
        stack.enter_context(advanced.context(tag))
        trial.run(pipe, advance, tag, scene, i, 0, group, mode, 0)


if __name__ == "__main__":
    if sys.argv[1:] == ["--plan"]:
        print(plan())
    else:
        run()
