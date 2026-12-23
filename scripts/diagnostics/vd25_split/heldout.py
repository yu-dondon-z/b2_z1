"""Frozen extra routes with unchanged camera pipeline and pure Z1 latency sweep.

This is applied only inside the isolated offline driver. The controller is never
given the road, the new delay or the pose. None of these seeds train the model.
"""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
import numpy as np
import json


def specification(i, lag):
    assert 0 <= i < 10 and lag in (80, 120, 160)
    rng = np.random.default_rng(41027 + i)
    return dict(
        seed=41940 + i,
        delay_ms=(12 * i + 4) % 20,
        lag_ms=lag,
        road=("straight", "right", "left", "right", "left")[i % 5],
        offset=round(float(rng.uniform(-0.055, 0.055)), 4),
        yaw=round(float(rng.uniform(-3.5, 3.5)), 3),
        curve_start=round(float(rng.uniform(-0.44, -0.21)), 3),
        curvature=round(float(rng.uniform(0.235, 0.38)), 3),
    )


@contextmanager
def roads(physical, i, lag, seconds=18.0):
    assert seconds in (18.0, 60.0)
    original = physical.rig.matrix
    fn = physical.sim.scenes.run
    spec = specification(i, lag)
    if seconds != 18.0:
        spec["duration_s"] = seconds
    run_case = physical.sim.scenes.rig.run_case

    def timed(pipe, advance, dest, job, save):
        name, case, opts, fault = job
        assert case.stop_s == 18.0 and case.seed == spec["seed"]
        return run_case(pipe, advance, dest, (name, replace(case, stop_s=seconds), opts, fault), save)

    def jobs():
        for name, case, cfg, fault in original():
            if name == f"clean_{i:02d}":
                # The reference stand and stationary preview use the original 120 ms.
                # Apply the new queue only in the post-handover Rig, never in Plant.
                new = replace(case, **{k: spec[k] for k in ("seed", "road", "delay_ms")})
                cfg = dict(cfg, **{k: spec[k] for k in ("offset", "yaw", "curve_start", "curvature")})
                yield name, new, cfg, fault
            else:
                yield name, case, cfg, fault

    def render(pipe, advance, dest, job, kind, save):
        name, case, opts, fault = job
        assert kind == "long" and case.seed == spec["seed"] and case.lag_ms == 120
        stations, _ = physical.vt.sim.vd22_tape_profile(opts["curvature"], case.seed)
        stations[:, 0] += opts["curve_start"] - 2.0
        if case.road == "right":
            stations[:, 1] *= -1.0
        if case.road == "straight":
            stations[:, 1] = 0.0
        folder = Path(dest) / f"long_{i:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "ground.npy", stations)
        (folder / "settings.json").write_text(json.dumps(spec, indent=2))
        with patch.object(physical.sim.scenes.rig, "run_case", timed):
            result = fn(pipe, advance, dest, job, kind, save)
        if (folder / "summary.json").is_file():
            assert json.loads((folder / "summary.json").read_text())["case"]["stop_s"] == seconds
            assert len(intervals) > 0 and set(intervals) == {lag}
            (folder / "latency.json").write_text(
                json.dumps(
                    dict(
                        preview_ms=120,
                        tracking_ms=lag,
                        command_count=len(intervals),
                        min_queue_ms=min(intervals),
                        max_queue_ms=max(intervals),
                    )
                )
            )
        return result

    original_issue = physical.vt.Rig.issue
    intervals = []

    def issue(machine, command):
        if not intervals:
            assert machine.tick == 0 and machine.arm_wait == 60
            # Retire surplus identical hold setpoints on a shorter delay.
            for _, q in machine.arm_ticks:
                np.testing.assert_allclose(q, machine.inputs[:6], rtol=0.0, atol=1.0e-6)
            machine.arm_wait = lag // 2
            while machine.arm_ticks and machine.arm_ticks[-1][0] >= machine.arm_wait:
                machine.arm_ticks.pop()
        result = original_issue(machine, command)
        intervals.append((machine.arm_ticks[-1][0] - machine.tick) * 2)
        return result

    with patch.object(physical.rig, "matrix", jobs), patch.object(
        physical.sim.scenes, "run", render
    ), patch.object(physical.vt.Rig, "issue", issue):
        yield
