"""Spawn independent processes for the finite offline test matrix."""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from paths import HERE, OUT, SRC, BASE, B, digest, read
from matrix import jobs as previous_jobs

FAULTS = (
    "missing_static",
    "moving_static",
    "arm_unsteady",
    "old_static",
    "verification_depth",
    "missing_moving",
    "misaligned",
    "camera_reset",
)


def cases(tag, suite):
    if suite == "refine":
        assert tag == "trim2"
        for i in range(10):
            for scene in ("end", "recent", "longer"):
                for name in ("normal", "defocus", "combined"):
                    yield tag, scene, i, 0, "refine_" + name + "_" + tag, name, 0
        return
    if suite == "transfer":
        assert tag == "trim2"
        for i in range(10):
            for scene in ("end", "recent", "longer"):
                for name in ("pattern", "permuted", "defocus", "combined"):
                    yield tag, scene, i, 0, "transfer_" + name + "_" + tag, name, 0
        return
    if suite in ("view15", "view30"):
        from reserved import GROUPS

        assert tag == "trim2"
        for i in range(10):
            for scene in (*GROUPS, "shorter", "end", "recent"):
                yield tag, scene, i, 0, "framing_" + suite[4:] + "_" + tag, "normal", (
                    2 if scene == "recent" else 0
                )
        return
    if suite == "edges":
        assert tag == "trim2"
        for i in range(10):
            for scene in ("mid_up", "longer"):
                for mode in ("interrupted", "noisy", "minus10", "plus10"):
                    yield tag, scene, i, 0, "edge_" + mode + "_" + tag, mode, 0
        return
    if suite == "reserved":
        from reserved import GROUPS

        assert tag in ("depth1", "steady1", "trim2")
        for scene in GROUPS:
            for i in range(10):
                yield tag, scene, i, 0, "reserved_" + tag, "normal", 0
        return
    if suite == "lower":
        for i in range(10):
            yield tag, "longer", i, 0, "pair_" + tag, "normal", 0
        return
    if suite == "upper":
        for i in range(10):
            yield tag, "mid_up", i, 0, "geometry_" + tag, "normal", 0
        return
    if suite in ("critical", "pair", "extended"):
        for job in cases(tag, "primary"):
            if suite == "critical" and job[1:4] not in (("heavier", 4, 0), ("recent", 2, 0)):
                continue
            if suite == "pair" and job[-1]:
                continue
            if suite == "extended" and not job[-1]:
                continue
            yield job
        return
    if suite == "small":
        for i in (0, 4, 9):
            for scene in ("end", "recent", "longer", "shorter"):
                yield tag, scene, i, 0, "try_" + tag, "normal", 0
    elif suite == "primary":
        for s in ("quick", "extended"):
            for group, roads, args in previous_jobs(tag, s):
                _, scene, i, *off = args[0].split(",")
                yield tag, scene, int(i), int(off[0]) if off else 0, group, "normal", roads
    elif suite in ("heldout", "duration"):
        for group, roads, args in previous_jobs(tag, suite):
            _, scene, i = args[0].split(",")
            yield tag, scene, int(i), 0, group, "normal", roads
    elif suite == "faults":
        for f in FAULTS:
            yield tag, "end", 0, 0, "fault_" + f + "_" + tag, "fault_" + f, 0
    elif suite in ("rim", "hard"):
        modes = (
            ("missing", "interrupted", "stale", "noisy")
            if suite == "rim"
            else ("near", "far", "holes", "shift", "cut", "old_encoder")
        )
        for i in range(10):
            for mode in modes:
                yield tag, "end", i, 0, "rim_" + mode + "_" + tag, mode, 0
    elif suite == "bias":
        for i in range(10):
            for scene in ("longer", "shift_down"):
                yield tag, scene, i, 0, "bias_" + scene + "_" + tag, "near", 0
    elif suite == "geometry":
        for i in range(10):
            for scene in ("shift_down", "mid_down", "mid_up"):
                yield tag, scene, i, 0, "geometry_" + tag, "normal", 0
    elif suite == "basic":
        for i in range(10):
            for scene in ("end", "recent"):
                yield tag, scene, i, 0, "pair_" + tag, "normal", 0
    else:
        raise ValueError(suite)


def folder(job):
    tag, scene, i, off, group, mode, roads = job
    return OUT / group / scene / tag / f"offset_{off:+d}" / f"long_{i:02d}"


def complete(job):
    tag, scene, i, off, group, mode, roads = job
    p = folder(job)
    f = p / "experiment.json"
    if not f.exists():
        return False
    d = read(f)
    assert (
        d["experiment"],
        d["scene"],
        d["index"],
        d["offset_mm"],
        d["group"],
        d["auxiliary"],
        int(d["new_roads"]),
    ) == job
    assert d["simulation_only"] and d["live_entry_available"] is False
    if tag == "outline1":
        assert (
            d["weights"] == "steady1"
            and d["clipped_width"]
            and d["actor"] == digest(OUT / "models/steady1/policy.pt")
        )
    elif tag == "trim2":
        assert d["signed_trim"] and d["clipped_width"] and d["lift_hysteresis"]
        assert d["weights"] == "trim1" and d["actor"] == digest(OUT / "models/trim1/policy.pt")
    elif tag.startswith("steady") or tag in ("hold1", "trim1"):
        if tag == "trim1":
            assert d["signed_trim"] and d["clipped_width"]
        assert tag == d["weights"] and d["actor"] == digest(OUT / "models" / tag / "policy.pt")
    else:
        assert d["actor"] == digest(BASE / "models/depth1/policy.pt")
    assert d.get("check_width", False) == (tag not in ("arc3", "arc6", "hold1", "depth1"))
    if group.startswith("reserved_"):
        from reserved import specification

        assert d["held_parameters"] == specification(scene, i) and d["plan_sha"] == digest(
            OUT / "reserved_plan.json"
        )
    if group.startswith(("transfer_", "refine_")):
        assert d["optics"] == digest(OUT / "optics/meta.json")
        applied = read(p / "transfer.json")
        assert len(applied) >= 10 and len(applied) == len({r["seq"] for r in applied})
        assert all(r["removed"] <= r["candidates"] for r in applied)
        assert all((r["sigma"] > 0) == (mode in ("defocus", "combined")) for r in applied)
        assert any(r["removed"] > 0 for r in applied) == (mode not in ("normal", "defocus"))
        if group.startswith("refine_"):
            assert all(r["decision"] for r in applied)
    if group.startswith("edge_"):
        assert d["range_offset"] == {"minus10": -0.010, "plus10": 0.010}.get(mode)
        assert d["code"]["edges.py"] == digest(HERE / "edges.py")
    if group.startswith("framing_"):
        proof = read(p / "mount_check.json")
        assert proof["offset_deg"] == d["extra_pitch"] == int(group.split("_")[1]) / 10.0
        assert proof["new_sha"] == digest(p / "scene.json") and proof["same_fixture"]
        assert proof["old_sha"] == digest(OUT / proof["pair"] / "scene.json")
    for name, saved in d["code"].items():
        path = next(parent / name for parent in (HERE, SRC, B) if (parent / name).exists())
        assert digest(path) == saved, (p, name, "source changed, use new experiment directory")
    assert ((p / "rim.json").exists() == (tag != "hold1")) and (p / "registration.json").exists()
    assert (p / "summary.json").exists() or (mode.startswith("fault_") and (p / "error.txt").exists())
    return True


def launch(job):
    if complete(job):
        return "reused"
    key = "_".join(map(str, job))
    env = dict(
        os.environ,
        MUJOCO_GL="egl",
        R5S_NEW_ROADS=str(job[-1]),
        PYTHONDONTWRITEBYTECODE="1",
        LP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    script = {
        "trim2": "stabilized",
        "trim1": "trim",
        "outline1": "outline",
        "hold1": "blind",
        "arc3": "trial",
        "arc6": "trial",
    }.get(job[0], "advanced")
    if job[4].startswith("reserved_"):
        script = "reserved"
    if job[4].startswith("edge_"):
        script = "edges"
    if job[4].startswith("framing_"):
        script = "framing"
    if job[4].startswith("transfer_"):
        script = "transfer"
    if job[4].startswith("refine_"):
        script = "refine"
    log = OUT / "logs" / (key + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as f:
        ret = subprocess.run(
            [
                sys.executable,
                "-u",
                str(HERE / (script + ".py")),
                *map(str, job),
            ],
            env=env,
            cwd=HERE.parents[2],
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    if ret.returncode or not complete(job):
        print("FAILED", log, log.read_text()[-600:], flush=True)
        return "failed"
    print("ok", key, flush=True)
    return "done"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "tag",
        choices=[
            "depth1",
            "arc3",
            "arc6",
            "scale3",
            "scale6",
            "steady1",
            "hold1",
            "outline1",
            "trim1",
            "trim2",
        ],
    )
    p.add_argument("suites", nargs="+")
    p.add_argument("-j", type=int, default=5)
    a = p.parse_args()
    if a.tag == "depth1" and a.suites != ["reserved"]:
        p.error("depth1 only runs the new reserved suite")
    jobs = list(dict.fromkeys(job for suite in a.suites for job in cases(a.tag, suite)))
    print("jobs", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=a.j) as executor:
        counts = Counter(executor.map(launch, jobs))
    print(counts)
    assert not counts["failed"]
