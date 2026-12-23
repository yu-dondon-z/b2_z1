"""Offline evaluation runner. Drivers are separate processes and never own a device."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse, sys, os, json, subprocess
from shutil import copyfile
from hashlib import sha256

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[2] / "outputs/vd25_split_20261222"
S = WORK.parent / "vd24_board/r5s_20261222"


def jobs(tag, suite):
    if suite == "rim":
        for i in range(10):
            for fault in ("missing", "stale", "noisy", "interrupted"):
                yield f"rim_{fault}_{tag}", 0, [f"{tag},end,{i}"]
    if suite == "duration":
        for i in range(10):
            yield f"duration_120_{tag}", 0, [f"{tag},recent,{i}"]
    if suite == "heldout":
        for i in range(10):
            for lag in (80, 120, 160):
                yield f"heldout_{lag}_{tag}", 0, [f"{tag},recent,{i}"]
    if suite == "factorial":
        for i in range(10):
            for suffix in ("", "_off", "_noline", "_neither"):
                yield "pair_" + tag, 0, [f"{tag}{suffix},end,{i}"]
    if suite in ("quick", "pair", "all", "off", "stress", "regular"):
        for i in range(10):
            if suite in ("quick", "pair", "all", "regular"):
                yield "pair_" + tag, 0, [f"{tag},end,{i}"]
            if suite in ("pair", "all", "off"):
                yield "pair_" + tag, 0, [f"{tag}_off,end,{i}"]
            if suite in ("quick", "all", "stress"):
                yield "pair_" + tag, 0, [f"{tag},longer,{i}"]
    if suite in ("all", "extended"):
        for scene, mm in [
            ("recent", 0),
            ("shorter", 0),
            ("heavier", 0),
            ("lighter", 0),
            ("end", -90),
            ("end", 90),
        ]:
            for i in range(10):
                yield "pair_" + tag, 0, [f"{tag},{scene},{i},{mm}"]
        for i in range(10):
            for group, num in (("unseen_", 1), ("challenge_", 2)):
                yield group + tag, num, [f"{tag},recent,{i}"]
    if suite in ("fixed", "all"):
        dest = WORK / "fixed_eval"
        dest.mkdir(exist_ok=True)
        original = S / "archive/packets.json"
        packet = dest / "packets.json"
        if packet.is_file():
            assert packet.read_bytes() == original.read_bytes()
        else:
            copyfile(original, packet)
        for ms in [0, 4, 8, 12, 16]:
            yield "fixed_eval", 0, [f"{tag},{ms},{mu}" for mu in (0.45, 0.7, 1.0)]
    if suite in ("all", "faults"):
        for arg in [
            "missing_static",
            "moving_static",
            "arm_unsteady",
            "old_static",
            "verification_depth",
            "missing_moving",
            "misaligned",
            "camera_reset",
        ]:
            yield "faults", 0, [tag, arg]


def ready(group, args):
    if group == "faults":
        return (WORK / group / args[0] / args[1] / "check.json").is_file()
    if group == "fixed_eval":
        for text in args:
            tag, delay, mu = text.split(",")
            p = (
                WORK
                / group
                / tag
                / "replay"
                / f"packets_{int(delay):02d}_{int(round(float(mu)*100)):03d}_1.json"
            )
            if not p.is_file() or not json.loads(p.read_text()).get("exogenous_images"):
                return False
        return True
    tag, scene, i, *mm = args[0].split(",")
    p = WORK / group / scene / tag / f"offset_{int(mm[0]) if mm else 0:+d}" / f"long_{int(i):02d}"
    done = p / "experiment.json"
    if not done.exists():
        return False
    actual = sha256((WORK / "models" / tag / "policy.pt").read_bytes()).hexdigest()
    assert actual == json.loads(done.read_text())["actor"]
    return True


def launch(job):
    group, mode, args = job
    if ready(group, args):
        return "exists"
    cmd = [sys.executable, "-u"]
    if group == "faults":
        cmd += [str(HERE / "fault_checks.py")] + args
    else:
        cmd += [str(HERE / "experiment.py"), group] + args
    env = dict(
        os.environ,
        R5S_BUNDLE=str(S / "offline/vd24_pc4_20261222_r5s"),
        R5S_CONTACTS="1",
        R5S_NEW_ROADS=str(mode),
        MUJOCO_GL="egl",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        LP_NUM_THREADS="2",
        PYTHONDONTWRITEBYTECODE="1",
    )
    key = group + "_" + ("_".join(args) if group == "faults" else args[0])
    log = WORK / "logs" / (key + ".log")
    with log.open("w") as f:
        ret = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=HERE.parents[2])
    if ret.returncode or not ready(group, args):
        print("ERROR", log, log.read_text()[-600:], flush=True)
        return "failed"
    print("done", key, flush=True)
    return "done"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument(
        "suite",
        choices=[
            "rim",
            "duration",
            "heldout",
            "factorial",
            "pair",
            "quick",
            "regular",
            "off",
            "stress",
            "extended",
            "fixed",
            "all",
            "faults",
        ],
    )
    p.add_argument("-j", type=int, default=4)
    a = p.parse_args()
    assert a.tag.isidentifier() and a.j > 0
    (WORK / "logs").mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=a.j) as pool:
        statuses = list(pool.map(launch, jobs(a.tag, a.suite)))
    print({k: statuses.count(k) for k in ("exists", "done", "failed")}, flush=True)
    if "failed" in statuses:
        raise SystemExit(1)
