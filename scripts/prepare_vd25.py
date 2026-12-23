"""Rebuild pinned offline simulation inputs from the VD25 checkout. No network or device calls."""

from hashlib import sha256
import json
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "resources/vd25"
FLAGS = ROOT / "outputs/vd24_board"
STORE = FLAGS / "r5s_20261222"
R = "vd24_pc4_20261222_r5r"
J = "vd24_pc4_20261218_r5j"
S = "vd24_pc4_20261222_r5s"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_file(path, expected):
    if path.is_symlink() or not path.is_file() or digest(path) != expected:
        raise ValueError("Mismatch in " + str(path))


def extract(archive, expected, dest):
    """Extract regular files under one pinned root. Never replace existing data."""
    archive = ASSETS / archive
    check_file(archive, expected)
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.is_symlink():
        raise ValueError(dest)
    with TemporaryDirectory(dir=dest.parent) as tmp, tarfile.open(archive) as tar:
        for member in tar:
            rel = Path(member.name)
            if not rel.parts or rel.parts[0] != dest.name or ".." in rel.parts:
                raise ValueError(rel)
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(rel)
            path = Path(tmp) / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, path.open("xb") as out:
                shutil.copyfileobj(src, out)
            path.chmod(member.mode & 0o777)
            if dest.exists():
                check_file(dest.parent / rel, digest(path))
        if not dest.exists():
            (Path(tmp) / dest.name).rename(dest)


def write_once(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        check_file(path, sha256(data).hexdigest())
    else:
        with path.open("xb") as f:
            f.write(data)


def main():
    if not __debug__:
        raise RuntimeError("Simulation checks require enabled assertions")
    for name, expected in json.loads((ASSETS / "inputs.json").read_text()).items():
        check_file(ROOT / name, expected)
    r = ROOT / "releases" / R
    j = ROOT / "releases" / J
    extract(R + ".tar.gz", "50b87c217e60b758cd1b670d1e3c01e89bb983d5118bd11b70df6504d46a0675", r)
    extract("r5j_harness.tar.gz", "8e29abdfd6efdb63c5e3293d4949868dbc2c3094b5cbd670ecc3218ddbcaefac", j)
    for name in ["rhanet.pth", "fixture/rear/latest_frame.json", "fixture/front/latest_frame.json"]:
        write_once(j / name, (r / name).read_bytes())
    # Resolve file references once per checkout. Scene objects are simulated assets.
    scene = FLAGS / "scene"
    extract("scene.tar.gz", "d020d3aa3ac679acf4f357f51f3eec161fc17e4ebb2f612fcb132797397d787f", scene)
    doc = ElementTree.parse(scene / "vd13_scene.xml")
    for item in doc.iter():
        if item.get("file"):
            item.set("file", str(scene / item.get("file")))
    write_once(FLAGS / "trace/vd13_scene.xml",
               ElementTree.tostring(doc.getroot(), encoding="utf-8", xml_declaration=True))

    # Restore the non-executable file modes used by the historical tar build
    # in an isolated directory. A Git checkout only retains the executable bit.
    with TemporaryDirectory(dir=FLAGS) as tmp:
        base = Path(tmp)
        (base / "releases").mkdir()
        (base / "releases" / R).symlink_to(r, target_is_directory=True)
        src = base / "deployment/vd24/r5s"
        shutil.copytree(ROOT / "deployment/vd24/r5s", src)
        for p in src.iterdir():
            p.chmod(0o600 if p.name == "integration.patch" else 0o664)
        for name in ("package_vd24_r5k.py", "package_vd24_r5s.py"):
            (base / "scripts").mkdir(exist_ok=True)
            shutil.copyfile(ROOT / "scripts" / name, base / "scripts" / name)
        raw = subprocess.check_output(
            [sys.executable, "-B", str(base / "scripts/package_vd24_r5s.py"),
             "--dest", str(STORE / "offline")], cwd=base)
    cfg = json.loads(raw)
    if (cfg["entries"] != 992 or cfg["release"] != S or
            cfg["manifest"] != "46f2d07edc7e4f70b249e75bb4214b97de70169600469cf98bc8001179f937d4" or
            cfg["sha256"] != "0185da233614006d390a5f258fa0e046356cfd99b3d2d83ee8a0b622601fb390"):
        raise ValueError("R5S archive differs from the training fixture")
    write_once(STORE / "package.json", raw)
    b = STORE / "offline" / S
    profile = json.loads((b / "profile.json").read_text())
    if any(profile[k] for k in ("motion_enabled", "live_entry_available", "hardware_qualified")):
        raise ValueError("Expected an offline-only adapter")
    os.environ["R5S_BUNDLE"] = str(b)
    # Older baseline evaluations keep their reference road outside the trial.
    # Rebuild the ten scoring paths without reading a workstation archive.
    import numpy as np
    sys.path.insert(0, str(ROOT / "scripts/diagnostics"))
    from vd1_mujoco_scene import vd22_tape_profile
    routes = FLAGS / "r5r/analysis_gemec5ff/arm_observation/closed/plus"
    for index in range(10):
        path, _ = vd22_tape_profile(0.22, 2564 + index)
        path[:, 0] += -0.30 - 2.0
        if index % 3 == 0:
            path[:, 1] = 0.0
        elif index % 3 == 2:
            path[:, 1] *= -1.0
        stream = io.BytesIO()
        np.save(stream, path, allow_pickle=False)
        write_once(routes / f"long_{index:02d}/ground.npy", stream.getvalue())
    sys.path.insert(0, str(ROOT / "scripts/diagnostics/vd25_split"))
    import batch
    batch.compile_cpp()
    from scores import m
    m.verify()
    print("VD25 simulation fixtures verified. R5S 992/992. Native trainer loaded. No robot I/O.")


if __name__ == "__main__":
    main()
