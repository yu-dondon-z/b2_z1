"""Build the isolated VD24 R5S offline candidate from the pinned R5R bundle."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import tempfile

from package_vd24_r5k import copy, digest, manifest, require, verify

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "deployment/vd24/r5s"
BASE = ROOT / "releases/vd24_pc4_20261222_r5r"
RELEASE = "vd24_pc4_20261222_r5s"
BASE_MANIFEST = "945a93f485c26543ad0521196bddc57555c144e34ea74b9bd864a255e3741fb9"
CHANGED = {
    "README.md",
    "profile.json",
    "run_real.py",
    "visual.sh",
    "stationary.sh",
    "tests/test_r5k_gait.py",
    "vd24_capture.py",
    "vd24_gait_control.py",
    "vd24_board.py",
    "live_control.py",
    "live_vision.py",
}
ADDED = (
    "vd24_registration.py",
    "vd24_mount.py",
    "vd24_mount_guard.py",
    "vd24_tool_audit.py",
    "check_installation.py",
    "tests/test_r5s_installation.py",
)


@contextmanager
def staged(parent):
    base = manifest(BASE, BASE_MANIFEST)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        path = Path(tmp) / RELEASE
        for name, expected in base.items():
            copy(BASE / name, path / name, expected)
        subprocess.run(
            ["patch", "--batch", "--fuzz=0", "-p1", "-i", str(SOURCE / "integration.patch")],
            check=True,
            cwd=path,
            stdout=subprocess.DEVNULL,
        )
        for name in ("README.md", *ADDED):
            copy(SOURCE / Path(name).name, path / name)
        profile = json.loads((path / "profile.json").read_text())
        baseline = json.loads((BASE / "profile.json").read_text())
        require(
            profile
            == dict(baseline, release=RELEASE, live_entry_available=False, r5s_offline_adapter=True),
            "runtime configuration changed",
        )
        require(
            profile["motion_enabled"] is False and profile["hardware_qualified"] is False,
            "qualification",
        )
        for p in [path, *path.rglob("*")]:
            if p.is_dir():
                p.chmod(0o755)
        hashes = {
            p.relative_to(path).as_posix(): digest(p) for p in sorted(path.rglob("*")) if p.is_file()
        }
        changed = {k for k, h in base.items() if h != hashes.get(k)}
        require(changed == CHANGED, changed)
        require(set(hashes) - set(base) == set(ADDED), "unexpected release additions")
        listing = path / "sha256.json"
        listing.write_text(json.dumps(hashes, sort_keys=True, indent=2) + "\n")
        listing.chmod(0o644)
        verify(path, hashes)
        for name in ("visual.sh", "check_offline.sh", "stationary.sh"):
            subprocess.run(["bash", "-n", str(path / name)], check=True)
        yield path, hashes


def build(dest):
    dest.mkdir(parents=True, exist_ok=True)
    with staged(dest) as (stage, files):
        folder = dest / RELEASE
        if folder.exists():
            verify(folder, files)
            require(
                digest(folder / "sha256.json") == digest(stage / "sha256.json"), "use a fresh --dest"
            )
        archive = dest / (RELEASE + ".tar.gz")
        artifact = stage.parent / archive.name
        subprocess.run(
            [
                "tar",
                "--sort=name",
                "--mtime=@0",
                "--owner=0",
                "--group=0",
                "--numeric-owner",
                "-czf",
                str(artifact),
                RELEASE,
            ],
            cwd=stage.parent,
            check=True,
        )
        value = digest(artifact)
        check = dest / (archive.name + ".sha256")
        line = value + "  " + archive.name + "\n"
        require(not archive.exists() or digest(archive) == value, "archive exists, use a fresh --dest")
        require(not check.exists() or check.read_text() == line, "sidecar differs, use a fresh --dest")
        if not folder.exists():
            stage.rename(folder)
        if not archive.exists():
            artifact.chmod(0o644)
            artifact.rename(archive)
        if not check.exists():
            check.write_text(line)
            check.chmod(0o644)
        print(
            json.dumps(
                dict(
                    release=RELEASE,
                    archive=str(archive),
                    sha256=value,
                    entries=len(files),
                    manifest=digest(folder / "sha256.json"),
                    actor=files["policy.pt"],
                    changed=sorted(CHANGED),
                    added=sorted(set(files) - set(manifest(BASE, BASE_MANIFEST))),
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=ROOT / "outputs/vd24_board/r5s_20261222/offline")
    build(parser.parse_args().dest.resolve())
