"""Build the isolated VD24 R5k deployment from two pinned, local manifests."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "deployment/vd24/r5k"
BASE = ROOT / "releases/vd24_pc4_20261218_r5j"
NOTES = ROOT / "releases/vd24_pc4_20261220_r5j_holder_notes"
RELEASE = "vd24_pc4_20261221_r5k"
BASE_MANIFEST = "fad1f6acf53bb7d6d274832b6182759004f12149bd8f2d6ab9716dc3a34c37d5"
NOTES_MANIFEST = "302e60293a22f70159511d3aaac436f434ef008b49c0f70fc861b75ce0ecf45e"
CHANGED = {"README.md", "profile.json", "run_real.py", "visual.sh"}
ADDED = (
    "vd24_step_guard.py",
    "vd24_gait_control.py",
    "tests/test_r5k_gait.py",
    "tests/replay_gait_incident.py",
    "docs/GAIT_CHECKS.md",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def manifest(folder, expected):
    source = folder / "sha256.json"
    require(digest(source) == expected, folder)
    return json.loads(source.read_text())


def copy(source, target, expected=None):
    require(not source.is_symlink() and source.is_file(), source)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    if expected is not None:
        require(digest(target) == expected, source)


def verify(folder, known):
    files = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    require(not any(p.is_symlink() for p in folder.rglob("*")), "symlink in staged copy")
    require(files == set(known) | {"sha256.json"}, "unexpected file set")
    require(json.loads((folder / "sha256.json").read_text()) == known, "manifest changed")
    for k, value in known.items():
        require(digest(folder / k) == value, k)


@contextmanager
def staged(parent):
    base = manifest(BASE, BASE_MANIFEST)
    notes = manifest(NOTES, NOTES_MANIFEST)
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
        docs = {name: value for name, value in notes.items() if name.startswith("docs/")}
        require(len(docs) == 9, "missing field notes")
        for name, expected in docs.items():
            copy(NOTES / name, path / name, expected)
        profile = json.loads((path / "profile.json").read_text())
        baseline = json.loads((BASE / "profile.json").read_text())
        require(profile == dict(baseline, release=RELEASE), "runtime configuration changed")
        require(
            profile["motion_enabled"] is False and profile["hardware_qualified"] is False, "qualification"
        )
        for p in [path, *path.rglob("*")]:
            if p.is_dir():
                p.chmod(0o755)
        hashes = {p.relative_to(path).as_posix(): digest(p) for p in sorted(path.rglob("*")) if p.is_file()}
        changed = {k for k, h in base.items() if h != hashes.get(k)}
        require(changed == CHANGED, changed)
        require(set(hashes) - set(base) == set(docs) | set(ADDED), "unexpected release additions")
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
            require(digest(folder / "sha256.json") == digest(stage / "sha256.json"), "use a fresh --dest")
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
    parser.add_argument("--dest", type=Path, default=ROOT / "releases")
    build(parser.parse_args().dest.resolve())
