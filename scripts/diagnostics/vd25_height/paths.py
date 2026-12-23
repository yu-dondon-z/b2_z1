"""Local offline-only experiment. Reuse the frozen VD25 and R5S test fixtures."""

import os
import sys
import json
import hashlib
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "outputs/vd25_split_20261222"
OUT = ROOT / "outputs/vd25_height_20261222"
S = ROOT / "outputs/vd24_board/r5s_20261222"
B = S / "offline/vd24_pc4_20261222_r5s"
SRC = HERE.with_name("vd25_split")
sys.path.insert(0, str(SRC))
sys.path.append(str(B))
os.environ["R5S_BUNDLE"] = str(B)
os.environ["R5S_CONTACTS"] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")


def read(path):
    return json.loads(path.read_text())


def encode(obj):
    if isinstance(obj, Path):
        return str(obj)
    return obj.tolist()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, default=encode, allow_nan=False, ensure_ascii=False, indent=1) + "\n")


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        wt = csv.DictWriter(f, fieldnames=keys)
        wt.writeheader()
        for row in rows:
            wt.writerow(
                {
                    k: (
                        json.dumps(v, ensure_ascii=False, default=encode)
                        if isinstance(v, (dict, list, tuple))
                        else v
                    )
                    for k, v in row.items()
                }
            )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
