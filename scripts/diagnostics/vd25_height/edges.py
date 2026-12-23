"""Auxiliary-only stress at fixture extremes, without changing the frozen actor.
Both measured signals and map-free trial guards are the same as trim2. 
"""

import sys
import runpy
from unittest.mock import patch
from paths import HERE, digest
import trial
import assist

OFFSETS = {"minus10": -0.010, "plus10": 0.010}


def perturb(mode, seq, z, im, meta):
    if mode in OFFSETS:
        return z + OFFSETS[mode], im, meta
    return original(mode, seq, z, im, meta)


if __name__ == "__main__":
    original = assist.perturb
    base = trial.identity

    def identity(*args):
        d = base(*args)
        d["code"]["edges.py"] = digest(HERE / "edges.py")
        d["range_offset"] = OFFSETS.get(d["auxiliary"])
        return d

    assert sys.argv[1] == "trim2" and sys.argv[5].startswith("edge_")
    with patch.object(assist, "perturb", perturb), patch.object(trial, "identity", identity):
        runpy.run_path(str(HERE / "stabilized.py"), run_name="__main__")
