"""Paths for an isolated VD25 simulation. Do not modify VD24, trim2 or their artifacts."""
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("vd25_height")))
from paths import ROOT, B, OUT as BASE, HERE as HEIGHT, SRC, save, digest, read, table

OUT = ROOT / "outputs/vd25_start_20261223"
TRIALS = Path(os.environ.get("VD25_TRIALS", str(OUT / "trials"))).resolve()
POLICY = BASE / "models/trim1"
EXPECTED = "dbdf49030fc82e0641d2e51a18296b05f5ec5f588ebc5d4acd344596d41fad2e"


def folder(job, base=TRIALS):
    tag, scene, i, off, group, mode, roads = job
    return base / group / scene / tag / f"offset_{off:+d}" / f"long_{i:02d}"


def other(job, tag):
    src, scene, i, off, group, mode, roads = job
    assert group.endswith("_" + src)
    return tag, scene, i, off, group[:-len(src)] + tag, mode, roads


def jobs(tag, suite):
    from campaign import cases
    if suite=="legdelay":
        from delay_probe import delay_jobs
        yield from delay_jobs(tag)
    elif suite in ("fresh","front"):
        from validation import extra_jobs
        yield from extra_jobs(tag, suite)
    elif suite == "pilot":
        for i in (0, 2, 4, 6, 8):
            for s in ("end", "recent", "longer"):
                yield tag, s, i, 0, "pair_" + tag, "normal", 0
    else:
        for job in cases("trim2", suite):
            yield other(job, tag)
