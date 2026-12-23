"""Recompute metrics from review CSVs alone using only the Python standard library."""

import csv
import hashlib
import json
from collections import Counter
from itertools import groupby
from math import isfinite
from pathlib import Path
from statistics import median, pstdev
import sys


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def equal(a, b):
    assert abs(float(a) - float(b)) < 1.0e-8, (a, b)


def verify(folder):
    refs = {
        (r["suite"], r["variant"], r["subset"], int(r["seed"])): r for r in rows(folder / "results.csv")
    }
    seen = set()
    samples = 0
    accepted = Counter()
    combined = Counter()
    primary = []
    counts = Counter()
    index = list(rows(folder / "samples.csv"))
    for file in index:
        p = (folder / file["file"]).resolve()
        assert folder.resolve() in p.parents
        assert hashlib.sha256(p.read_bytes()).hexdigest() == file["sha256"]
        trials = total = 0
        suite, model = file["suite"], file["variant"]
        with p.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            assert next(reader) == ["subset", "seed", "t_ms", "rim_mm", "signed_lateral_mm", "tangent_m_s"]
            for (group, seed), sub in groupby(reader, key=lambda x: (x[0], int(x[1]))):
                key = (suite, model, group, seed)
                assert key not in seen
                seen.add(key)
                r = refs[key]
                ticks = 0
                hits = joint = steady = 0
                sustained = []
                low = high = 0
                for _, _, time, z, y, v in sub:
                    t = int(time)
                    assert t == 2400 + ticks * 10
                    h = float(z)
                    d = abs(float(y))
                    speed = float(v)
                    assert all(isfinite(x) for x in (h, d, speed))
                    ok = 35 <= h <= 55
                    hits += ok
                    low += h < 35
                    high += h > 55
                    joint += ok and d <= 20 and abs(speed - 0.2) <= 0.05
                    if t >= 8000:
                        steady += ok
                        sustained.append(h)
                    ticks += 1
                assert ticks == int(r["frames"]) and ticks == hits + low + high
                assert hits == int(r["height_hits"]) == int(r["z10"])
                assert joint == int(r["joint_hits"])
                assert low == int(r["low"]) and high == int(r["high"])
                equal(100 * hits / ticks, r["height_45_10_pct"])
                equal(100 * joint / ticks, r["simultaneous_pct"])
                if len(sustained) > 50:
                    equal(100 * steady / len(sustained), r["steady_height_pct"])
                    equal(pstdev(sustained), r["steady_std"])
                elif r["steady_std"]:
                    raise AssertionError(key)
                total += ticks
                trials += 1
                if suite == "primary":
                    counts[model] += ticks
                    accepted[model] += hits
                    combined[model] += joint
                    if model == "trim2" and r["done"] == "True":
                        primary.append(100 * hits / ticks)
        assert total == int(file["samples"]) and trials == int(file["trials"])
        samples += total
    assert set(refs) == seen
    a = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    for tag, n in counts.items():
        d = a["studies"]["primary"][tag]["all"]
        assert n == d["frames"]
        equal(100 * accepted[tag] / n, d["pooled_h"])
        equal(100 * combined[tag] / n, d["pooled_joint"])
    final = a["studies"]["primary"]["trim2"]["all"]
    equal(median(primary), final["height_45_10_pct"])
    assert sum(k >= 80 for k in primary) == final["completed80"] and len(primary) == final["done"]
    return dict(
        files=len(index),
        samples=samples,
        records=len(refs),
        main=final["frames"],
        median_height_pct=median(primary),
        pooled_height_pct=100 * accepted["trim2"] / counts["trim2"],
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python -O.")
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    print(json.dumps(verify(root), indent=2))
