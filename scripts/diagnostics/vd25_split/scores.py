"""Score all trials, including failed and truncated runs. Never import a robot transport."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "outputs/vd25_split_20261222"
S = ROOT / "outputs/vd24_board/r5s_20261222"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vd24_r5s"))
import metrics as m
import gait_evidence as evidence


def peak_low(d, pair=(1, 2), threshold=10, until=9.37):
    # A truncated trial can have exactly one sample. Avoid comparing None with a float.
    t = d["t"]
    low = (d["relative"][:, list(pair)].max(axis=1) <= threshold) & (t >= 2.4) & (t <= until)
    values = [(t[j] - t[i], t[i], t[j]) for i, j in evidence.intervals(low)]
    return max(values, default=(0.0, None, None))


def read(p):
    return json.loads(p.read_text())


def rows(folder):
    group = folder.name
    if group.startswith("fixed"):
        dest = folder.parent
        with patch.object(m, "WORK", dest), patch.object(evidence, "peak_low", peak_low):
            records = []
            for p in sorted(folder.glob("*/replay/*.npz")):
                d = m.simulation(p)
                info = read(p.with_suffix(".json"))
                assert info["count"] == len(d["t"])
                assert info["peak_yaw_difference"] < 1e-10 and info["exogenous_images"]
                records.append(
                    dict(
                        series=group,
                        variant=p.parts[-3],
                        delay_ms=info["delay_ms"],
                        mu=info["mu"],
                        count=info["count"],
                        reason=info["reason"],
                        done=info["count"] == 468 and not info["contacts"],
                        finished=info["count"] == 468,
                        contact=info["contacts"] > 0,
                        gap_min=info["gap_mm"],
                        distance=d["base"][-1, 0] - d["base"][0, 0],
                        **m.low(d),
                        **m.measures(d),
                    )
                )
            return records
    results = []
    with patch.object(m, "WORK", folder.parent), patch.object(evidence, "peak_low", peak_low):
        for p in sorted(folder.glob("*/*/*/long_*")):
            if (p / "experiment.json").exists():
                r = m.closed(p, group)
                e = read(p / "experiment.json")
                assert e["experiment"] == r["variant"] and e["simulation_only"]
                r["actor_hash"] = e["actor"]
                if r.get("finished"):
                    info = read(p / "summary.json")
                    r.update(peak_qd=info["walk_qd"], stopped_pitch=info["pitch_brake_pp"])
                results.append(r)
    return results


def main():
    records = []
    for name in sys.argv[1:]:
        rec = rows(WORK / name)
        if not rec:
            print(name, "no completed results")
            continue
        records.extend(rec)
        fixed = name.startswith("fixed")
        m.table(WORK / (name + ".csv"), rec)
        dims = ("variant",) if fixed else ("variant", "model", "group")
        groups = m.aggregate(rec, dims)
        if fixed:
            for g in groups:
                g["distance"] = m.median([r for r in rec if r["variant"] == g["variant"]], "distance")
        m.table(WORK / (name + "_groups.csv"), groups)
        cols = (
            ("min_gap", "low10", "distance", "peak_request_rad")
            if fixed
            else (
                "min_gap",
                "low10",
                "long_low",
                "p95_mm",
                "body_p95_mm",
                "speed_mps",
                "rim_median_mm",
                "peak_request_rad",
                "longest_support_s",
                "slip_mm_per_m",
            )
        )
        print(name, *cols)
        for g in groups:
            print(
                *(g[k] for k in dims),
                str(g["done"]) + "/" + str(g["n"]),
                *[round(g[k], 3) if g.get(k) is not None else "-" for k in cols],
            )
        print(
            "stops",
            [(r["variant"], r.get("case"), r.get("stop"), r.get("trip")) for r in rec if not r["done"]][
                :16
            ],
        )


if __name__ == "__main__":
    main()
