"""Disjoint time windows for startup, sustained behavior and long runs."""

from collections import defaultdict
import numpy as np
from paths import OUT, save, table
from evidence import src, load_scores, label_for
from measure import trajectory


def periods(r):
    end = min(r["stop_time"], r["horizon"]) - 0.01
    t, speed, _, c = trajectory(src(r))
    h = c["gap"] * 1000.0
    working = (t >= 2.4) & (t < end)
    edges = [2.4, 8, 18] if r["horizon"] == 18 else [2.4, 8, 18, 25, 35, 50, 60]
    assert r["horizon"] == edges[-1] and working.sum() == r["tcp_samples"]
    seen = np.zeros_like(t, dtype=bool)
    for a, b in zip(edges, edges[1:]):
        use = working & (t >= a) & (t < b)
        if not use.any():
            continue
        assert not (use & seen).any()
        seen |= use
        H = h[use]
        within = abs(H - 45) <= 10
        yield dict(
            window=f"{a}-{b}",
            start=a,
            end_excl=min(b, end),
            samples=int(use.sum()),
            hits=int(within.sum()),
            low=int((H < 35).sum()),
            high=int((H > 55).sum()),
            height_pct=100.0 * within.mean(),
            median_mm=np.median(H),
            std_mm=H.std(),
            min_mm=H.min(),
            v_std=speed[use].std(),
        )
    assert np.array_equal(seen, working)


def main():
    records = []
    pooled = defaultdict(list)
    for study in ("primary", "duration", "reserved"):
        for tag in ("depth1", "steady1", "trim2"):
            for r in load_scores(tag, study):
                rows = list(periods(r))
                assert sum(x["hits"] for x in rows) == r["height_hits"]
                assert abs(r["first8_pct"] - rows[0]["height_pct"]) < 1.0e-8
                for row in rows:
                    entry = dict(
                        suite=study,
                        variant=tag,
                        group=label_for(r, study),
                        seed=r["seed"],
                        done=r["done"],
                        file=r["file"],
                        **row,
                    )
                    records.append(entry)
                    pooled[(study, tag, row["window"])].append(entry)
    groups = {}
    for (suite, tag, window), rows in pooled.items():
        complete = [r for r in rows if r["done"]]
        d = {
            k: float(np.median([r[k] for r in complete]))
            for k in ("height_pct", "std_mm", "median_mm", "min_mm", "v_std")
        }
        d.update({k: sum(r[k] for r in rows) for k in ("samples", "hits", "low", "high")})
        assert d["hits"] + d["low"] + d["high"] == d["samples"]
        d.update(complete=len(complete), total=len(rows), pooled_h=100.0 * d["hits"] / d["samples"])
        groups.setdefault(suite, {}).setdefault(tag, {})[window] = d
    save(OUT / "segments.json", groups)
    table(OUT / "segments.csv", records)
    for study, versions in groups.items():
        for tag, windows in versions.items():
            print(study, tag, [f"{v['height_pct']:.1f}" for v in windows.values()])


if __name__ == "__main__":
    main()
