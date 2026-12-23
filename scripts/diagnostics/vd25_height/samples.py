"""Export every scored sample. The 25 Hz preview never enters these tables."""

from collections import defaultdict
import csv
import numpy as np
from paths import OUT, digest, read, table
from measure import trajectory, m
from evidence import src


def values(r):
    p = src(r)
    t, v, _, signals = trajectory(p)
    use = (t >= 2.4) & (t < min(r["stop_time"], r["horizon"]) - 0.01)
    h = signals["gap"][use] * 1.0e3
    x, y = signals["tip"][use, :2].T
    road = p / "ground.npy"
    if not road.is_file():
        road = m.OUT / "arm_observation/closed/plus" / p.name / "ground.npy"
    assert digest(road) == r["road_key"]
    lat = (y - np.interp(x, *np.load(road).T)) * 1000.0
    assert len(lat) == r["frames"]
    times = t[use]
    np.testing.assert_allclose(times, np.arange(len(lat)) * 0.01 + 2.4, rtol=0, atol=1.0e-7)
    return zip(np.rint(times * 1000.0).astype(int).tolist(), h.tolist(), lat.tolist(), v[use].tolist())


def build(data):
    groups = defaultdict(list)
    for r in data["rows"]:
        groups[r["suite"], r["variant"]].append(r)
    inventory = []
    for (suite, tag), rows in groups.items():
        parent = OUT / "raw_samples" / suite
        parent.mkdir(exist_ok=True, parents=True)
        dest = parent / (tag + ".csv")
        key = lambda r: (r["subset"], r["seed"])
        assert len({key(r) for r in rows}) == len(rows)
        # Python's shortest round-trip representation preserves threshold
        # membership and avoids false precision near the 35 / 55 mm limits.
        tmp = dest.with_suffix(".part")
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["subset", "seed", "t_ms", "rim_mm", "signed_lateral_mm", "tangent_m_s"])
            for r in rows:
                writer.writerows((r["subset"], r["seed"], *obs) for obs in values(r))
        tmp.replace(dest)
        inventory.append(
            dict(
                suite=suite,
                variant=tag,
                file=str(dest.relative_to(OUT)),
                trials=len(rows),
                samples=sum(r["frames"] for r in rows),
                bytes=dest.stat().st_size,
                sha256=digest(dest),
            )
        )
        print(suite, tag, inventory[-1]["samples"], flush=True)
    table(OUT / "samples.csv", inventory)


if __name__ == "__main__":
    build(read(OUT / "results.json"))
