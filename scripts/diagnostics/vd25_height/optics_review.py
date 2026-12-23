"""Audit the additional pairs. Never pool optical stress cases into the main trials."""

from collections import Counter
import numpy as np
from paths import OUT, read, save, table
from evidence import load_scores, src, label_for, pair_stats
from measure import aggregate

ORDER = (
    "clean",
    "pattern",
    "permuted",
    "defocus",
    "combined",
    "refine_normal",
    "refine_defocus",
    "refine_combined",
)
SCENES = ("end", "recent", "longer")
TITLE = dict(
    clean="清晰基准",
    pattern="原形空洞",
    permuted="等量打乱",
    defocus="仅模糊",
    combined="模糊与空洞",
    refine_normal="局部亮度 · 清晰",
    refine_defocus="局部亮度 · 模糊",
    refine_combined="局部亮度 · 两者",
)


def check_clean(before, after):
    both = (src(before) / "qpos.npz").is_file()
    assert both == (src(after) / "qpos.npz").is_file() and both == (before["case"] in (0, 4, 9))
    for filename in ("contacts", "velocity", "feet", "qpos"):
        if filename == "qpos" and not both:
            continue
        with np.load(src(before) / (filename + ".npz")) as a, np.load(
            src(after) / (filename + ".npz")
        ) as b:
            assert set(a.files) == set(b.files)
            for key in a.files:
                x, y = a[key], b[key]
                if x.dtype.kind in "bcfiu":
                    assert np.array_equal(x, y, equal_nan=True), (before["file"], filename, key)
                else:
                    assert np.array_equal(x, y)
    assert read(src(before) / "rim.json")["records"] == read(src(after) / "rim.json")["records"]
    return int(both)


def inspect(r, data, key):
    where = src(r)
    v = read(where / "rim.json")
    t0 = v["used"][0]["t"]
    shots = {e["seq"]: e for e in v["records"]}
    frames = [x for x in v["records"] if 2.4 <= x["t"] - t0 < r["stop_time"]]
    assert len(frames) == r["captures"]
    history = []
    if key != "clean":
        history = read(where / "transfer.json")
        for row in history:
            k = row["seq"]
            assert k in shots
            if r["mode"] != "normal":
                expected = data["sequences"][(k - 11 + 7 * r["case"]) % len(data["sequences"])]
                assert row["pattern"] == expected
                want = (
                    data["sigma_by_frame"][str(expected)] if r["mode"] in ("defocus", "combined") else 0.0
                )
                assert row["sigma"] == want
        history = [x for x in history if 2.4 <= shots[x["seq"]]["t"] - t0 < r["stop_time"]]
    counts = Counter(x["reject"] for x in frames)
    candidates = sum(x["candidates"] for x in history)
    removed = sum(x["removed"] for x in history)
    corrections = sum(x.get("decision") == "refined" for x in history)
    return dict(
        key=key,
        fixture=r["model"],
        seed=r["seed"],
        file=r["file"],
        seen=len(frames),
        passed=counts[""],
        enabled=r["active"],
        done=r["done"],
        rim=r["gap_min"],
        height_pct=r["height_45_10_pct"],
        triple=r["simultaneous_pct"],
        active_pct=r["active_pct"],
        arc_reject=counts["end outline mismatch"],
        holes=counts["depth holes"],
        reasons=dict(counts),
        candidates=candidates,
        removed=removed,
        corrections=corrections,
    )


def summarize(study, extra):
    row = aggregate(study)
    for k in ("seen", "passed", "candidates", "removed", "corrections", "arc_reject", "holes"):
        row[k] = sum(r[k] for r in extra)
    row["missing_pct"] = 100 * row["removed"] / row["candidates"] if row["candidates"] else 0.0
    row["pass_pct"] = 100 * row["passed"] / row["seen"]
    return row


def main():
    metadata = read(OUT / "optics/meta.json")
    groups = {name: [] for name in ORDER}
    for r in load_scores("trim2", "primary"):
        if label_for(r, "primary") in SCENES:
            groups["clean"].append(r)
    for s, prefix in [("transfer", ""), ("refine", "refine_")]:
        for r in load_scores("trim2", s):
            groups[prefix + r["mode"]].append(r)
    entire, part, pairs, events = {}, {}, {}, []
    count = 0
    full_pose = 0
    for name in ORDER:
        batch = sorted(groups[name], key=lambda r: (r["model"], r["seed"]))
        assert len(batch) == 30
        assert len(set((r["model"], r["seed"]) for r in batch)) == 30
        groups[name] = batch
        details = [inspect(r, metadata, name) for r in batch]
        events.extend(details)
        entire[name] = summarize(batch, details)
        part[name] = {
            scene: summarize(
                [r for r in batch if r["model"] == scene], [x for x in details if x["fixture"] == scene]
            )
            for scene in SCENES
        }
        if name == "clean":
            continue
        left = {"refine_defocus": "defocus", "refine_combined": "combined"}.get(name, "clean")
        pairs[name] = pair_stats(groups[left], batch)
        if name == "refine_normal":
            for b, x in zip(groups["clean"], batch):
                full_pose += check_clean(b, x)
                count += 1
            assert entire[name]["corrections"] == 0
    assert count == 30 and full_pose == 9
    table(OUT / "optical_pairs.csv", events)
    check = read(OUT / "contour_checks.json")
    out = dict(
        full=entire,
        groups=part,
        titles=TITLE,
        pairs=pairs,
        clean_same=count,
        full_pose=full_pose,
        contour=check,
        sensitivity=read(OUT / "sensitivity.json"),
        library=metadata,
    )
    save(OUT / "optics_review.json", out)
    for name, row in entire.items():
        print(
            name,
            row["done"],
            row["enabled"],
            *[
                round(row[k], 2)
                for k in ("height_45_10_pct", "pooled_h", "pass_pct", "minimum", "missing_pct")
            ],
        )
    return out


if __name__ == "__main__":
    main()
