"""Cohort-level checks. Separate completion, height, joint accuracy and holdout."""

from collections import Counter
import numpy as np
from paths import OUT, BASE, read, save, table, digest
from measure import m, aggregate, trajectory
from campaign import cases, folder, complete


def load_scores(tag, suite):
    data = read(OUT / "scores" / f"{tag}_{suite}.json")
    assert data["summary"] == aggregate(data["rows"])
    assert len(data["rows"]) == len(list(cases(tag, suite)))
    return data["rows"]


def src(r):
    return OUT.parent / r["source"] / r["file"]


def pair_stats(a, b):
    assert len(a) == len(b)
    both = []
    for left, right in zip(a, b):
        assert [left[k] for k in KEYS] == [right[k] for k in KEYS], (left["file"], right["file"])
        assert left["trial_hash"] == digest(src(left) / "summary.json")
        assert right["trial_hash"] == digest(src(right) / "summary.json")
        if left["done"] and right["done"]:
            both.append((left, right))
    result = dict(
        trials=len(a),
        matched=len(both),
        left_only=sum(r["done"] and not s["done"] for r, s in zip(a, b)),
        right_only=sum(s["done"] and not r["done"] for r, s in zip(a, b)),
    )
    for k in (
        "height_45_10_pct",
        "height_std_mm",
        "simultaneous_pct",
        "steady_std",
        "steady_height_pct",
        "steady_speed_std",
        "p95_mm",
        "tcp_std",
        "z_rate_std",
        "gap_min",
        "slip_mm_per_m",
        "long_low",
    ):
        delta = np.array([s[k] - r[k] for r, s in both])
        result[k] = dict(
            q50=np.median(delta),
            q10=np.percentile(delta, 10),
            q90=np.percentile(delta, 90),
            positive=int((delta > 1.0e-7).sum()),
            negative=int((delta < -1.0e-7).sum()),
            unchanged=int((abs(delta) <= 1.0e-7).sum()),
        )
    return result


KEYS = (
    "case",
    "model",
    "routes",
    "group",
    "seed",
    "road",
    "yaw_deg",
    "offset_m",
    "mass",
    "leg_ms",
    "arm_ms",
    "horizon",
    "road_key",
)


def fallback(reference, record):
    assert [record[k] for k in KEYS] == [reference[k] for k in KEYS]
    assert not record["active"]
    for fname, keys in [
        ("contacts.npz", ("base", "tip", "t", "foot_height", "gap", "speed", "load")),
        ("feet.npz", ("t", "q", "qd", "cmd", "n", "world_feet", "world_tcp", "requested")),
        ("velocity.npz", ("time", "seq", "speed")),
    ]:
        with np.load(src(record) / fname) as x, np.load(src(reference) / fname) as y:
            for field in keys:
                assert np.array_equal(x[field], y[field], equal_nan=True), (record["file"], field)
            if fname == "velocity.npz":
                assert np.array_equal(x["input"][:, :77], y["input"][:, :77])
                assert (x["input"][:, 77:] == 0).all() and (y["input"][:, 77:] == 0).all()


def faults(tag):
    result = []
    for job in cases(tag, "faults"):
        assert complete(job)
        p = folder(job)
        name = job[-2][6:]
        reg = read(p / "registration.json")
        entry = dict(tag=tag, mode=name, calls=reg["calls"], file=str(p.relative_to(OUT)))
        if name in ("missing_moving", "misaligned", "camera_reset"):
            s = read(p / "summary.json")
            assert reg["calls"] > 0 and 0.0 < s["stop_s"] < 6 and s["stop_reason"] != "X"
            assert s["stop_completed"] and s["final_mode"] == "prone_hold" and not s["all_contacts"]
            entry.update(
                reason=s["stop_reason"], end=s["final_mode"], stop=s["stop_s"], gap=s["all_minimum_gap_mm"]
            )
        else:
            assert not reg["calls"] and (p / "error.txt").exists()
            assert not any(x["state"] == "frozen" for x in reg["frames"])
            entry.update(reason=reg["frames"][-1]["reason"], end="rejected")
        result.append(entry)
    return result


def model_checks(tag):
    import torch
    from speed import load

    torch.set_num_threads(1)
    base = load(BASE / "models/line1")
    signed = tag in ("trim1", "trim2")
    model = load(OUT / "models" / ("trim1" if signed else tag))
    if signed:
        previous = load(OUT / "models/steady1")
    n = 0
    legs = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12]
    changed = 0
    rng = np.random.default_rng(57919)
    with torch.inference_mode(), torch.jit.optimized_execution(False):
        for f in sorted((OUT / "pair_steady1/end/steady1/offset_+0").glob("*/velocity.npz")):
            with np.load(f) as z:
                arr = torch.from_numpy(z["input"])
            for x in torch.split(arr, 200):
                h = torch.from_numpy(rng.normal(0.0, 0.035, (len(x), 22)).astype("f"))
                b = base(x[:, :77], h)
                variants = [(v,) for v in (-1.0, 1.01, float("nan"), 0.0, 0.5, 1.0)]
                if signed:
                    variants = [(v, 0.0) for v, in variants] + [
                        (0.0, -0.24),
                        (1.0, 0.32),
                        (0.5, 0.33),
                        (0.6, float("nan")),
                        (-1.0, -0.20),
                    ]
                if tag == "hold1":
                    variants = [()]
                for fields in variants:
                    arg = torch.cat([x[:, :77]] + [torch.full((len(x), 1), v) for v in fields], 1)
                    z = model(arg, h)
                    assert torch.equal(b[0][:, :, legs], z[0][:, :, legs])
                    assert torch.equal(b[1], z[1]) and torch.equal(b[2], z[2])
                    if signed and fields[1] == 0.0:
                        test = previous(arg[:, :78], h)
                        assert all(torch.equal(a1, a2) for a1, a2 in zip(test, z))
                    if fields and fields not in (
                        (0.5,),
                        (1.0,),
                        (0.5, 0.0),
                        (1.0, 0.0),
                        (1.0, 0.32),
                        (0.0, -0.24),
                    ):
                        assert torch.equal(b[0], z[0])
                    else:
                        changed += int((b[0] != z[0]).any(dim=2).any(dim=1).sum())
                n += len(x)
    assert changed > n * 0.4 and n > 8000
    return dict(
        model=tag, samples=n, interventions=n * len(variants), different_legs=0, changed_arm_inputs=changed
    )


def fixed_stats():
    from scores import rows

    records = [r for r in rows(BASE / "fixed_eval") if r["variant"] == "line1"] + rows(
        OUT / "fixed_compare"
    )
    assert len(records) == 30
    for i in range(15):
        a, b = records[i], records[i + 15]
        assert (a["delay_ms"], a["mu"]) == (b["delay_ms"], b["mu"])
        name = f"packets_{a['delay_ms']:02d}_{round(100*a['mu']):03d}_1.npz"
        files = [BASE / "fixed_eval/line1/replay" / name, OUT / "fixed_compare/hold1/replay" / name]
        with np.load(files[0]) as x, np.load(files[1]) as y:
            for key in ("t", "seq", "stamp", "base_command"):
                np.testing.assert_equal(x[key], y[key])
            assert len(x["t"]) == 468
        for row, path in zip((a, b), files):
            with np.load(path) as z:
                active = z["t"] >= 2.4
                qd = z["qd"][active][:, [8, 13, 14, 15, 16, 17]]
                row["arm_qd_rms"] = float(np.sqrt(np.mean(qd**2)))
            with np.load(path.parents[1] / "sensor" / ("velocity_" + name[8:-6] + ".npz")) as log:
                z = log["speed"][log["time"] >= 2.4, 27]
                row["inferred_height_std_mm"] = 1000.0 * float(z.std())
                row["inferred_height_mm"] = 1000.0 * float(np.median(z))
    table(OUT / "fixed_replay.csv", records)
    return {
        tag: dict(
            n=15,
            done=sum(r["done"] for r in records if r["variant"] == tag),
            minimum=min(r["gap_min"] for r in records if r["variant"] == tag),
            **{
                k: float(np.median([r[k] for r in records if r["variant"] == tag]))
                for k in ("low10", "arm_qd_rms", "inferred_height_std_mm", "inferred_height_mm")
            },
        )
        for tag in ("line1", "hold1")
    }


def diagnostic(rows):
    # Population statistics for each recorded 100 Hz window. In addition to
    # both medians and pooled counts, quantify the cost of an early stop.
    result = []
    for row in rows:
        p = src(row)
        at, vt, _, _ = trajectory(p)
        with np.load(p / "contacts.npz") as f:
            t = f["t"]
            use = (t >= 2.4) & (t < min(row["stop_time"], row["horizon"]) - 0.01)
            h = f["gap"][use] * 1.0e3
            assert len(h) == row["tcp_samples"]
            xyz = f["tip"][use]
            road = p / "ground.npy"
            if not road.exists():
                road = m.OUT / "arm_observation/closed/plus" / p.name / "ground.npy"
            assert digest(road) == row["road_key"]
            lateral = abs(xyz[:, 1] - np.interp(xyz[:, 0], *np.load(road).T)) * 1.0e3
            assert np.array_equal(at, t)
            speed = abs(vt[use] - 0.2)
            assert row["joint_hits"] == ((lateral <= 20) & (abs(h - 45.0) <= 10) & (speed <= 0.05)).sum()
            counts = dict(
                frames=len(h),
                joint=row["joint_hits"],
                low=int((h < 35.0).sum()),
                high=int((h > 55.0).sum()),
            )
            for prefix, arr, limits in [
                ("z", abs(h - 45.0), [5, 10, 15]),
                ("y", lateral, [5, 10, 15, 20]),
                ("v", speed * 1000, [20, 50]),
            ]:
                for limit in limits:
                    counts[prefix + str(limit)] = int((arr <= limit).sum())
            assert counts["low"] + counts["high"] + counts["z10"] == len(h)
            y = f["base"][t < min(row["stop_time"], row["horizon"]), 0]
            travel = float(np.ptp(y))
            along = np.diff(xyz[:, 0])
            assert np.isfinite(along).all()
            # A separate, travel-weighted statistic reduces the impact of
            # dwelling when the tool velocity approaches zero.
            dx = np.diff(np.maximum.accumulate(xyz[:, 0]))
            assert dx.sum() > 0.05
            distance_hit = float((dx * (abs(h[:-1] - 45.0) <= 10)).sum() / dx.sum() * 100.0)
            complete_seconds = max(0.0, min(row["stop_time"], row["horizon"]) - 2.4)
        with np.load(p / "feet.npz") as f:
            mask = (f["t"] >= 2.4) & (f["t"] < min(row["horizon"], row["stop_time"]) - 0.01)
            qd = f["qd"][mask][:, [8, 13, 14, 15, 16, 17]]
            cmd = f["cmd"][mask][:, [8, 13, 14, 15, 16, 17]]
            v = np.diff(cmd, axis=0) / np.diff(f["t"][mask])[:, None]
            result.append(
                dict(
                    file=row["file"],
                    arm_rms_rad_s=float(np.sqrt((qd**2).mean())),
                    shoulder_std_rad_s=float(qd[:, 1].std()),
                    arm_peak_rad_s=float(abs(qd).max()),
                    command_p99_rad_s=float(np.percentile(abs(v), 99)),
                    body_travel_x=travel,
                    height_by_x_pct=distance_hit,
                    evaluated_s=complete_seconds,
                    **counts,
                )
            )
    return result


COUNTS = ("z5", "z10", "z15", "v20", "v50", "y5", "y10", "y15", "y20", "joint", "low", "high")
MORE = (
    "height_by_x_pct",
    "body_travel_x",
    "arm_rms_rad_s",
    "arm_peak_rad_s",
    "command_p99_rad_s",
    "shoulder_std_rad_s",
)


def label_for(r, name):
    if name in ("transfer", "refine"):
        return r["model"] + "_" + r["mode"]
    if name in ("view15", "view30") and r["model"] == "recent":
        return "start"
    if name == "edges":
        return r["model"] + "_" + r["mode"]
    if name in ("primary", "basic"):
        if r["routes"]:
            return ("new", "start")[r["routes"] - 1]
        if r["group"] != "offset_+0":
            return r["group"]
    if name in ("rim", "hard"):
        return r["mode"]
    if name == "heldout":
        return str(r["arm_ms"])
    return r["model"]


def bins(rows):
    total = sum(r["frames"] for r in rows)
    result = dict(frames=total)
    result.update({k: sum(r[k] for r in rows) * 100.0 / total for k in COUNTS})
    return result


def overview(raw):
    out = aggregate(raw)
    good = [r for r in raw if r["done"]]
    extra = diagnostic(raw)
    enriched = [dict(r, **e) for r, e in zip(raw, extra)]
    for k in MORE:
        out[k] = float(np.median([r[k] for r in enriched if r["done"]]))
    thresholds = bins(enriched)
    assert thresholds["frames"] == out["frames"] and abs(out["pooled_joint"] - thresholds["joint"]) < 1.0e-8
    assert abs(out["pooled_h"] - thresholds["z10"]) < 1.0e-8
    out["thresholds"] = thresholds
    out["gap10"] = sum(r["gap_min"] >= 10 for r in good)
    out["down"] = sum(r.get("trim_down", 0.0) > 0 for r in raw)
    out["up"] = sum(r.get("trim_up", 0.0) < 0 for r in raw)
    out["worst_h"] = min(r["height_45_10_pct"] for r in good)
    out["p10_h"] = float(np.percentile([r["height_45_10_pct"] for r in good], 10))
    out["joint50"] = sum(r["simultaneous_pct"] >= 50 for r in good)
    out["planned_h_min"] = (
        100 * sum(r["height_hits"] for r in raw) / sum(int(round((r["horizon"] - 2.41) * 100)) for r in raw)
    )
    assert out["planned_h_min"] <= out["pooled_h"] + 1.0e-5
    return out, enriched


def status(rows):
    q = aggregate(rows)
    q["down"] = sum(r.get("trim_down", 0) > 0 for r in rows)
    q["up"] = sum(r.get("trim_up", 0) < 0 for r in rows)
    q["thresholds"] = bins(rows)
    return q


def verify_series(tag, suite, rows):
    for r, j in zip(rows, cases(tag, suite)):
        p = src(r)
        assert r["variant"] == tag and p == p.parents[4] / folder(j).relative_to(OUT)
        assert r["trial_hash"] == digest(p / "summary.json")
        assert r["actor_hash"] == read(p / "experiment.json")["actor"]
        if p.parents[4] == OUT:
            assert complete(j)
        t = read(p / "summary.json")
        actual = (
            not t["all_contacts"]
            and not t["trip"]
            and not t["early"]
            and t["stop_reason"] == "X"
            and t["stop_completed"]
            and t["final_mode"] == "prone_hold"
        )
        assert bool(r["done"]) == bool(actual)
        assert r["done"] or r["stop_time"] < r["horizon"] or r["contact"]
        if r.get("mode") == "interrupted" and suite == "rim":
            assert r["prior_gain"] > 0 and r["dropped"] and r["resumed"] > 0


def collect(tag, suite):
    rows = load_scores(tag, suite)
    verify_series(tag, suite, rows)
    d, extended = overview(rows)
    for r in extended:
        r["subset"] = label_for(r, suite)
        r["suite"] = suite
    groups = {
        k: status([r for r in extended if r["subset"] == k])
        for k in dict.fromkeys(r["subset"] for r in extended)
    }
    return dict(all=d, groups=groups), extended


def reference_checks(tag, suites):
    base = load_scores("line1", "primary")
    key = lambda r: tuple(r[k] for k in KEYS)
    refs = {key(r): r for r in base}
    if "geometry" in suites:
        for r in suites["geometry"]:
            if not r.get("active"):
                refs[key(r)] = r
    checks = []
    for name in ("primary", "rim", "hard", "bias", "edges", "transfer", "refine"):
        for r in suites.get(name, []):
            if r["active"] or key(r) not in refs:
                continue
            a = refs[key(r)]
            fallback(a, r)
            checks.append(
                dict(
                    variant=tag,
                    suite=name,
                    mode=r["mode"],
                    file=r["file"],
                    reference=a["file"],
                    base=a["variant"],
                    seed=r["seed"],
                    identical=True,
                )
            )
    return checks


def training():
    from paths import HERE, SRC

    result = {}
    for tag in ("steady1", "hold1"):
        home = OUT / "training" / tag
        recipe = read(home / "recipe.json")
        weights = read(OUT / "models" / tag / "model.json")
        assert weights["simulation_only"] and not weights["live_entry_available"]
        assert digest(OUT / "models" / tag / "policy.pt") == weights["sha256"]
        for srcname, expected in (recipe.get("sources") or recipe["code"]).items():
            path = next(p / srcname for p in (HERE, SRC) if (p / srcname).exists())
            assert digest(path) == expected, (srcname, expected, digest(path))
        result[tag] = dict(
            generations=recipe["generations"],
            seed=recipe["seed"],
            actor=weights["sha256"],
            params=weights["training"],
            sha=digest(home / "recipe.json"),
        )
    return result


ALL_MODELS = ("line1", "depth1", "hold1", "steady1", "trim2")
STUDIES = {
    "primary": ALL_MODELS,
    "heldout": ("line1", "depth1", "steady1", "trim2"),
    "duration": ("line1", "depth1", "steady1", "trim2"),
    "reserved": ("depth1", "steady1", "trim2"),
    "geometry": ("steady1", "trim2"),
    "rim": ("steady1", "trim2"),
    "hard": ("steady1", "trim2"),
    "bias": ("steady1", "trim2"),
    "edges": ("trim2",),
    "view15": ("trim2",),
    "view30": ("trim2",),
    "transfer": ("trim2",),
    "refine": ("trim2",),
    "upper": ("outline1", "trim1"),
    "lower": ("trim1",),
    "basic": ("scale3", "steady1", "outline1", "trim1"),
}


def results(quick=False):
    archive = m.verify()
    out = {
        "archive": archive,
        "models": {tag: model_checks(tag) for tag in ("steady1", "hold1", "trim2")},
        "training": training(),
        "fixed": fixed_stats(),
        "geometry": read(OUT / "geometry_check.json"),
    }
    f = [item for tag in ("steady1", "hold1", "trim2") for item in faults(tag)]
    out["faults"] = f
    if not quick:
        table(OUT / "fault_checks.csv", f)
    tabledata = {}
    studies = {}
    allrows = []
    for suite, tags in STUDIES.items():
        d = {}
        for tag in tags:
            if quick and not (OUT / "scores" / f"{tag}_{suite}.json").exists():
                continue
            print("collect", suite, tag, flush=True)
            stats, records = collect(tag, suite)
            d[tag] = stats
            tabledata.setdefault(tag, {})[suite] = records
            if suite not in ("basic", "upper", "lower"):
                allrows.extend(records)
        if d:
            studies[suite] = d
    pairs = {}
    for suite in ("primary", "heldout", "duration", "reserved", "geometry"):
        if suite not in studies:
            continue
        for a, b in (
            ("line1", "hold1"),
            ("line1", "steady1"),
            ("depth1", "steady1"),
            ("steady1", "trim2"),
            ("line1", "trim2"),
            ("depth1", "trim2"),
        ):
            if a in studies[suite] and b in studies[suite]:
                pairs["/".join([suite, a, b])] = pair_stats(tabledata[a][suite], tabledata[b][suite])
    checks = []
    for tag in ("steady1", "trim2"):
        if tag in tabledata:
            checks += reference_checks(tag, tabledata[tag])
    out["pairs"] = pairs
    out["reference_checks"] = {
        tag: dict(Counter(r["base"] for r in checks if r["variant"] == tag)) for tag in ("steady1", "trim2")
    }
    out["studies"] = studies
    if quick:
        save(OUT / "logs/interim_stats.json", out)
        save(OUT / "logs/interim_results.json", dict(summary=out, rows=allrows))
        return out
    assert len(allrows) == len(set((r["source"], r["file"]) for r in allrows))
    assert len(allrows) == 1460
    assert all(a["file"] != a["reference"] for a in checks)
    table(OUT / "identical.csv", checks)
    table(OUT / "results.csv", allrows)
    table(
        OUT / "conditions.csv",
        [
            dict(suite=s, variant=t, subset=k, **v)
            for s, d in studies.items()
            for t, entry in d.items()
            for k, v in entry["groups"].items()
        ],
    )
    save(OUT / "results.json", dict(summary=out, rows=allrows))
    save(OUT / "audit.json", out)
    return out


if __name__ == "__main__":
    import sys

    a = results("--interim" in sys.argv)
    print(a["archive"], a["reference_checks"])
