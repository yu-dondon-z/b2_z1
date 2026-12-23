"""Audit depth-gain timing, accepted-frame lineage and missing-data behavior."""

import json
import numpy as np
from scores import WORK, read, m
from quality import prepared
from verify_campaign import verify_actor, stats, detail, ident, compare, subset
from depth_gate import Evidence

SOURCES = ["pair_depth1", "unseen_depth1", "challenge_depth1"]
PERTURB = ["missing", "stale", "noisy", "interrupted"]


def status(rows):
    summary = stats(rows)
    for key in [
        "gain_peak",
        "gain_active_pct",
        "steady_gap",
        "steady_height_pct",
        "steady_triple_pct",
        "steady_std_mm",
        "depth_matches",
        "depth_fit_pct",
        "depth_err95_mm",
    ]:
        sample = [r[key] for r in rows if key in r and r["done"]]
        if len(sample):
            summary[key] = float(np.median(sample))
    summary["used"] = sum(int(r["gain_peak"] > 0.0) for r in rows)
    return summary


def check(r):
    detail(r)
    folder = WORK / r["file"]
    j = read(folder / "rim.json")
    rows = j["used"]
    look = {e["seq"]: e for e in j["records"]}
    assert len(rows) == r["calls"] and len(look) == len(j["records"])
    rate = np.array([e["gain"] for e in rows])
    target = np.array([e["target"] for e in rows])
    stamp = np.array([e["t"] for e in rows])
    dt = np.array([e["dt"] for e in rows])
    seq = np.array([e["seq"] for e in rows])
    assert len(seq) > 0
    assert (rate >= 0.0).all() and (rate <= 1.0).all()
    with np.load(folder / "velocity.npz") as data:
        np.testing.assert_allclose(data["input"][:, 77], rate, rtol=0.0, atol=1.0e-6)
        np.testing.assert_allclose(data["time"], stamp - stamp[0], rtol=0.0, atol=1.0e-8)
        np.testing.assert_array_equal(data["seq"], seq)
    policy = Evidence()
    applied = set()
    for entry in rows:
        k = entry["seq"]
        if entry["accepted"]:
            x = look[k]
            assert 0.0 <= entry["t"] - x["t"] <= 0.80
            assert abs(x["t"] - entry["capture"]) < 1.0e-6
            if policy.last is None or policy.last["seq"] != k:
                policy.sample(x)
                applied.add(k)
        else:
            policy.lost()
        gain = policy.advance(entry["dt"])
        assert abs(gain - entry["gain"]) < 1.0e-9
        assert abs(policy.target - entry["target"]) < 1.0e-9
        if entry["target"] > 0.0:
            assert entry["evidence"] == 6 and entry["accepted"]
            window = [look[t] for t in range(k - 5, k + 1)]
            assert all(item["valid"] and item["seq"] in applied for item in window)
            assert len(set(item["generation"] for item in window)) == 1
            assert np.ptp([item["bias_mm"] for item in window]) <= 7.0
    change = np.diff(np.r_[0.0, rate])
    assert (change <= 0.45 * dt + 1.0e-8).all()
    assert (change[dt < 0.05] >= -0.9 * dt[dt < 0.05] - 1.0e-8).all()
    if j["mode"] in ("missing", "stale"):
        assert not np.any(rate)
        if j["mode"] == "stale":
            assert not applied
            assert any(row["valid"] for row in look.values())
    if j["mode"] == "interrupted":
        assert np.max(target[(seq >= 40) & (seq < 53)]) == 0.0
        assert np.max(rate[(seq >= 45) & (seq < 53)]) == 0.0
        assert np.all(target[(seq >= 53) & (seq < 58)] == 0.0)
        r["regained"] = bool(rate[seq >= 58].max() > 0.1)
        r["previously_active"] = bool(rate[seq < 40].max() > 0.1)
    with np.load(folder / "contacts.npz") as z:
        t = z["t"]
        h = z["gap"] * 1000.0
        active = [e for e in look.values() if 2.4 <= e["t"] - stamp[0] < r["stop_time"]]
        accepted = [e for e in active if e["valid"]]
        errors = [e["rim_mm"] - np.interp(e["t"] - stamp[0], t, h) for e in accepted]
        r.update(
            gain_peak=float(rate.max()),
            gain_active_pct=float(np.mean(rate > 0.01) * 100.0),
            depth_matches=len(applied),
            depth_fit_pct=100.0 * len(accepted) / max(1, len(active)),
            depth_n=len(accepted),
            depth_mode=j["mode"],
        )
        if errors:
            r["depth_err95_mm"] = float(np.percentile(abs(np.asarray(errors)), 95))
        # Report this secondary, fixed late window separately. Full-window
        # speed, errors, contacts, and clearance never drop the settling phase.
        steady = (t >= 8.0) & (t < r["stop_time"] - 0.015)
        if steady.sum() > 100:
            xy = z["tip"][:, :2]
            road = folder / "ground.npy"
            if not road.exists():
                road = m.OUT / "arm_observation/closed/plus" / folder.name / "ground.npy"
            x, y = np.load(road).T
            dx, dy = np.gradient(xy, 0.01, axis=0).T
            slope = (np.interp(xy[:, 0] + 0.015, x, y) - np.interp(xy[:, 0] - 0.015, x, y)) / 0.03
            speed = (dx + slope * dy) / np.sqrt(1.0 + slope * slope)
            lat = abs(xy[:, 1] - np.interp(xy[:, 0], x, y))
            h_ok = abs(h - 45.0) <= 10.0
            r.update(
                steady_gap=float(np.median(h[steady])),
                steady_height_pct=100.0 * float(h_ok[steady].mean()),
                steady_std_mm=float(h[steady].std()),
                steady_triple_pct=100.0
                * float((h_ok & (abs(speed - 0.2) <= 0.05) & (lat <= 0.020))[steady].mean()),
            )
    return r


def field_audit():
    records = read(WORK / "depth_review.json")
    d = subset(records, "source", "R5R")
    assert len(d) == 44
    # Best case: every historical sample reaches the sensor gate in order.
    hist = read(WORK / "fixed_eval/packets.json")
    gate = Evidence()
    max_run = 0
    largest = 0.0
    for k in d:
        x = hist[str(k["seq"])]
        row = dict(k, t=x["capture_timestamp"], generation=x["capture_generation"])
        gate.sample(row)
        max_run = max(max_run, len(gate.recent))
        largest = max(largest, gate.target)
    return dict(frames=len(d), valid=sum(int(k["valid"]) for k in d), max_run=max_run, peak_target=largest)


def unchanged(r, ref):
    a = WORK / r["file"]
    b = WORK / ref["file"]
    with np.load(a / "contacts.npz") as x, np.load(b / "contacts.npz") as y:
        for k in ["t", "tip", "gap", "base", "foot_height"]:
            np.testing.assert_allclose(x[k], y[k], rtol=0.0, atol=1.0e-8)
    r["same_pose"] = True


def main():
    old = read(WORK / "table_data.json")
    order = read(WORK / "audit.json")["series"]
    ref = {ident(r): r for r in old["line1_100"]}
    data = []
    for source in SOURCES:
        for r in prepared(WORK / source):
            check(r)
            original = ref[ident(r)]
            r["group_name"] = original["group_name"]
            compare(original, r)
            if not r["gain_peak"]:
                unchanged(r, original)
            data.append(r)
        print(source, len(data), flush=True)
    assert len(data) == len(set(map(ident, data))) == 100
    data.sort(key=lambda r: (order.index(r["group_name"]), r["case"]))
    extra = []
    for mode in PERTURB:
        runs = prepared(WORK / ("rim_" + mode + "_depth1"))
        assert len(runs) == 10
        for r in runs:
            check(r)
            original = ref[ident(r)]
            compare(original, r)
            assert r["depth_mode"] == mode
            if mode in ("missing", "stale"):
                unchanged(r, original)
            extra.append(r)
    long = []
    for r in prepared(WORK / "duration_120_depth1"):
        check(r)
        match = next(a for a in old["duration_10"] if a["seed"] == r["seed"])
        compare(match, r)
        long.append(r)
    assert len(long) == 10
    delays = []
    for ms in (80, 120, 160):
        for r in prepared(WORK / f"heldout_{ms}_depth1"):
            check(r)
            ref_row = next(
                a for a in old["heldout_30"] if a["seed"] == r["seed"] and a["z1_delay_ms"] == ms
            )
            compare(ref_row, r)
            assert r["route_sha256"] == ref_row["route_sha256"] and r["z1_delay_ms"] == ms
            delays.append(r)
    assert len(delays) == 30
    faults = [read(p) for p in sorted((WORK / "faults/depth1").glob("*/check.json"))]
    assert len(faults) == 8 and sum(x["end"] == "rejected" for x in faults) == 5
    for r in faults:
        assert r["end"] == "rejected" or r["end"] == "prone_hold" and r["stop_time"] < 6.0
    results = dict(
        model=verify_actor("depth1")["sha256"],
        field=field_audit(),
        main=status(data),
        groups=[dict(name=k, **status(subset(data, "group_name", k))) for k in order],
        perturb={mode: status(subset(extra, "depth_mode", mode)) for mode in PERTURB},
        heldout={str(k): status(subset(delays, "z1_delay_ms", k)) for k in (80, 120, 160)},
        duration=status(long),
        switch=read(WORK / "verify_depth1.json"),
        faults=faults,
    )
    m.table(WORK / "depth_heldout_30.csv", delays)
    for k, d in [("depth1_100", data), ("depth_conditions_40", extra), ("depth_duration_10", long)]:
        m.table(WORK / (k + ".csv"), d)
    (WORK / "depth_tables.json").write_text(
        json.dumps(
            dict(primary=data, extra=extra, long=long, delays=delays),
            ensure_ascii=False,
            allow_nan=False,
            default=lambda x: x.tolist(),
            separators=(",", ":"),
        )
    )
    (WORK / "depth_audit.json").write_text(
        json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2)
    )
    print("verified depth", results["main"], results["field"])


if __name__ == "__main__":
    main()
