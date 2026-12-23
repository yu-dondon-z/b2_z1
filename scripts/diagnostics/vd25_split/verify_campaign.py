"""Cross-check the archived and new trials, then build paired tables for the local report."""

import csv
import hashlib
import json
import os
import numpy as np
from heldout import specification
from quality import m, rows, WORK, S, read, prepared, speed_metrics
from scores import evidence, peak_low
from unittest.mock import patch

ROOT = WORK.parents[1]
STAGES = ["es1", "es2", "speed1", "speed2", "line1", "h45"]
DIRECTIONS = ["line1_neither", "line1_noline", "line1_off", "line1"]
RUNS = ["pair_line1", "unseen_line1", "challenge_line1"]
TESTS = ["heldout_80_line1", "heldout_120_line1", "heldout_160_line1"]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_actor(tag):
    meta = read(WORK / "models" / tag / "model.json")
    assert meta["simulation_only"] and not meta["live_entry_available"]
    assert meta["sha256"] == digest(WORK / "models" / tag / "policy.pt")
    assert meta["source_hash"] == digest(S / "offline/vd24_pc4_20261222_r5s/policy.pt")
    return meta


def detail(r, base=WORK):
    p = base / r["file"]
    assert (p / "summary.json").is_file()
    j = read(p / "summary.json")
    c = j["case"]
    r["file"] = os.path.relpath(p, WORK)
    r["leg_delay_ms"] = r.pop("lag_ms")
    r["z1_delay_ms"] = c["lag_ms"]
    r["planned_s"] = c["stop_s"]
    assert r["leg_delay_ms"] == c["delay_ms"]
    assert j["period_s"] == 0.30 and j["lag_s"] == 0.35
    assert not r["done"] or r["stop_time"] >= r["planned_s"] - 0.002
    assert r["gap_min"] == j["all_minimum_gap_mm"]
    assert not r["done"] or r["finished"]
    r["vision_error"] = j["vision_error"]
    r["stop_mode"] = j["end_mode"]
    r["prep_s"] = j["ready_at"]
    r["controls"] = j["states"].get("measured", 0)
    r["rapid_return_chain"] = j["rapid_return_chain"]
    r["pause_ticks"] = j.get("paused_ticks", 0)
    r["summary_sha256"] = digest(p / "summary.json")
    if r["variant"] != "r5s":
        assert (p / "velocity_gt.npz").is_file()
        assert r["actor_hash"] == verify_actor(r["variant"])["sha256"]
        assert 0.0 < r["est_valid_pct"] <= 100.0
        with np.load(p / "velocity.npz") as z:
            size = 78 if verify_actor(r["variant"]).get("depth_feedback") else 77
            assert len(z["time"]) == r["calls"] and z["input"].shape[1] == size
            assert np.isfinite(z["speed"]).all() and np.isfinite(z["input"]).all()
            active = z["speed"][:, 15] > 0.5
            assert np.max(z["input"][active, 74]) <= 0.80001
            assert np.max(z["input"][active, 75]) < 0.05
            assert np.max(abs(z["speed"][:, 17])) <= 1.00001
            assert np.max(abs(z["speed"][:, 24:27])) <= 0.80001
            assert (z["speed"][~active, 16:27] == 0.0).all()
            if not verify_actor(r["variant"])["speed_enabled"]:
                assert (z["speed"][:, 16:19] == 0.0).all()
            if not verify_actor(r["variant"])["line_enabled"]:
                assert (z["speed"][:, 19:27] == 0.0).all()
    if r["series"].startswith(("heldout_", "duration_")):
        lag = int(r["series"].split("_")[1])
        expected = specification(r["case"], lag)
        if r["series"].startswith("duration_"):
            expected["duration_s"] = 60.0
        assert r["planned_s"] == expected.get("duration_s", 18.0)
        assert read(p / "settings.json") == expected
        assert c["seed"] == expected["seed"] and c["road"] == expected["road"]
        assert expected["delay_ms"] == c["delay_ms"] and c["lag_ms"] == 120
        assert j["offset"] == expected["offset"] and j["yaw"] == expected["yaw"]
        assert j["curve_start_m"] == expected["curve_start"]
        queue = read(p / "latency.json")
        assert queue["preview_ms"] == 120 and queue["command_count"] > 0
        assert queue["min_queue_ms"] == lag == queue["max_queue_ms"] == queue["tracking_ms"]
        r["z1_delay_ms"] = lag
        r["queue_count"] = queue["command_count"]
        r["route_sha256"] = digest(p / "ground.npy")
        r["group_name"] = "{} ms · {} s".format(lag, int(r["planned_s"]))
    if r["planned_s"] > 18.0:
        with np.load(p / "contacts.npz") as z:
            t = z["t"]
            use = (t >= 2.4) & (t <= min(r["planned_s"], r["stop_time"]))
            low = z["foot_height"][use] <= 0.01
            r["whole_low_ground_s"] = float(
                m.longest(np.column_stack((low[:, 0] & low[:, 3], low[:, 1] & low[:, 2])))
            )
            assert t[-1] >= min(r["stop_time"], r["planned_s"]) - 0.02
            r["full_path_m"] = float(np.ptp(z["base"][t < r["stop_time"], 0]))
        with np.load(p / "feet.npz") as hist, np.load(p / "velocity.npz") as vr:
            stations = np.load(p / "ground.npy")
            t = hist["t"]
            x, y = hist["world_tcp"][:, :2].T
            for name, begin, end in [("first", 2.4, 18.0), ("middle", 18.0, 39.0), ("last", 39.0, 60.0)]:
                mask = (t >= begin) & (t < end)
                v = (vr["time"] >= begin) & (vr["time"] < end)
                if mask.sum() > 10 and v.sum() > 10:
                    err = abs(y[mask] - np.interp(x[mask], *stations.T))
                    r[name + "_lat95"] = float(1000.0 * np.percentile(err, 95))
                    r[name + "_int95"] = float(np.percentile(abs(vr["speed"][v, 17]), 95) / 20.0)
    return r


def historical():
    with (S / "r5s_100.csv").open(encoding="utf-8-sig") as f:
        table = list(csv.DictReader(f))
    assert len(table) == 100
    a = []
    with patch.object(evidence, "peak_low", peak_low):
        for item in table:
            p = S / item["file"]
            r = m.closed(p, item["series"])
            assert (item["done"] == "True") == r["done"] and item["variant"] == "r5s"
            for k in ("p95_mm", "gap_min", "speed_mps", "low10", "rim_median_mm"):
                np.testing.assert_allclose(float(item[k]), r[k], rtol=1.0e-8)
            r.update(speed_metrics(p))
            r["group_name"] = item["group_name"]
            a.append(detail(r, S))
    return a


def ident(r):
    return (r["seed"], r["model"], r["group"], r["case"])


def compare(left, right):
    a, b = WORK / left["file"], WORK / right["file"]
    sa, sb = [read(p / "summary.json") for p in [a, b]]
    assert sa["case"] == sb["case"]
    assert all(
        sa[k] == sb[k] for k in ("offset", "yaw", "curve_peak", "curve_start_m", "period_s", "lag_s")
    )
    assert read(a / "scene.json") == read(b / "scene.json")
    if (a / "ground.npy").exists() or (b / "ground.npy").exists():
        np.testing.assert_array_equal(np.load(a / "ground.npy"), np.load(b / "ground.npy"))
    # The first image is acquired before either actor can change the scene.
    assert read(a / "inputs.json")[0]["input_sha"] == read(b / "inputs.json")[0]["input_sha"]


def stats(data):
    good = [r for r in data if r["done"]]
    result = dict(
        total=len(data),
        done=len(good),
        contact=sum(int(r["contact"]) for r in data),
        margin=sum(int(r.get("path_ok", r["done"] and r["gap_min"] >= 10.0)) for r in data),
        gap_min=float(min(r["gap_min"] for r in data)),
    )
    for k in [
        "speed_mps",
        "tcp_mean",
        "tcp_std",
        "p95_mm",
        "tip_grid_p95_mm",
        "body_p95_mm",
        "body_grid_p95_mm",
        "rim_median_mm",
        "height_std_mm",
        "within50_pct",
        "reverse_pct",
        "tip_within_20_pct",
        "slip_mm_per_m",
        "height_45_10_pct",
        "simultaneous_pct",
        "gap_est_bias_mm",
        "gap_est_abs95_mm",
        "est_abs95",
        "derivative_mae",
        "low10",
        "long_low",
        "max_low_ground_s",
        "est_valid_pct",
        "tilt_deg",
        "brake_pitch_pp",
        "loaded_p95_mms",
        "first_lat95",
        "middle_lat95",
        "last_lat95",
        "whole_low_ground_s",
        "full_path_m",
        "vel_true_std",
        "tcp_error_95",
        "tcp_rmse",
        "tcp_range05",
        "tcp_range95",
        "line_est_abs95_mm",
        "peak_lift_mm",
    ]:
        vals = [r[k] for r in good if r.get(k) is not None]
        if vals:
            result[k] = float(np.median(vals))
            if len(vals) != len(good):
                result[k + "_count"] = len(vals)
    return result


def subset(a, field, label):
    return [r for r in a if r[field] == label]


def hours():
    result = []
    for tag in STAGES:
        j = verify_actor(tag)["training"]
        cfg = read(WORK / "training" / tag / "settings.json")
        result.append(
            dict(
                name=tag,
                rounds=cfg["generations"],
                chosen=j["generation"],
                transitions=j.get("total_valid_transitions", j.get("total")),
            )
        )
    return result


def main():
    integrity = m.verify()
    base = historical()
    order = list(dict.fromkeys(r["group_name"] for r in base))
    assert len(order) == 10
    original = {ident(r): r for r in base}
    print("baseline verified", len(original), flush=True)
    primary = []
    alternate = []
    for series in RUNS:
        for r in prepared(WORK / series):
            detail(r)
            previous = original[ident(r)]
            compare(previous, r)
            r["group_name"] = previous["group_name"]
            if r["variant"] == "line1":
                primary.append(r)
            else:
                alternate.append(r)
    assert set(map(ident, primary)) == set(original) and len(primary) == 100
    primary.sort(key=lambda r: (order.index(r["group_name"]), r["case"]))
    assert len(alternate) == 30
    factorial = alternate + subset(primary, "group_name", order[0])
    assert set(r["variant"] for r in factorial) == set(DIRECTIONS)
    factorial.sort(key=lambda r: (DIRECTIONS.index(r["variant"]), r["case"]))
    for tag in DIRECTIONS:
        assert len(subset(factorial, "variant", tag)) == 10
    print("100 matches and 40 switches verified", flush=True)
    height = [detail(r) for r in prepared(WORK / "pair_h45")]
    assert len(height) == 20
    for r in height:
        compare(original[ident(r)], r)
        r["group_name"] = original[ident(r)]["group_name"]
    delays = [detail(r) for name in TESTS for r in prepared(WORK / name)]
    duration = [detail(r) for r in prepared(WORK / "duration_120_line1")]
    assert len(delays) == 30 and len(duration) == 10
    for i in range(10):
        study = subset(delays + duration, "case", i)
        assert len(study) == 4 and len(set(r["route_sha256"] for r in study)) == 1
        short = next(r for r in study if r["planned_s"] == 18.0 and r["z1_delay_ms"] == 120)
        long = next(r for r in study if r["planned_s"] == 60.0)
        with np.load(WORK / short["file"] / "contacts.npz") as a, np.load(
            WORK / long["file"] / "contacts.npz"
        ) as b:
            n = min(len(a["t"]), len(b["t"]), 1800)
            assert n >= 1000
            np.testing.assert_allclose(a["t"][:n], b["t"][:n], rtol=0.0, atol=1e-9)
            long["prefix_delta_mm"] = float(np.max(abs(a["tip"][:n] - b["tip"][:n])) * 1000.0)
    print("timing and routes verified", flush=True)
    fixed = [r for r in rows(WORK / "fixed_eval") if r["variant"] in ["line1", "h45"]]
    fixed += [r for r in m.fixed() if r["variant"] == "r5s"]
    assert (WORK / "fixed_eval/packets.json").read_bytes() == (S / "archive/packets.json").read_bytes()
    assert len(fixed) == 45
    for tag in ("line1", "h45", "r5s"):
        assert {(r["delay_ms"], r["mu"]) for r in fixed if r["variant"] == tag} == {
            (lag, mu) for lag in (0, 4, 8, 12, 16) for mu in (0.45, 0.70, 1.0)
        }
    faults = [read(p) for p in sorted((WORK / "faults/line1").glob("*/check.json"))]
    assert len(faults) == 8 and sum(r["end"] == "rejected" for r in faults) == 5
    for r in faults:
        assert (r["end"] == "rejected" and r["calls"] == 0) or (
            r["end"] == "prone_hold" and r["stop_time"] < 6.0
        )
    tables = {
        "line1_100": primary,
        "r5s_100": base,
        "factorial_40": factorial,
        "heldout_30": delays,
        "duration_10": duration,
        "height_20": height,
        "replay_45": fixed,
        "faults_8": faults,
    }
    for k, v in tables.items():
        m.table(WORK / (k + ".csv"), v)
    paired = [(original[ident(r)], r) for r in primary if r["done"] and original[ident(r)]["done"]]
    p_old, p_new = map(list, zip(*paired))
    pairs = {"r5s": stats(p_old), "line1": stats(p_new)}
    wins = {}
    for k in (
        "p95_mm",
        "body_p95_mm",
        "tip_grid_p95_mm",
        "tcp_std",
        "low10",
        "slip_mm_per_m",
        "height_std_mm",
    ):
        d = [a[k] - b[k] for a, b in paired if a.get(k) != None and b.get(k) != None]
        wins[k] = dict(
            n=len(d), improved=sum(float(x) > 1.0e-8 for x in d), median_reduction=float(np.median(d))
        )
    summary = dict(
        integrity=integrity,
        training=hours(),
        model=verify_actor("line1")["sha256"],
        series=order,
        r5s=stats(base),
        line1=stats(primary),
        paired=pairs,
        wins=wins,
        groups=[
            dict(
                name=k,
                line1=stats(subset(primary, "group_name", k)),
                r5s=stats(subset(base, "group_name", k)),
            )
            for k in order
        ],
        factorial={k: stats(subset(factorial, "variant", k)) for k in DIRECTIONS},
        fixed={k: stats(subset(fixed, "variant", k)) for k in ("r5s", "line1", "h45")},
        height={k: stats(subset(height, "model", k)) for k in ("end", "longer")},
        heldout={str(k): stats(subset(delays, "z1_delay_ms", k)) for k in (80, 120, 160)},
        duration=stats(duration),
        pi_contract=read(WORK / "verify_line1.json"),
        network_check=read(WORK / "verify_speed_speed2.json")["rig"],
        faults=faults,
        tables={k: len(v) for k, v in tables.items()},
    )
    (WORK / "audit.json").write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2))
    (WORK / "table_data.json").write_text(
        json.dumps(
            tables, ensure_ascii=False, allow_nan=False, default=lambda o: o.tolist(), separators=(",", ":")
        )
    )
    print(summary["tables"], flush=True)
    print("done", summary["line1"], flush=True)


if __name__ == "__main__":
    main()
