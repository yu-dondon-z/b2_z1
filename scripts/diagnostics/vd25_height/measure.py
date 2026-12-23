"""Re-evaluate completed scenes from observations, policy inputs and independent physics."""

import argparse
from collections import Counter
import numpy as np
from unittest.mock import patch
from paths import BASE, OUT, read, save, table, digest
from quality import m, trajectory, speed_metrics
from scores import evidence, peak_low
from campaign import complete, cases, folder
from heldout import specification


def compatible(x, y, atol=1.0e-8):
    np.testing.assert_allclose(x, y, atol=atol, rtol=0.0)


def verify_gate(p, row, t, gap):
    from assist import Agreement
    from scale_guard import Guarded
    from depth_gate import Evidence

    tag = row["variant"]
    enabled = tag not in ("line1", "hold1")
    meta = read(p / "experiment.json")
    with np.load(p / "velocity.npz") as log:
        x, s, ticks, seq = log["input"], log["speed"], log["time"], log["seq"]
    signed = tag in ("trim1", "trim2")
    assert x.shape == (row["calls"], 79 if signed else 78 if enabled else 77) and s.shape == (len(x), 28)
    assert np.isfinite(x).all() and np.isfinite(s).all()
    good = s[:, 15] > 0.5
    assert np.all((x[good, 74] >= 0) & (x[good, 74] <= 0.80001) & (x[good, 75] < 0.05))
    assert np.max(abs(s[:, 17])) <= 1.00001 and np.max(abs(s[:, 24:27])) <= 0.80001
    assert (s[~good, 16:27] == 0.0).all()
    if not enabled:
        return
    data = read(p / "rim.json")
    records = {r["seq"]: r for r in data["records"]}
    entries = data["used"]
    assert len(records) == len(data["records"]) and len(entries) == len(x)
    dt = np.array([r["dt"] for r in entries])
    stamp = np.array([r["t"] for r in entries])
    rates = np.array([r["gain"] for r in entries])
    targets = np.array([r["target"] for r in entries])
    assert np.all((rates >= 0) & (rates <= 1)) and np.all((targets >= 0) & (targets <= 1))
    compatible(x[:, 77], rates, 1.0e-6)
    compatible(ticks, stamp - stamp[0])
    compatible(dt, x[:, 75])
    np.testing.assert_array_equal(seq, [r["seq"] for r in entries])
    if signed:
        from trim import Cautious
        from stabilized import Settled

        gate = Settled() if tag == "trim2" else Cautious()
        trims = np.array([r["trim"] for r in entries])
        assert np.all(abs(trims) <= 0.32)
        compatible(x[:, 78], trims, 1.0e-6)
        row.update(
            trim_down=float(trims.max()),
            trim_up=float(trims.min()),
            trim_pct=float(100 * (np.abs(trims) > 0.01).mean()),
            trim_variation=float(np.abs(np.diff(trims)).sum()),
        )
    elif tag == "depth1":
        gate = Evidence()
    elif meta.get("check_width"):
        gate = Guarded(tag != "scale6")
    else:
        gate = Agreement(tag != "arc6")
    applied = set()
    for r in entries:
        k = r["seq"]
        if r["accepted"]:
            old = records[k]
            assert 0.0 <= r["t"] - old["t"] <= 0.80 and abs(old["t"] - r["capture"]) < 1.0e-6
            if gate.last is None or gate.last["seq"] != k:
                gate.sample(old)
                applied.add(k)
        else:
            gate.lost()
        result = gate.advance(r["dt"])
        assert abs(result - r["gain"]) < 1.0e-9 and abs(gate.target - r["target"]) < 1.0e-9
        assert len(gate.recent) == r["evidence"]
        if signed:
            assert abs(gate.trim - r["trim"]) < 1.0e-9 and abs(gate.want - r["want"]) < 1.0e-9
            if r["want"] != 0:
                assert r["accepted"] and r["evidence"] == 6
                assert all(q["valid"] and q.get("width_mm") is not None for q in gate.recent)
                if r["want"] > 0:
                    assert r["target"] == 1.0 and r["bias"] >= 3.0
                    assert min(q["rim_mm"] for q in gate.recent) > 36
                else:
                    assert r["target"] == 0.0 and r["bias"] <= -31.0
        if r["target"] > 0:
            n = r["evidence"]
            assert r["accepted"] and 3 <= n <= 6
            if tag == "depth1" or tag in ("scale6", "arc6"):
                assert n == 6
            if n < 6:
                assert r["target"] <= [0.34, 0.58, 0.80][n - 3]
            window = [records[id_] for id_ in range(k - n + 1, k + 1)]
            assert len({item["generation"] for item in window}) == 1
            assert all(item["valid"] and 22 <= item["rim_mm"] <= 125 for item in window)
            assert np.ptp([item["bias_mm"] for item in window]) <= 7.0
            if meta.get("check_width"):
                widths = [item["width_mm"] for item in window if item.get("width_mm") is not None]
                assert len(widths) >= (1 if n == 3 else 2)
                assert -0.50 <= np.median(widths) <= 0.89 and np.max(np.abs(widths)) <= 1.18
    # The world-space ground and event trace are used only after inference.
    active = [r for r in records.values() if 2.4 <= r["t"] - stamp[0] < row["stop_time"]]
    good = [r for r in active if r["valid"]]
    errors = [r["rim_mm"] - np.interp(r["t"] - stamp[0], t, gap) for r in good]
    row.update(
        gain_peak=float(rates.max()),
        active_pct=float(100 * (rates > 0.01).mean()),
        gate_variation=float(np.abs(np.diff(rates)).sum()),
        distinct_frames=len(applied),
        captures=len(active),
        fits=len(good),
        active=bool(np.any(rates > 0.0) or (signed and np.any(trims != 0.0))),
        first_s=float(ticks[rates > 0][0]) if np.any(rates > 0.0) else None,
        optical_err95=float(np.percentile(abs(np.asarray(errors)), 95)) if errors else None,
        optical_err50=float(np.median(errors)) if errors else None,
    )
    if signed:
        nonzero = (rates > 0.0) | (trims != 0.0)
        row["first_s"] = float(ticks[nonzero][0]) if nonzero.any() else None
        row["active_pct"] = float(100 * ((rates > 0.01) | (abs(trims) > 0.01)).mean())
    if data["mode"] == "interrupted":
        activity = np.maximum(rates, abs(trims)) if signed else rates
        row["prior_gain"] = float(max(activity[seq < 40], default=0))
        span = (seq >= 45) & (seq <= 52)
        row["dropped"] = bool(span.any() and (activity[span] == 0.0).all())
        row["resumed"] = float(max(activity[seq >= 53], default=0))
        for label, mask in (("before", seq < 40), ("after", seq >= 53)):
            row[label + "_trim"] = float(max(abs(trims[mask]), default=0)) if signed else 0.0
        assert all(records[j]["valid"] == False for j in range(40, 53))


def motion(p, row):
    s = read(p / "summary.json")
    case = s["case"]
    assert s["period_s"] == 0.30 and s["lag_s"] == 0.35
    assert s["all_minimum_gap_mm"] == row["gap_min"]
    assert not row["done"] or (s["stop_s"] >= case["stop_s"] - 0.002 and s["final_mode"] == "prone_hold")
    row.update(
        leg_ms=case["delay_ms"],
        arm_ms=case["lag_ms"],
        horizon=case["stop_s"],
        rapid_count=s["rapid_return_chain"],
        reason=s["vision_error"] or s["stop_reason"],
        stopped=s["final_mode"],
        trial_hash=digest(p / "summary.json"),
    )
    if (p / "latency.json").exists():
        d = read(p / "latency.json")
        lag = d["tracking_ms"]
        if row["series"].startswith(("reserved_", "framing_")):
            from reserved import specification as scenario

            spec = scenario(row["model"], row["case"])
            assert lag == spec["lag_ms"] and row["mass"] == spec["mass"]
            assert row["leg_ms"] == spec["delay_ms"]
            assert abs(row["offset_m"] - spec["offset"]) < 1.0e-6
            assert abs(row["yaw_deg"] - spec["yaw"]) < 1.0e-6
        else:
            spec = specification(row["case"], lag)
        assert d["command_count"] > 0 and d["min_queue_ms"] == lag == d["max_queue_ms"]
        assert case["seed"] == spec["seed"] and case["road"] == spec["road"] and case["lag_ms"] == 120
        row["arm_ms"] = lag
    t, v, _, c = trajectory(p)
    x, y = c["tip"][:, :2].T
    path = p / "ground.npy"
    if not path.exists():
        path = m.OUT / "arm_observation/closed/plus" / p.name / "ground.npy"
    row["road_key"] = digest(path)
    lateral = abs(y - np.interp(x, *np.load(path).T)) * 1000.0
    gap = 1000.0 * c["gap"]
    row.update(speed_metrics(p))
    assert "height_45_10_pct" in row
    zrate = np.gradient(gap, 0.010)
    end = min(case["stop_s"], s["stop_s"]) - 0.01
    use = (t >= 2.4) & (t < end)
    assert use.sum() == row["tcp_samples"]
    hit = abs(gap - 45.0) <= 10.0
    good_speed = abs(v - 0.2) <= 0.05
    both = hit & (lateral <= 20) & good_speed
    compatible(100 * hit[use].mean(), row["height_45_10_pct"])
    compatible(100 * both[use].mean(), row["simultaneous_pct"])
    core = (t >= 8.0) & (t < end)
    row.update(
        height_hits=int(hit[use].sum()),
        joint_hits=int(both[use].sum()),
        z_rate_std=float(zrate[use].std()),
        z_rate95=float(np.percentile(abs(zrate[use]), 95)),
        too_low_pct=100.0 * float(np.mean(gap[use] < 35.0)),
        too_high_pct=100.0 * float(np.mean(gap[use] > 55.0)),
        h_mean_error=float(abs(gap[use] - 45.0).mean()),
        first8_pct=100.0 * float(hit[use & (t < 8)].mean()),
    )
    if core.sum() > 50:
        h = gap[core]
        v0 = v[core]
        row.update(
            steady_height_pct=100.0 * float(hit[core].mean()),
            steady_std=float(h.std()),
            steady_zrate=float(zrate[core].std()),
            steady_height=float(np.median(h)),
            steady_speed_std=float(v0.std()),
            steady_joint=100.0 * float(both[core].mean()),
            steady_zrange=float(np.percentile(h, 95) - np.percentile(h, 5)),
            steady_height95=float(np.percentile(abs(h - 45.0), 95)),
        )
    verify_gate(p, row, t, gap)


def one(job, baseline=False):
    tag, scene, i, off, group, mode, roads = job
    p = folder(job)
    base = OUT
    if baseline:
        p = BASE / p.relative_to(OUT)
        base = BASE
        assert tag in ("line1", "depth1")
        assert read(p / "experiment.json")["actor"] == digest(BASE / "models" / tag / "policy.pt")
    else:
        assert complete(job), p
    with patch.object(m, "WORK", base), patch.object(evidence, "peak_low", peak_low):
        row = m.closed(p, group)
    assert row["variant"] == tag
    row["source"] = base.name
    row["mode"] = mode
    row["routes"] = roads
    row["actor_hash"] = read(p / "experiment.json")["actor"]
    motion(p, row)
    return row


SUMMARY_KEYS = (
    "p95_mm",
    "body_p95_mm",
    "tip_within_20_pct",
    "height_45_10_pct",
    "height_std_mm",
    "steady_std",
    "steady_height_pct",
    "steady_speed_std",
    "steady_height",
    "steady_joint",
    "steady_zrate",
    "steady_zrange",
    "first8_pct",
    "steady_height95",
    "simultaneous_pct",
    "rim_median_mm",
    "within50_pct",
    "within20_pct",
    "tcp_mean",
    "tcp_std",
    "z_rate95",
    "z_rate_std",
    "height_err95_mm",
    "h_mean_error",
    "too_low_pct",
    "too_high_pct",
    "long_low",
    "low10",
    "slip_mm_per_m",
    "brake_pitch_pp",
    "derivative_mae",
    "gain_peak",
    "first_s",
    "active_pct",
    "optical_err95",
    "optical_err50",
    "gate_variation",
    "x_progress_m",
    "reverse_pct",
    "accel_rms",
    "trim_down",
    "trim_up",
    "trim_pct",
    "trim_variation",
)


def aggregate(rows):
    good = [r for r in rows if r["done"]]
    count = sum(r["tcp_samples"] for r in rows)
    result = dict(
        total=len(rows),
        done=len(good),
        contact=sum(r["contact"] for r in rows),
        rapid=sum(r["rapid_count"] > 0 for r in rows),
        minimum=min(r["gap_min"] for r in rows),
        enabled=sum(bool(r.get("active")) for r in rows),
        frames=count,
        pooled_h=100.0 * sum(r["height_hits"] for r in rows) / count,
        pooled_joint=100.0 * sum(r["joint_hits"] for r in rows) / count,
        completed80=sum(r["height_45_10_pct"] >= 80.0 for r in good),
        failure_seed=[r["seed"] for r in rows if not r["done"]],
    )
    for k in SUMMARY_KEYS:
        v = [r[k] for r in good if r.get(k) is not None]
        if v:
            result[k] = float(np.median(v))
    return result


def suite(tag, name):
    assert tag.isidentifier() and name.isidentifier()
    rows = []
    for job in cases(tag, name):
        row = one(job, name != "reserved" and tag in ("line1", "depth1"))
        rows.append(row)
    assert rows and len(rows) == len(set(r["file"] for r in rows))
    sizes = Counter(r["model"] for r in rows)
    print(tag, name, len(rows), dict(sizes), flush=True)
    a = aggregate(rows)
    print(
        "done min h triple h_std v_std",
        *(
            round(a[k], 4)
            for k in ("done", "minimum", "height_45_10_pct", "simultaneous_pct", "height_std_mm", "tcp_std")
        ),
        flush=True,
    )
    dest = OUT / "scores" / (tag + "_" + name)
    table(dest.with_suffix(".csv"), rows)
    save(dest.with_suffix(".json"), dict(rows=rows, summary=a))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("suites", nargs="+")
    args = p.parse_args()
    for item in args.suites:
        suite(args.tag, item)
