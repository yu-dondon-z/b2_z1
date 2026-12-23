"""Recompute trajectory, contact and registration metrics with no actor or SDK loading."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "outputs/vd24_board/r5s_20261222"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vd24_r5r"))
from decision_metrics import low, load, read_scene, OUT, simulation, measures, height
from gait_field import measured


def save(p, data):
    p.write_text(
        json.dumps(data, ensure_ascii=False, indent=1, default=lambda x: x.tolist(), allow_nan=False)
        + "\n"
    )


def table(p, items):
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for item in items for k in item)))
        w.writeheader()
        w.writerows(items)


def verify():
    meta = load(WORK / "package.json")
    r = ROOT / "releases/vd24_pc4_20261222_r5r"
    s = WORK / "offline" / meta["release"]

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    assert sha(r / "sha256.json") == "945a93f485c26543ad0521196bddc57555c144e34ea74b9bd864a255e3741fb9"
    assert sha(s / "sha256.json") == meta["manifest"]
    assert sha(s.parent / (s.name + ".tar.gz")) == meta["sha256"]
    for base in (r, s):
        manifest = load(base / "sha256.json")
        for k, v in manifest.items():
            assert sha(base / k) == v, k
    for k in (
        "policy.pt",
        "rhanet.pth",
        "model/robot.urdf",
        "config/rear_d435i.yaml",
        "vd24_step_guard.py",
        "vd24_balance.py",
        "arm_preparation.py",
        "front_geometry.py",
    ):
        assert sha(r / k) == sha(s / k), k
    return dict(
        legacy_files=len(load(r / "sha256.json")),
        candidate_files=len(load(s / "sha256.json")),
        archive=meta["sha256"],
    )


def longest(mask):
    """Longest consecutive true run on any limb, at this rig's 100 Hz rate."""
    edges = np.diff(np.pad(mask.astype(np.int8), ((1, 1), (0, 0))), axis=0)
    return 0.01 * max((np.flatnonzero(k == -1) - np.flatnonzero(k == 1)).max(initial=0) for k in edges.T)


def contact_metrics(p, stop):
    s = dict(np.load(p / "contacts.npz"))
    t = s["t"]
    assert np.all(np.isfinite(s["speed"])) and np.all(np.isfinite(s["load"]))
    np.testing.assert_allclose(np.diff(t), 0.010, atol=1e-10)
    valid = (t >= 2.4) & (t <= min(9.37, stop))
    if not valid.any():
        return {}
    speed = s["speed"][valid]
    force = s["load"][valid]
    standing = force > 20.0
    # Ignore two contact samples around touchdown/takeoff for steady support.
    stable = standing.copy()
    stable[:2] = stable[-2:] = False
    for n in (-2, -1, 1, 2):
        stable &= np.roll(standing, n, axis=0)
    assert np.sum(stable) > 0
    gap = 1000.0 * s["gap"][(t >= 2.4) & (t <= stop)]
    travel = float(np.ptp(s["base"][valid, 0]))
    net = float(s["base"][valid, 0][-1] - s["base"][valid, 0][0])
    loaded_time = standing.sum(axis=0) * 0.01
    low_true = s["foot_height"][valid] <= 0.010
    liftoffs = ((~standing[1:]) & standing[:-1]).sum(axis=0)
    result = dict(
        longest_support_s=float(longest(standing)),
        longest_fast_slip_s=float(longest(standing & (speed > 0.020))),
        max_low_ground_s=float(
            longest(np.stack((low_true[:, 0] & low_true[:, 3], low_true[:, 1] & low_true[:, 2]), axis=1))
        ),
        imbalance_support_s=float(np.ptp(loaded_time)),
        imbalance_lifts=int(np.ptp(liftoffs)),
        x_progress_m=net,
        slip_mm_per_m=(
            float(10.0 * np.sum(speed * stable) / net) if net > 0.05 and net >= 0.9 * travel else None
        ),
        rim_median_mm=float(np.median(gap)),
        rim_p05_mm=float(np.percentile(gap, 5)),
        rim_p95_mm=float(np.percentile(gap, 95)),
        loaded_p95_mms=float(1000.0 * np.percentile(speed[standing], 95)),
        steady_p95_mms=float(1000.0 * np.percentile(speed[stable], 95)),
        slip_mm_per_s=float(1000.0 * np.sum(speed * stable) / len(force)),
        slip_fraction_pct=100 * np.mean(speed[stable] > 0.020),
        force_p95_n=float(np.percentile(force, 95)),
    )
    for F in (20.0, 50.0, 100.0):
        mask = force > F
        result["slip_gt_%02d_pct" % F] = float(100 * np.mean(speed[mask] > 0.020))
    return result


def at_distance(x, y, grid):
    """Interpolate first forward crossings, including any nonmonotonic segments."""
    idx = np.searchsorted(np.maximum.accumulate(x), grid)
    if len(x) < 2 or idx[0] <= 0 or idx[-1] >= len(x):
        return None
    start = idx - 1
    assert (x[idx] >= grid).all() and (x[start] < grid).all()
    fraction = (grid - x[start]) / (x[idx] - x[start])
    return y[start] + fraction * (y[idx] - y[start])


def path_metrics(p, series):
    s = load(p / "summary.json")
    assert s["period_s"] == 0.3 and s["lag_s"] == 0.35
    d = dict(np.load(p / "feet.npz", allow_pickle=False))
    d.update(height(d["q"], d["n"]))
    cmd = np.asarray(
        [[r["t"], r["x"], r["y"]] for r in load(p / "motion.json") if r["mode"] == "tracking"]
    )
    t, x, y = cmd.T
    np.testing.assert_array_equal(t, d["t"])
    stations = np.load(
        p / "ground.npy"
        if (p / "ground.npy").exists()
        else OUT / "arm_observation/closed/plus" / p.name / "ground.npy"
    )
    assert (np.diff(stations[:, 0]) > 0.0).all()
    a, b = d["world_tcp"][:, :2].T
    assert min(x.min(), a.min()) >= stations[0, 0] and max(x.max(), a.max()) <= stations[-1, 0]
    assert np.sum(t >= 2.0) == s["gt_samples"]

    def error(X, Y):
        return abs(Y - np.interp(X, stations[:, 0], stations[:, 1])) * 1000.0

    te = error(a, b)
    be = error(x, y)
    tracking = t >= 2.0
    if not tracking.any():
        return {}

    def spatial(X, Y, start):
        stations = start + np.arange(321) * 0.005
        observed = at_distance(X[tracking], Y[tracking], stations)
        return None if observed is None else float(np.percentile(error(stations, observed), 95))

    p95 = float(np.percentile(te[tracking], 95))
    np.testing.assert_allclose(p95, s["gt_p95_mm"], rtol=0.0, atol=1.0e-6)
    band = tracking & (t <= min(9.37, t[-1]))
    speed = (
        (x[tracking][-1] - x[tracking][0]) / (t[tracking][-1] - t[tracking][0])
        if tracking.sum() > 1
        else None
    )
    short_speed = (x[band][-1] - x[band][0]) / (t[band][-1] - t[band][0]) if band.sum() > 1 else None
    return dict(
        curve_peak=s["curve_peak"],
        tip_grid_p95_mm=spatial(a, b, -0.60),
        body_grid_p95_mm=spatial(x, y, 0.25),
        body_p95_mm=float(np.percentile(be[tracking], 95)),
        speed_mps=speed,
        speed_9s=short_speed,
        follow_p95_9s=float(np.percentile(te[band], 95)),
        body_p95_9s=float(np.percentile(be[band], 95)),
        tip_within_20_pct=float(100 * np.mean(te[tracking] <= 20.0)),
        tip_within_50_pct=float(100 * np.mean(te[tracking] <= 50.0)),
        long_low=low(d, 18.0).get("low10"),
        **low(d),
    )


def closed(p, series):
    model, variant, group, folder = p.parts[-4:]
    i = int(folder[-2:])
    data = dict(
        series=series, model=model, variant=variant, group=group, case=i, file=str(p.relative_to(WORK))
    )
    inputs = load(p / "inputs.json")
    assert not any(
        "out of memory" in str(x["reason"]).lower() or "cuda error" in str(x["reason"]).lower()
        for x in inputs
    ), p
    if (p / "error.txt").exists():
        assert not (p / "summary.json").exists()
        return dict(data, done=False, stop="rejected", error=(p / "error.txt").read_text()[:160])
    s = load(p / "summary.json")
    scene = load(p / "scene.json")
    assert s["release"].endswith("r5r" if variant == "original" else "r5s")
    info = read_scene(p.parent, i)
    if variant != "original":
        status = load(p / "registration.json")
        rows = status["frames"]
        assert all(r["state"] != "frozen" for r in rows[:5])
        assert rows[5]["state"] == "frozen" and status["calls"] > 0
        assert status["calls"] <= s["states"]["measured"] + s.get("paused_ticks", 0) + 1
        assert all(r["angle_deg"] == rows[5]["angle_deg"] for r in rows[5:])
        data.update(
            cal_deg=rows[5]["angle_deg"],
            cal_gap_mm=rows[5]["delta_mm"],
            holdout_mm=rows[5]["height_residual_mm"],
            holdout_deg=rows[5]["residual_deg"],
            calls=status["calls"],
            blend=status["max_blend"],
        )
        data.update(relief_ticks=status.get("relief_ticks", 0), max_relief=status.get("max_relief", 0))
    data.update(
        info,
        seed=s["case"]["seed"],
        mass=scene["mass"],
        brake_s=s["stop_elapsed"],
        finished=bool(s["stop_completed"] and s["final_mode"] == "prone_hold"),
        reached_x=bool(s["stop_reason"] == "X" and not s["early"] and not s["trip"]),
        gap10=info["gap_min"] >= 10.0,
        brake_pitch_pp=s["pitch_brake_pp"],
        path_ok=info["done"] and info["gap_min"] >= 10.0,
        contact=bool(s["all_contacts"]),
    )
    data.update(path_metrics(p, series))
    if (p / "contacts.npz").exists():
        data.update(contact_metrics(p, s["stop_s"]))
    return data


def fixed():
    result = []
    for p in sorted((WORK / "archive").glob("*/replay/*.npz")):
        d = simulation(p)
        info = load(p.with_suffix(".json"))
        variant = p.parents[1].name
        assert info["count"] == len(d["t"])
        assert info["peak_yaw_difference"] < 1.0e-10
        r = dict(
            variant=variant,
            delay_ms=info["delay_ms"],
            mu=info["mu"],
            count=info["count"],
            finished=info["count"] == 468,
            done=info["count"] == 468 and not info["contacts"],
            reason=info["reason"],
            distance=float(d["base"][-1, 0] - d["base"][0, 0]),
            gap_min=info["gap_mm"],
            contact=bool(info["contacts"]),
            **low(d),
            **measures(d),
        )
        result.append(r)
    return result


def median(rows, k):
    x = [r[k] for r in rows if r.get(k) is not None]
    return float(np.median(x)) if x else None


def aggregate(rows, dimensions):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in dimensions)].append(r)
    output = []
    for key, items in sorted(groups.items()):
        gap = [r["gap_min"] for r in items if "gap_min" in r]
        good = [r for r in items if r.get("finished") and r.get("reached_x", True)]
        stat = {k: v for k, v in zip(dimensions, key)}
        stat.update(
            n=len(items),
            min_gap=min(gap) if gap else None,
            n_2s=sum(bool(r.get("low10", 0) >= 2.0) for r in items),
        )
        for k in ("done", "finished", "reached_x", "contact", "gap10", "path_ok"):
            stat[k] = sum(bool(r.get(k)) for r in items)
        for k in (
            "low8",
            "low10",
            "low15",
            "long_low",
            "longest_support_s",
            "longest_fast_slip_s",
            "max_low_ground_s",
            "imbalance_support_s",
            "imbalance_lifts",
            "x_progress_m",
            "slip_mm_per_m",
            "rim_median_mm",
            "rim_p05_mm",
            "rim_p95_mm",
            "p95_mm",
            "tip_grid_p95_mm",
            "body_grid_p95_mm",
            "body_p95_mm",
            "body_p95_9s",
            "follow_p95_9s",
            "tip_within_20_pct",
            "tip_within_50_pct",
            "speed_mps",
            "speed_9s",
            "distance",
            "peak_request_rad",
            "peak_lift_mm",
            "steady_p95_mms",
            "slip_mm_per_s",
            "slip_fraction_pct",
            "slip_gt_20_pct",
            "slip_gt_50_pct",
            "slip_gt_100_pct",
            "force_p95_n",
            "loaded_p95_mms",
            "brake_pitch_pp",
            "brake_s",
        ):
            if any(k in x for x in items):
                stat[k] = median(items, k)
        stat["matched_to_stop"] = len(good)
        output.append(stat)
    return output


def main():
    folders = sys.argv[1:] or ["validation", "unseen", "alternatives", "challenge", "turn_comparison"]
    checks = verify()
    measured_data = measured()
    checks.update(field_low=low(measured_data))
    records = []
    for folder in folders:
        for p in sorted((WORK / folder).glob("*/*/*/long_*")):
            if (p / "summary.json").exists() or (p / "error.txt").exists():
                records.append(closed(p, folder))
    table(WORK / "trials.csv", records)
    group = aggregate(records, ("series", "model", "variant", "group"))
    table(WORK / "groups.csv", group)
    rows = fixed()
    table(WORK / "replay.csv", rows)
    fixed_stats = aggregate(rows, ("variant",))
    table(WORK / "replay_groups.csv", fixed_stats)
    save(WORK / "metrics.json", dict(checks=checks, groups=group, replay=fixed_stats))
    print("closed", len(records), "fixed", len(rows))
    for row in group:
        print(
            row["series"],
            row["model"],
            row["variant"],
            row["group"],
            row["done"],
            row["n"],
            [
                round(row.get(k) or 0, 3)
                for k in ("min_gap", "low10", "long_low", "p95_mm", "body_p95_mm", "slip_mm_per_s")
            ],
        )


if __name__ == "__main__":
    main()
