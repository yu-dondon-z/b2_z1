"""Verify paired VD24 offline decision probes and summarize complete and censored runs."""

import csv
from collections import Counter
from hashlib import sha256
import numpy as np
from gait_evidence import OUT, OLD, BUNDLE, load, simulation, measures, read_scene, height
from gait_field import write, measured, intervals

ROOT = OUT / "training_decision"
SENSOR = ROOT / "sensor_replay"
GROUPS = ("regular", "offset_-90mm", "offset_+90mm")
FIXED = (
    "logged",
    "rerun",
    "leg_center",
    "dx085",
    "dx170",
    "dy040",
    "dy060",
    "lp120",
    "lp250",
    "rot",
    "plane",
    "rerun_entry",
    "plane_entry",
)
CLOSED = ("full", "leg_center", "lp250", "geoN", "geoR", "entry")


def table(name, rows):
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def median(rows, key):
    a = [r[key] for r in rows if r.get(key) is not None]
    return float(np.median(a)) if len(a) else None


def count_lower(a, b, key):
    assert len(a) == len(b)
    return sum(int(r[key] < q[key] - 1.0e-8) for r, q in zip(a, b))


def low(d, until=9.37):
    t = d["t"]
    if not ((t >= 2.4) & (t <= until)).any():
        return {}
    result = {}
    for mm in (8, 10, 15):
        val = max(
            [
                t[j] - t[i]
                for pair in [(1, 2), (0, 3)]
                for i, j in intervals(
                    (d["relative"][:, pair].max(axis=1) <= mm) & (t >= 2.4) & (t <= until)
                )
            ]
            + [0.0]
        )
        result["low%d" % mm] = val
    result["four_low"] = max(
        [t[j] - t[i] for i, j in intervals((d["spread"] <= 10) & (t >= 2.4) & (t <= until))] + [0.0]
    )
    return result


def fixed():
    trials = []
    audit = load(SENSOR / "audit.json")
    assert len(audit) == 3 * 44 and all(q["valid"] for q in audit)
    assert max(q["max_point_delta_m"] for q in audit if q["mode"] == "rerun") < 1.0e-10
    references = sorted((OUT / "replay").glob("packets_*_1.npz"))
    assert len(references) == 15
    for ref in references:
        b = simulation(ref)
        for mode in FIXED:
            if mode == "leg_center":
                file = OUT / "contrast" / ("leg_center_" + ref.name)
            else:
                folder = SENSOR if (SENSOR / mode).is_dir() else ROOT / "fixed"
                file = folder / mode / "replay" / ref.name
            info = load(file.with_suffix(".json"))
            d = simulation(file)
            n = min(len(b["t"]), len(d["t"]))
            assert info["variant"] == mode and len(d["t"]) == info["count"]
            assert info["dispatch"] and info["peak_yaw_difference"] < 1.0e-10
            for key in ("seq", "stamp", "t", "base_command"):
                np.testing.assert_array_equal(d[key][:n], b[key][:n])
            if mode not in ("rot", "plane", "rerun_entry", "plane_entry"):
                np.testing.assert_allclose(d["tcp"][:n], b["tcp"][:n], rtol=0, atol=1.0e-10)
            if mode in ("logged", "rerun"):
                for key in ("q", "base", "command", "requested"):
                    np.testing.assert_allclose(d[key], b[key], rtol=0, atol=1.0e-10)
            ok = info["count"] == 468
            assert info["reason"] == ("tracking" if ok else "target_jump")
            if mode.startswith(("dx", "dy", "lp")):
                arr = np.load(file.parents[1] / (file.stem + ".npy"))
                assert np.max(arr[:, 5]) > 1.0e-5
            trials.append(
                dict(
                    mode=mode,
                    case=ref.stem,
                    ms=info["delay_ms"],
                    mu=info["mu"],
                    n=info["count"],
                    done=ok,
                    stop=info["reason"],
                    last_s=d["t"][-1],
                    gap_min=info.get("min_gap_mm"),
                    contacts=info.get("contact_steps"),
                    **low(d),
                    **(measures(d) if ok else {}),
                )
            )
    table("fixed.csv", trials)
    stats = {}
    for mode in FIXED:
        rows = [r for r in trials if r["mode"] == mode]
        ok = [r for r in rows if r["done"]]
        ref = [r for r in trials if r["mode"] == "logged"]
        paired = [
            (a, b)
            for a, b in zip(ok, [next(r for r in ref if r["case"] == x["case"]) for x in ok])
            if b["done"]
        ]
        sel, base = map(list, zip(*paired))
        gaps = [r["gap_min"] for r in rows if r["gap_min"] is not None]
        stats[mode] = dict(
            n=len(rows),
            done=len(ok),
            failed=[(r["ms"], r["mu"], r["last_s"]) for r in rows if not r["done"]],
            pairs=len(sel),
            low_improved=count_lower(sel, base, "low10"),
            pair_base_s=median(base, "low10"),
            pair_mode_s=median(sel, "low10"),
            minimum_gap_mm=min(gaps) if gaps else None,
            contact_trials=sum(int(bool(r["contacts"])) for r in rows) if gaps else None,
            median={
                k: median(ok, k)
                for k in (
                    "low8",
                    "low10",
                    "low15",
                    "four_low",
                    "peak_request_rad",
                    "peak_lift_mm",
                    "gap_min",
                )
            },
        )
    return stats


def single(mode, group, i):
    name = f"long_{i:02d}"
    if mode == "full":
        folder = OLD if group == "regular" else OUT / group / mode
    elif mode == "leg_center":
        folder = OUT / ("rendered" if group == "regular" else group) / mode
    else:
        folder = ROOT / "closed" / mode / group
    src = folder / name
    scene = read_scene(folder, i)
    assert "error" not in scene
    info = load(src / "summary.json")
    assert info["case"] == load(OLD / name / "summary.json")["case"]
    assert info["release"] == BUNDLE.name
    assert info["period_s"] == 0.30 and info["lag_s"] == 0.35
    stations = np.load(OUT / "arm_observation/closed/plus" / name / "ground.npy")
    assert np.all(np.diff(stations[:, 0]) > 0)
    motion = load(src / "motion.json")
    path = np.asarray([[r["t"], r["x"], r["y"]] for r in motion if r["mode"] == "tracking"])
    t, x, y = path.T
    assert x.min() >= stations[0, 0] and x.max() <= stations[-1, 0]
    err = 1000 * abs(y - np.interp(x, stations[:, 0], stations[:, 1]))
    body_p95 = np.percentile(err[t >= 2], 95) if np.any(t >= 2.0) else None
    extra = src
    if group == "regular" and mode in ("full", "leg_center"):
        extra = (
            ROOT / "closed/control/regular" if mode == "full" else ROOT / "check/rendered/leg_center"
        ) / name
        for f in ("motion.json", "summary.json", "events.json", "inputs.json"):
            assert (src / f).read_bytes() == (extra / f).read_bytes()
    d = dict(np.load(extra / "feet.npz", allow_pickle=False))
    d.update(height(d["q"], d["n"]))
    if folder == OLD:
        with np.load(OUT / "sim" / (name + ".npz")) as old:
            for k in ("t", "q", "n"):
                np.testing.assert_array_equal(old[k], d[k])
    tx, ty = d["world_tcp"][:, :2].T
    assert min(tx) >= stations[0, 0] and max(tx) <= stations[-1, 0]
    e = 1000 * abs(ty - np.interp(tx, stations[:, 0], stations[:, 1]))
    assert np.sum(t >= 2.0) == scene["n"]
    if scene["n"]:
        np.testing.assert_allclose(
            np.percentile(e[t >= 2.0], 95), scene["p95_mm"], rtol=0.0, atol=1.0e-6
        )
    np.testing.assert_array_equal(t, d["t"])
    if (src / "effect.npy").exists():
        effect = np.load(src / "effect.npy")
        assert (float(effect[:, 5].max()) > 0) == (mode == "lp250")
    if (src / "planes.json").exists():
        records = load(src / "planes.json")
        assert all(r["valid"] for r in records[:8])
    early = bool(info["early"])
    if scene["done"]:
        assert scene["gap_min"] > 0 and not early and len(t) > 840
    return dict(
        mode=mode,
        group=group,
        idx=i,
        early=early,
        body_p95_mm=body_p95,
        recomputed="world_tcp" in d,
        **scene,
        **low(d),
        low_long=low(d, until=18.0).get("low10"),
        file=str(src.relative_to(OUT.parents[1])),
    )


def closed():
    trials = []
    for mode in CLOSED:
        for group in GROUPS:
            if mode == "geoN" and group != "regular":
                continue
            trials.extend(single(mode, group, i) for i in range(10))
    table("closed.csv", trials)
    stats = {}
    for mode in CLOSED:
        stats[mode] = {}
        for group in ("all",) + GROUPS:
            rows = [r for r in trials if r["mode"] == mode and (group == "all" or r["group"] == group)]
            if not rows:
                continue
            lookup = {(r["group"], r["idx"]): r for r in trials if r["mode"] == "full"}
            ok = [r for r in rows if r["done"]]
            base = [lookup[(r["group"], r["idx"])] for r in ok]
            for a, b in zip(ok, base):
                assert b["done"] and all(
                    a[k] == b[k] for k in ("offset_m", "yaw_deg", "lag_ms", "road", "n")
                )
            keys = (
                "low8",
                "low10",
                "low15",
                "four_low",
                "low_long",
                "peak_request_rad",
                "peak_lift_mm",
                "gap_min",
                "body_p95_mm",
                "p95_mm",
            )
            stats[mode][group] = dict(
                n=len(rows),
                done=len(ok),
                failed=[
                    (r["group"], r["idx"], r["stop"], r["contacts"], r["stop_time"])
                    for r in rows
                    if not r["done"]
                ],
                stops=dict(Counter(r["stop"] for r in rows)),
                contact_trials=sum(int(bool(r["contacts"])) for r in rows),
                minimum_gap_mm=min(r["gap_min"] for r in rows),
                median={k: median(ok, k) for k in keys},
                baseline={k: median(base, k) for k in keys},
                improved={k: count_lower(ok, base, k) for k in keys},
                worse={k: count_lower(base, ok, k) for k in keys},
            )
    return stats


def main():
    rel = load(BUNDLE / "profile.json")
    manifest = load(BUNDLE / "sha256.json")
    for name, digest in manifest.items():
        assert sha256((BUNDLE / name).read_bytes()).hexdigest() == digest, name
    model = (
        OUT.parents[3]
        / "logs/rsl_rl/b2_z1_vd24_light_tool_amp/2026-12-14_10-10-37_vd24_light_tool/model_1300.pt"
    )
    assert sha256(model.read_bytes()).hexdigest() == rel["checkpoint_sha256"]
    s = measured()
    field = dict(
        n=len(s["t"]),
        frames=len(set(s["seq"])),
        low=low(s),
        age_p50_p95_ms=np.percentile(
            [r["vision_capture_age_s"] * 1000 for r in s["tracking"]], [50, 95]
        ),
    )
    data = dict(
        field=field,
        release_files_verified=len(manifest),
        policy=sha256((BUNDLE / "policy.pt").read_bytes()).hexdigest(),
        checkpoint=rel["checkpoint_sha256"],
        fixed=fixed(),
        closed=closed(),
        planes=load(ROOT / "planes.json"),
    )
    write(ROOT / "summary.json", data)
    for k, v in data["fixed"].items():
        print(
            k,
            v["done"],
            v["pairs"],
            v["low_improved"],
            round(v["pair_base_s"], 3),
            round(v["pair_mode_s"], 3),
        )
    for k, v in data["closed"].items():
        for group, a in v.items():
            print(
                k,
                group,
                a["done"],
                a["n"],
                [
                    round(a["median"][metric], 3)
                    for metric in ("low10", "low_long", "p95_mm", "body_p95_mm", "peak_request_rad")
                ],
            )


if __name__ == "__main__":
    main()
