"""Reproject recorded planes, compare two estimators on exactly the same frames.

Physical rim GT is absent. Ground truth joins in simulation are post-hoc only.
"""

from collections import Counter
import cv2
import numpy as np
import torch
from paths import S, B, OUT, BASE, read, save, table
from scale_guard import Guarded, Checked
from assist import reject
from rim_sensor import Rim
from check_rim import saved, observed
from check_installation import controls, audit


def component(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    light = (g > np.median(g[0:32:2, ::4]) + 16.0).astype("uint8")
    light = cv2.morphologyEx(light, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, ids, stats, _ = cv2.connectedComponentsWithStats(light)
    candidates = [
        (int(n), int(h), int(w), int(x), j)
        for j, (x, y, w, h, n) in enumerate(stats[1:], 1)
        if y == 0 and x > 0 and x + w < im.shape[1] and 8 < w < 150 and n > 90
    ]
    if not candidates:
        return {"pixels": 0, "width": 0, "visible": 0, "left": None}, ids < 0
    n, h, w, x, j = max(candidates)
    return {"pixels": n, "width": w, "visible": h, "left": x}, ids == j


def compare(legacy, current, meta, plane, im, z, gate, tracked):
    desc, mask = component(im)
    ok = np.isfinite(z) & (z > 0.15) & (z < 1.2)
    if mask.any():
        desc["depth_fraction"] = float(ok[mask].mean())
    r = observed(legacy, meta, plane, im, z)
    n = observed(current, meta, plane, im, z)
    n.update(t=meta["capture_timestamp"], generation=meta["capture_generation"])
    if tracked:
        gate.sample(n)
    desc.update(
        old_valid=r["valid"],
        old_why=r.get("reason", ""),
        old_rim_mm=r.get("rim_mm"),
        old_bias_mm=r.get("bias_mm"),
        new_valid=n["valid"],
        new_why=n.get("reason", ""),
        new_reject=reject(n),
        eligible=not bool(reject(n)),
        evidence=len(gate.recent),
        target=gate.target if tracked else 0.0,
    )
    for k in (
        "fit_mm",
        "pixel",
        "rim_mm",
        "bias_mm",
        "arc90",
        "arc50",
        "angle",
        "row",
        "fraction",
        "u0",
        "width_mm",
        "width_rows",
    ):
        desc[k] = n.get(k)
    return desc


def field_data():
    legacy, current = Rim(), Checked()
    prior = {r["seq"]: r for r in read(BASE / "depth_review.json") if r["source"] == "R5R"}
    oldpackets = read(S / "archive/packets.json")
    for pairs in sorted(S.parent.glob("*/live_*full/vision/pairs")):
        root = pairs.parents[1]
        gate = Guarded(True)
        control = controls(root)
        ready = [r["time"] for r in control if r["mode"] == "ready"]
        tracking = [r["time"] for r in control if r["mode"] == "tracking"]
        fitted, reg = audit(root, B)
        fixed = {r["sequence"]: r for r in fitted["tool_frames"]}
        cal = next(r["sequence"] for r in fitted["frames"] if r["held_out"] and r["ok"])
        for p in sorted(pairs.glob("*/packet.json")):
            d = p.parent
            meta = read(d / "metadata.json")
            t = meta["capture_timestamp"]
            raw = read(p)
            r = raw["rear"]
            seq = int(d.name)
            assert seq == meta["sequence"] and all(
                r[k] == meta[k] for k in ("sequence", "capture_generation", "capture_timestamp")
            )
            mode = (
                "ready"
                if ready[0] <= t <= ready[-1]
                else ("tracking" if tracking[0] <= t <= tracking[-1] else "other")
            )
            source = root.parent.name.upper()
            common = dict(
                run=root.name,
                release=source,
                seq=seq,
                phase=mode,
                t=t - tracking[0],
                registered=seq >= cal,
                packet_valid=bool(raw.get("valid")),
                matched_archive=(source == "R5R" and seq in prior),
            )
            assert (seq in fixed) == (mode == "tracking")
            if mode == "other":
                yield common
                continue
            common.update(
                free_fit_ok=seq in fixed and "error" not in fixed[seq],
                free_rim_mm=fixed.get(seq, {}).get("rim_model_mm"),
            )
            rgb = cv2.imread(str(d / "rear_raw.png"))[:190, 120:520]
            z = np.load(d / "depth_m.npy", allow_pickle=False)[:190, 120:520]
            T = meta["T_base_camera"]
            meta.update(unregistered_T_base_camera=T, T_base_camera=reg.corrected(T).tolist())
            plane = reg.reproject(T, r["ground_plane_b"])
            common.update(
                compare(legacy, current, meta, plane, rgb, z, gate, mode == "tracking" and seq >= cal)
            )
            if common["matched_archive"]:
                np.testing.assert_allclose(plane, oldpackets[str(seq)]["ground_plane_b"], atol=1e-5)
                old = prior[seq]
                assert common["old_valid"] == old["valid"]
                if old["valid"]:
                    np.testing.assert_allclose(common["old_rim_mm"], old["rim_mm"], atol=0.02)
            yield common


def summarize(rows):
    result = []
    for name in sorted(set(r["run"] for r in rows)):
        subset = [r for r in rows if r["run"] == name]
        for mode in ("ready", "tracking", "matched"):
            q = (
                [r for r in subset if r["matched_archive"]]
                if mode == "matched"
                else [r for r in subset if r["phase"] == mode]
            )
            if not q:
                continue
            row = dict(
                run=name,
                release=q[0]["release"],
                phase=mode,
                frames=len(q),
                old_fit=sum(v["old_valid"] for v in q),
                new_fit=sum(v["new_valid"] for v in q),
                free_fit=sum(v["free_fit_ok"] for v in q),
                eligible=sum(v["eligible"] for v in q),
                active=sum(v["target"] > 0 for v in q),
                why=dict(Counter(r["new_reject"] for r in q)),
            )
            for key in ("visible", "depth_fraction", "arc90", "rim_mm", "bias_mm"):
                vals = [r[key] for r in q if r.get(key) is not None]
                if vals:
                    row[key] = np.percentile(vals, [0, 50, 100]).tolist()
            print(name, mode, len(q), row["old_fit"], row["new_fit"], row["eligible"], row["active"])
            result.append(row)
    return result


def probes():
    data, summary = [], []
    for name in ("end", "recent", "longer", "shorter"):
        old = list(saved(Rim(), name))
        new = list(saved(Checked(), name))
        assert len(new) == len(old) == 60
        for a, b in zip(old, new):
            assert a["seq"] == b["seq"] and a["gt_mm"] == b["gt_mm"]
            data.append(
                dict(
                    scene=name,
                    seq=a["seq"],
                    t=a["t"],
                    true_mm=a["gt_mm"],
                    legacy_mm=a.get("rim_mm"),
                    new_mm=b.get("rim_mm"),
                    legacy_error=a.get("error_mm"),
                    error=b.get("error_mm"),
                    reject=reject(b),
                    arc90=b.get("arc90"),
                    angle=b.get("angle"),
                )
            )
        common = [(x, y) for x, y in zip(old, new) if x["valid"] and y["valid"]]
        row = dict(
            scene=name,
            n=len(old),
            old=sum(x["valid"] for x in old),
            new=sum(x["valid"] for x in new),
            eligible=sum(not reject(x) for x in new),
            both=len(common),
        )
        for i, key in enumerate(("old", "new")):
            if common:
                err = np.asarray([x[i]["error_mm"] for x in common])
                row[key + "_median_mm"] = float(np.median(err))
                row[key + "_abs95_mm"] = float(np.percentile(abs(err), 95))
        summary.append(row)
    return data, summary


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    frames = list(field_data())
    fs = summarize(frames)
    assert sum(r["matched_archive"] for r in frames) == 44
    assert sum(r.get("target", 0.0) > 0.0 for r in frames) == 0
    p, ps = probes()
    print(ps)
    table(OUT / "old_camera.csv", frames)
    table(OUT / "probes.csv", p)
    save(OUT / "observation.json", dict(field=fs, probes=ps, frames=frames, checks=p))
