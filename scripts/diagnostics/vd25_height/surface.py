"""Read-only comparison of visible depth samples with fitted end heights.

The lower tail of the observed *surface* need not reach the lowest point of
the ring. No radius, fitted axis, joint state, or absolute FK is used to
produce this statistic. It must never act as a clearance command.
"""

import json
import numpy as np
import cv2
from paths import S, BASE, OUT, read, save, table
from rim_sensor import paper

Y, X = np.mgrid[:190, 120:520]
RAYS = np.stack([X, Y, np.ones_like(X)], -1)


def sample(image, z, meta, plane):
    region, edge = paper(image)
    camera = np.array(meta["T_base_camera"])
    k = np.array(meta["intrinsic_matrix"])
    normal = np.array(plane[:3])
    assert abs(np.linalg.norm(normal) - 1) < 0.001
    # Distance to the observed plane in the same image's camera coordinates.
    h = (
        (RAYS @ (np.linalg.inv(k)).T) @ (camera[:3, :3].T @ normal) * z + normal @ camera[:3, 3] + plane[3]
    ) * 1000
    valid = np.isfinite(h) & (z > 0.15) & (z < 1.2)
    mid = np.median(X[region > 0])
    floor = (
        valid
        & (cv2.dilate(region, np.ones((27, 27), np.uint8)) == 0)
        & (abs(Y - edge) < 55)
        & (abs(X - mid) < 110)
    )
    if floor.sum() < 400:
        raise ValueError("too little adjacent floor")
    result = dict(
        floor_n=int(floor.sum()),
        floor_p50=float(np.median(h[floor])),
        floor_abs_p90=float(np.percentile(abs(h[floor]), 90)),
        floor_share=float(np.mean(abs(h[floor]) <= 10)),
        edge=int(edge),
    )
    layers = {}
    for erosion in [4, 7]:
        eroded = cv2.erode(region, np.ones((2 * erosion + 1,) * 2, np.uint8)) > 0
        band = eroded & (Y >= edge - 20) & (Y <= edge)
        observed = band & valid
        layers[erosion] = observed
        if observed.sum() < 50 or observed.sum() < band.sum() * 0.35:
            raise ValueError("insufficient depth near end")
        result.update(
            {
                f"n{erosion}": int(observed.sum()),
                f"frac{erosion}": float(observed.sum() / band.sum()),
                f"p10_{erosion}": float(np.percentile(h[observed], 10)),
                f"p50_{erosion}": float(np.median(h[observed])),
            }
        )
    return result, dict(mask=layers[4], height=h, area=region, adjacent=floor)


def field_data(r):
    d = S.parent / r["release"].lower() / r["run"] / "vision/pairs" / f"{r['seq']:08d}"
    image = cv2.imread(str(d / "rear_raw.png"))[:190, 120:520]
    z = np.load(d / "depth_m.npy")[:190, 120:520]
    meta = read(d / "metadata.json")
    p = read(d / "packet.json")["rear"]
    assert meta["sequence"] == p["sequence"] == r["seq"]
    assert p["capture_timestamp"] == meta["capture_timestamp"]
    measured, layers = sample(image, z, meta, p["ground_plane_b"])
    return measured, layers, image


def check():
    baseline = read(OUT / "observation.json")
    sim = []
    for s in ("end", "recent", "longer", "shorter"):
        real = {r["seq"]: r["true_mm"] for r in baseline["checks"] if r["scene"] == s}
        for path in sorted((BASE / "probes" / s / "0").glob("*.npz")):
            with np.load(path) as f:
                d = json.loads(str(f["meta"]))
                seq = d["meta"]["sequence"]
                entry = dict(kind="sim", fixture=s, seq=seq, true_mm=real[seq])
                try:
                    v, _ = sample(f["image"], f["z"], d["meta"], d["plane"])
                    entry.update(v, difference=v["p10_4"] - real[seq])
                except ValueError as exc:
                    entry["why"] = str(exc)
            sim.append(entry)
    records = []
    for r in baseline["frames"]:
        if r["phase"] != "tracking":
            continue
        entry = dict(
            kind="historical",
            fixture=r["run"],
            seq=r["seq"],
            phase_s=r["t"],
            release=r["release"],
            cylinder_valid=r["new_valid"],
            fit=r.get("rim_mm"),
            accepted=r["eligible"],
        )
        try:
            v, _, _ = field_data(r)
            entry.update(v)
            if r["new_valid"]:
                entry["difference"] = v["p10_4"] - r["rim_mm"]
        except ValueError as exc:
            entry["why"] = str(exc)
        records.append(entry)
    assert len(records) == 82 and len(sim) == 240
    matched = [r for r in records if r["release"] == "R5R" and r["cylinder_valid"] and "p10_4" in r]

    def summarize(rows):
        fields = ("difference", "floor_p50", "floor_abs_p90", "p10_4", "p10_7", "fit", "n4", "frac4")
        d = dict(
            n=len(rows),
            below35=sum(r["p10_4"] < 35 for r in rows),
            below35_both=sum(max(r["p10_4"], r["p10_7"]) < 35 for r in rows),
            below0_fit=sum(r.get("fit") is not None and r["fit"] < 0 for r in rows),
        )
        for key in fields:
            values = [r[key] for r in rows if r.get(key) is not None]
            if values:
                d[key] = np.percentile(values, [5, 50, 95]).tolist()
        return d

    visible = [r for r in records if r["release"] == "R5R" and "p10_4" in r]
    out = dict(
        r5r=summarize(matched), r5r_all=summarize(visible), sim=summarize([r for r in sim if "p10_4" in r])
    )
    save(OUT / "surface.json", dict(summary=out, archive=records, sim=sim))
    table(OUT / "surface.csv", records + sim)
    print(out)
    return matched


if __name__ == "__main__":
    cv2.setNumThreads(1)
    check()
