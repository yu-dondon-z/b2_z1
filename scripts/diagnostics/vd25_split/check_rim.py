"""Sensor-only diagnostic with GT joined afterwards. Field records lack physical rim GT."""

from collections import Counter
import json
import numpy as np
import torch, cv2
from scores import read, WORK, m
from rim_sensor import Rim, B


def observed(sensor, meta, plane, im, z):
    out = dict(seq=meta["sequence"])
    try:
        data = sensor.read(meta, plane, im, z)
        out.update(data, valid=True)
    except ValueError as e:
        out.update(valid=False, reason=str(e))
    return out


def saved(sensor, name):
    p = WORK / "probe_closed" / name / "line1/offset_+0/long_00"
    t0 = read(p / "registration.json")["frames"][8]["t"] + read(p / "events.json")[0]["age"]
    gt = np.load(p / "contacts.npz")
    for f in sorted((WORK / "probes" / name / "0").glob("*.npz")):
        with np.load(f) as a:
            e = json.loads(str(a["meta"]))
            res = observed(sensor, e["meta"], e["plane"], a["image"], a["z"])
        t = e["t"] - t0
        nominal = 1.0e3 * np.interp(t, gt["t"], gt["gap"])
        res.update(t=t, source=name, gt_mm=float(nominal))
        if res["valid"]:
            res["error_mm"] = float(res["rim_mm"] - nominal)
        yield res


def field(sensor):
    from experiment import archive, S
    from check_installation import audit

    _, fitted = audit(archive.RUN, B)
    for seq, packet in read(S / "archive/packets.json").items():
        p = archive.RUN / "vision/pairs" / f"{int(seq):08d}"
        meta = read(p / "metadata.json")
        T = meta["T_base_camera"]
        meta.update(unregistered_T_base_camera=T, T_base_camera=fitted.corrected(T).tolist())
        assert meta["sequence"] == int(seq)
        im = cv2.imread(str(p / "rear_raw.png"))[:190, 120:520]
        z = np.load(p / "depth_m.npy", allow_pickle=False)[:190, 120:520]
        r = observed(sensor, meta, packet["ground_plane_b"], im, z)
        r.update(source="R5R")
        yield r


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    sensor = Rim()
    records = []
    for name in ("end", "recent", "longer", "shorter", "R5R"):
        data = list(field(sensor) if name == "R5R" else saved(sensor, name))
        records.extend(data)
        print(name, len(data), Counter(r.get("reason", "ok") for r in data))
        for k in ("rim_mm", "bias_mm", "error_mm", "fit_mm", "pixel"):
            vals = [r[k] for r in data if k in r]
            if vals:
                print(k, np.round(np.percentile(vals, [5, 50, 95]), 2))
    m.table(WORK / "depth_review.csv", records)
    (WORK / "depth_review.json").write_text(json.dumps(records, indent=1, default=lambda v: v.tolist()))
