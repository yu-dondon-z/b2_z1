"""Extrinsic, range and segmentation challenges using recorded RGB-D only.

Each 60-frame sequence is the same frozen policy motion across perturbations.
No input from a simulation state enters the image estimator or schedule.
"""

import json
import numpy as np
import cv2, torch
from collections import Counter
from paths import BASE, OUT, save, table
from assist import Agreement, Sleeve, perturb, reject
from check_rim import observed


def run(name, mode, reader, controller=Agreement):
    g = controller(True)
    readings = []
    for f in sorted((BASE / "probes" / name / "0").glob("*.npz")):
        with np.load(f) as f0:
            packet = json.loads(str(f0["meta"]))
            m, plane, z, im = packet["meta"], packet["plane"], f0["z"], f0["image"]
        seq = m["sequence"]
        z, im, aux = perturb(mode, seq, z, im, m)
        if mode in ("blur", "low_light"):
            im = cv2.GaussianBlur(im, (13, 13), 3.0) if mode == "blur" else (im * 0.26).astype(np.uint8)
        if mode.startswith("range"):
            z = z + 0.001 * int(mode[5:])
        if mode in ("top_cut", "cut_edge"):
            from rim_sensor import paper

            try:
                mask, edge = paper(im)
                if mode == "top_cut":
                    im[:8] = 50
                else:
                    im[edge - 10 :] = 70
            except ValueError:
                pass
        r = observed(reader, aux, plane, im, z)
        r.update(t=aux["capture_timestamp"], generation=aux["capture_generation"])
        if r["t"] != m["capture_timestamp"]:
            r.update(valid=False, reason="identity mismatch")
        g.sample(r)
        readings.append(
            dict(
                seq=seq,
                reason=reject(r),
                h=r.get("rim_mm"),
                b=r.get("bias_mm"),
                fit=r.get("fit_mm"),
                arc=r.get("arc90"),
                target=g.target,
                evidence=len(g.recent),
            )
        )
    assert len(readings) == 60
    seen = [r for r in readings if not r["reason"]]
    row = dict(
        name=name,
        mode=mode,
        total=len(readings),
        accepted=len(seen),
        peak=max(r["target"] for r in readings),
        active=sum(r["target"] > 0 for r in readings),
        bias=float(np.median([r["b"] for r in seen])) if seen else None,
        reasons=dict(Counter(r["reason"] for r in readings)),
    )
    return row, readings


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    reader = Sleeve()
    rows = []
    for name in ("longer", "end", "recent", "shorter"):
        for mode in (
            "normal",
            "missing",
            "noisy",
            "holes",
            "shift",
            "stale",
            "old_encoder",
            "near",
            "far",
            "blur",
            "low_light",
            "top_cut",
            "cut_edge",
            "range-10",
            "range-5",
            "range5",
            "range10",
        ):
            r, _ = run(name, mode, reader)
            rows.append(r)
        print(
            name,
            [(r["mode"], r["accepted"], round(r["peak"], 2)) for r in rows if r["name"] == name],
            flush=True,
        )
    table(OUT / "passive_challenges.csv", rows)
    save(OUT / "passive_challenges.json", rows)


if __name__ == "__main__":
    main()
