"""Offline-only sensitivity of the image measurement. No command or policy calls.

Repeat a locked grid for old captures. No row of the sweep is selected to
fit archived hardware or used in any closed-loop controller.
"""

from collections import Counter
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import cv2
import numpy as np
import torch
from paths import OUT, S, B, read, save, table
from archives import audit
from check_rim import observed
from rim_sensor import paper as original_paper
from assist import reject
from stabilized import Settled
import sleeve
import scale_guard
import outline

OD = (50, 52, 54, 56, 58, 60, 62)
LEVELS = (8, 12, 16, 20, 24, 28)


def captures():
    active = [r for r in read(OUT / "observation.json")["frames"] if r["phase"] == "tracking"]
    current = None
    for r in active:
        root = S.parent / r["release"].lower() / r["run"]
        if root != current:
            current = root
            _, reg = audit(root, B)
        p = root / "vision/pairs" / f"{r['seq']:08d}"
        meta = read(p / "metadata.json")
        packet = read(p / "packet.json")["rear"]
        assert r["seq"] == meta["sequence"] == packet["sequence"]
        assert all(packet[k] == meta[k] for k in ["capture_timestamp", "capture_generation"])
        assert r["registered"]
        T = meta["T_base_camera"]
        meta.update(unregistered_T_base_camera=T, T_base_camera=reg.corrected(T).tolist())
        plane = reg.reproject(T, packet["ground_plane_b"])
        z = np.load(p / "depth_m.npy", allow_pickle=False)[:190, 120:520].copy()
        im = cv2.imread(str(p / "rear_raw.png"))[:190, 120:520].copy()
        yield r, meta, plane, im, z


@contextmanager
def hypothesis(outer_mm, margin):
    def threshold(im):
        lum = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        cutoff = np.median(lum[0:32:2, ::4]) + margin
        binary = (lum > cutoff).astype("uint8") * 255
        return original_paper(cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR))

    radius = outer_mm / 2000.0
    with ExitStack() as s:
        for module in (sleeve, scale_guard, outline):
            s.enter_context(patch.object(module, "RADIUS", radius))
            s.enter_context(patch.object(module, "paper", threshold))
        s.enter_context(patch.object(outline, "UV", outline.UV * (outer_mm / 56.0)))
        yield


def single(r):
    if not r["valid"]:
        return {}
    w = r.get("width_mm")
    return dict(
        arc_ok=r["arc90"] <= 2.50 and r["arc50"] <= 1.50,
        fit_ok=r["fit_mm"] <= 1.55 and r["pixel"] <= 2.5 and r["angle"] <= 4.5,
        height_ok=22 <= r["rim_mm"] <= 125,
        offset_ok=-52 <= r["bias_mm"] <= 15,
        width_support=w is not None and abs(w) <= 1.18,
    )


def run(records, od, margin, model):
    rows = []
    gates = {}
    with hypothesis(od, margin):
        for src, meta, plane, im, z in records:
            row = observed(model, meta, plane, im, z)
            why = reject(row)
            if od == 56 and margin == 16:
                assert why == src["new_reject"]
                if row["valid"]:
                    for k in ("rim_mm", "arc90", "angle", "pixel"):
                        assert abs(row[k] - src[k]) < 1.0e-6
            gate = gates.setdefault(src["run"], Settled())
            row.update(generation=meta["capture_generation"], t=meta["capture_timestamp"])
            gate.sample(row)
            checks = single(row)
            assert (not why) == bool(
                checks and all(checks[k] for k in ("arc_ok", "fit_ok", "height_ok", "offset_ok"))
            )
            rows.append(
                dict(
                    run=src["run"],
                    release=src["release"],
                    seq=src["seq"],
                    phase_s=src["t"],
                    outer_mm=od,
                    margin=margin,
                    fit=row["valid"],
                    reject=why,
                    passed=not why,
                    evidence=len(gate.recent),
                    requested=gate.target > 0.0 or gate.want != 0.0,
                    **checks,
                    **{
                        k: row.get(k)
                        for k in (
                            "arc90",
                            "arc50",
                            "rim_mm",
                            "width_mm",
                            "pixel",
                            "angle",
                            "bias_mm",
                            "fit_mm",
                        )
                    },
                )
            )
    return rows


def stats(rows):
    fits = [r for r in rows if r["fit"]]
    return dict(
        n=len(rows),
        fit=len(fits),
        passed=sum(r["passed"] for r in rows),
        requested=sum(r["requested"] for r in rows),
        longest=max(r["evidence"] for r in rows),
        below22=sum(r["rim_mm"] < 22 for r in fits),
        arc_only=sum(not r["arc_ok"] and r["fit_ok"] and r["height_ok"] and r["offset_ok"] for r in fits),
        **{
            k: sum(r[k] for r in fits)
            for k in ("arc_ok", "fit_ok", "height_ok", "offset_ok", "width_support")
        },
        arc90_median=float(np.median([r["arc90"] for r in fits])) if fits else None,
        causes=dict(Counter(r["reject"] or "accepted" for r in rows)),
    )


def main():
    records = list(captures())
    assert len(records) == 82
    model = outline.Extended()
    results = []
    full = []
    for od in OD:
        for margin in LEVELS:
            rows = run(records, od, margin, model)
            full.extend(rows)
            for label, subset in [("all", rows), ("R5R", [r for r in rows if r["release"] == "R5R"])]:
                d = dict(outer_mm=od, margin=margin, mask=label, **stats(subset))
                results.append(d)
    table(OUT / "sensitivity_frames.csv", full)
    table(OUT / "sensitivity.csv", results)
    cases = [x for x in results if x["mask"] == "all"]
    default = next(x for x in results if x["mask"] == "R5R" and x["outer_mm"] == 56 and x["margin"] == 16)
    d = dict(
        od=OD,
        levels=LEVELS,
        frames=len(records),
        hypotheses=len(cases),
        all_requested=sum(x["requested"] for x in cases),
        any_pass=sum(x["passed"] > 0 for x in cases),
        most_pass=max(x["passed"] for x in cases),
        longest=max(x["longest"] for x in cases),
        nominal_last=default,
    )
    save(OUT / "sensitivity.json", d)
    print(d)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    main()
