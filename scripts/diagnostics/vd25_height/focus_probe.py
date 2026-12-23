"""Controlled image-only comparisons on fixed strips, separate from the actor."""

import json
from collections import Counter
import numpy as np
import cv2
import torch
from paths import OUT, BASE, table, read
from transfer import Transfer
from assist import reject
from outline import Extended
from rim_sensor import paper
from check_rim import observed
from stabilized import Settled


def encode(original, gray, mask, cutoff):
    decision = (gray > cutoff) & (cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0)
    out = cv2.cvtColor(decision.astype("uint8") * 255, cv2.COLOR_GRAY2BGR)
    paper(out)
    return out


def trial(im, level=0.50, kind="plain"):
    rough, e = paper(im)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(float)
    bg = np.median(g[:32:2, ::4])
    inner = cv2.erode(rough, np.ones((19, 19), np.uint8))
    if inner.sum() < 50:
        raise ValueError("too little white interior")
    bright = np.median(g[inner > 0])
    if bright - bg < 35:
        raise ValueError("low contrast")
    if kind == "sharpen":
        g = g + (g - cv2.GaussianBlur(g, (0, 0), 3.5)) * 2
    if kind == "sides":
        band = np.clip((g - (bg + level * (bright - bg))) / (bright - bg), -1, 1)
        q = np.zeros_like(g)
        q[:-8] = g[8:]
        q[-8:] = bg
        adj = cv2.GaussianBlur(np.minimum(bg, q), (5, 5), 1.3)
        g = np.where(abs(band) < 0.55, g + (1 - level) * (bg - adj), g)
    if kind.startswith("restore"):
        sigma, reg = (float(x) for x in kind.split("_")[1:])
        # Bounded inverse response of the Gaussian in a short spatial filter.
        kernel = restore(sigma, reg)
        g = cv2.filter2D(g, -1, kernel)
    return encode(im, g, rough, bg + level * (bright - bg))


from functools import lru_cache


@lru_cache(None)
def restore(sigma, reg):
    u = np.fft.fftfreq(64) ** 2
    response = np.exp(-2 * np.pi * np.pi * sigma**2 * (u[:, None] + u[None, :]))
    filt = (1 + reg) * response / (response**2 + reg)
    k = np.fft.fftshift(np.fft.ifft2(filt).real)[17:48, 17:48]
    return k / k.sum()


def data(name, mode="defocus", index=0):
    gt = {(r["scene"], r["seq"]): r["true_mm"] for r in read(OUT / "observation.json")["checks"]}
    transfer = Transfer(index)
    for f in sorted((BASE / "probes" / name / "0").glob("*.npz")):
        with np.load(f) as a:
            v = json.loads(str(a["meta"]))
            meta, plane, z, im = v["meta"], v["plane"], a["z"], a["image"]
        seq = meta["sequence"]
        if mode != "normal":
            z, im, meta = transfer.apply(mode, seq, z, im, meta)
        yield meta, plane, im, z, gt[name, seq]


def run(rows, fn):
    camera = Extended()
    gate = Settled()
    readings = []
    why = Counter()
    count = 0
    for m, plane, im, z, actual in rows:
        try:
            x = observed(camera, m, plane, fn(im), z)
        except ValueError as e:
            x = dict(seq=m["sequence"], valid=False, reason=str(e))
        x.update(t=m["capture_timestamp"], generation=m["capture_generation"])
        gate.sample(x)
        why[reject(x)] += 1
        if gate.target > 0 or gate.want != 0:
            count += 1
        if not reject(x):
            readings.append(abs(x["rim_mm"] - actual))
    return dict(
        samples=len(rows),
        passed=len(readings),
        requested=count,
        err95=float(np.percentile(readings, 95)) if readings else None,
        peak=max(readings, default=None),
        reasons=dict(why),
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    output = []
    for fixture in ("end", "recent"):
        records = list(data(fixture))
        for method, levels in [
            ("raw", [0]),
            ("plain", [0.40, 0.45, 0.50, 0.55]),
            ("sides", [0.45, 0.50]),
            ("sharpen", [0.40, 0.45, 0.50]),
            ("restore_3.4_0.01", [0.40, 0.45, 0.5]),
            ("restore_3.5_0.003", [0.4, 0.45, 0.50]),
            ("restore_3.7_0.001", [0.45, 0.50]),
        ]:
            for level in levels:
                result = run(records, lambda x: x if method == "raw" else trial(x, level, method))
                output.append(dict(scene=fixture, method=method, level=level, **result))
                print(
                    fixture,
                    method,
                    level,
                    result["passed"],
                    result["requested"],
                    round(result["err95"] or 0, 2),
                    flush=True,
                )
    table(OUT / "logs/optics_sweep.csv", output)
