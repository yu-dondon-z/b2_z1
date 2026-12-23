"""Build a small offline-only library of invalid-depth masks and edge widths.

No positions, measured depths, poses, or policy outputs enter this library.
Only the second sensor branch is affected. The stored perturbations describe
an image degradation proxy, never a real measurement of a simulation state.
"""

import numpy as np
import cv2
from paths import OUT, S, read, save, digest, table, HERE
from rim_sensor import paper


def edges(im, region, edge):
    # For a Gaussian-blurred step, the 10--90% rise distance is 2.563 sigma.
    # Use both visible sides well above the ellipse. Interpolate locally only
    # across sufficiently contrasted monotonic edges.
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(float)
    estimates = []
    for row in range(4, int(0.55 * edge), 2):
        cols = np.flatnonzero(region[row])
        if len(cols) < 33:
            continue
        for col, side in ((cols[0], 1), (cols[-1], -1)):
            idx = col + side * np.arange(-14, 15)
            if idx.min() < 0 or idx.max() >= gray.shape[1]:
                continue
            v = gray[row, idx]
            low = np.median(v[:5])
            high = np.median(v[-5:])
            if high - low < 35:
                continue
            p = (v - low) / (high - low)
            if np.max(np.maximum.accumulate(p) - p) > 0.25:
                continue
            p = np.maximum.accumulate(p)
            a, b = np.interp([0.10, 0.90], p, np.arange(-14, 15))
            if -11 < a < b < 12 and b - a < 17:
                estimates.append((b - a) / 2.563103)
    return estimates


def build():
    lib = {}
    frames = []
    for r in read(OUT / "observation.json")["frames"]:
        if r["release"] != "R5R" or r["phase"] != "tracking":
            continue
        p = S.parent / "r5r" / r["run"] / "vision/pairs" / f"{r['seq']:08d}"
        im = cv2.imread(str(p / "rear_raw.png"))[:190, 120:520]
        z = np.load(p / "depth_m.npy", allow_pickle=False)[:190, 120:520]
        try:
            mask, edge = paper(im)
        except ValueError:
            continue
        err = edges(im, mask, edge)
        # For each source row store the footprint of the visible paper and
        # whether the corresponding depth sample was available.
        valid = (z > 0.15) & (z < 1.2) & np.isfinite(z)
        crop = mask[: edge + 1].astype(bool)
        x = np.where(crop)[1]
        m = crop[:, x.min() : x.max() + 1]
        v = valid[: edge + 1, x.min() : x.max() + 1]
        assert (m.sum(axis=1) > 0).all()
        lib[str(r["seq"])] = np.where(m, 1 + v.astype(np.int8), 0)
        frames.append(
            dict(
                seq=r["seq"],
                edge=edge,
                pixels=int(crop.sum()),
                fraction=float(v[m].mean()),
                sides=len(err),
                sigma=float(np.median(err)) if len(err) >= 4 else None,
                rgb=digest(p / "rear_raw.png"),
                depth=digest(p / "depth_m.npy"),
            )
        )
    assert len(frames) == 29
    root = OUT / "optics"
    root.mkdir(exist_ok=True)
    dest = root / "library.npz"
    if not dest.exists():
        np.savez_compressed(dest, **lib)
    with np.load(dest) as archive:
        assert archive.files == list(lib)
        for key in lib:
            assert np.array_equal(archive[key], lib[key])
    sigmas = [r["sigma"] for r in frames if r["sigma"] is not None]
    valid = [r["fraction"] for r in frames]
    summary = dict(
        sequences=[r["seq"] for r in frames],
        frames=len(frames),
        usable=len(sigmas),
        sigma=np.percentile(sigmas, [10, 50, 90]),
        fraction=np.percentile(valid, [10, 50, 90]),
        source=digest(HERE / "optical.py"),
        library=digest(dest),
    )
    summary["sigma_by_frame"] = {str(r["seq"]): r["sigma"] for r in frames}
    assert all(x is not None and 0.5 < x < 7 for x in summary["sigma_by_frame"].values())
    save(root / "meta.json", summary)
    table(OUT / "optics.csv", frames)
    print(summary)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    build()
