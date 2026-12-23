"""Optional second width check when there is too little straight tube in view.

Check the top rows against the side of the finite cylinder, allowing the
projected end ellipse to trim either side. No relaxation of the depth tests.
"""

import numpy as np
from paths import HERE, OUT, B, digest
from scale_guard import Auxiliary, Checked, RADIUS
from sleeve import basis, unit, paper

# Fixed angular quadrature of the lateral surface.
theta = np.arange(512) * (2.0 * np.pi / 512)
UV = RADIUS * np.stack([np.cos(theta), np.sin(theta)], axis=1)


def clipped_width(K, c, a, mask, edge):
    rows = np.arange(1, int(edge * 0.52))
    if len(rows) < 10:
        raise ValueError("short outline")
    # Intersect each row of the image with parallel lines on the cylindrical
    # surface from the end ring back toward the holder. The far end is hidden.
    rim = c + UV @ basis(a, c).T
    norm = K[1, :] - rows[:, None] * K[2, :]
    denom = norm @ a
    if np.min(denom) < 0.12 * K[1, 1]:
        raise ValueError("foreshortened rim")
    along = -(norm @ rim.T) / denom[:, None]
    z = rim[:, 2] + along * a[2]
    valid = (along <= 0) & (along >= -0.45) & (z > 0.1)
    if valid.sum(1).min() < 150:
        raise ValueError("too little outline")
    u = ((rim @ K[0])[None, :] + along * (a @ K[0])) / np.maximum(0.1, z)
    pred = np.where(valid, u, -np.inf).max(1) - np.where(valid, u, np.inf).min(1)
    if not np.isfinite(pred).all() or pred.min() < 30:
        raise ValueError("invalid silhouette")
    measured = mask[rows].sum(1)
    difference = measured - pred
    return dict(
        width_mm=float(2.0e3 * RADIUS * np.mean(difference / pred)),
        width_deviation=float(difference.std()),
        width_rows=int(len(rows)),
        width_error=float(np.mean(difference)),
    )


class Extended(Checked):
    def read(self, meta, plane, image, depth):
        r = super().read(meta, plane, image, depth)
        r["outline"] = False
        if r.get("width_mm") is not None or r["angle"] > 2.0 or r["pixel"] > 1.6 or r["arc90"] > 1.9:
            return r
        H = np.asarray(meta["T_base_camera"], dtype=float)
        K = np.asarray(meta["intrinsic_matrix"], dtype=float)
        tip, axis = self.pose(meta)
        c = H[:3, :3].T @ (tip + 0.001 * r["vector_mm"] - H[:3, 3])
        a = unit(H[:3, :3].T @ axis)
        region, edge = paper(image)
        try:
            w = clipped_width(K, c, a, region, edge)
        except ValueError:
            return r
        if w["width_deviation"] <= 0.85:
            r.update(w, outline=True)
        return r


class OutlineCamera(Auxiliary):
    def __init__(self, mode="normal", early=True):
        super().__init__(mode, early)
        self.sensor = Extended()


if __name__ == "__main__":
    from tempfile import TemporaryDirectory
    import sys
    import torch
    from unittest.mock import patch
    import advanced
    import trial

    trial.check()
    tag, scene, index, offset, group, mode, roads = sys.argv[1:]
    assert tag == "outline1"
    original = trial.identity

    def identity(*args):
        result = original(*args)
        result["code"]["outline.py"] = digest(HERE / "outline.py")
        result["clipped_width"] = True
        return result

    with TemporaryDirectory() as build, torch.inference_mode(), patch.object(
        advanced, "weight", lambda _: OUT / "models/steady1"
    ), patch.object(advanced, "Auxiliary", OutlineCamera), patch.object(
        trial, "identity", identity
    ), advanced.context(
        tag
    ):
        engine = trial.ex.closed
        pipe = engine.load(B)
        advance = engine.rig.baseline.replay.native_filter(build)
        trial.run(pipe, advance, tag, scene, int(index), int(offset), group, mode, int(roads))
