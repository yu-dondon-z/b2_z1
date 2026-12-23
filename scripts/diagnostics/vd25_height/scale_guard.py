"""Bias checks independent of the local cylinder residual, offline only."""

import numpy as np
from sleeve import Sleeve, unit, basis, paper, RADIUS


def silhouette(im, K, b, a):
    # The two limiting planes through the optical center are tangent to a
    # cylinder. Their intersection with image rows gives the projected OD.
    region, edge = paper(im)
    B = basis(a, b)
    d = float(B[:, 0] @ b)
    ratio = RADIUS / d
    if not 0.0 < ratio < 0.8:
        raise ValueError("invalid radial support")
    normals = ratio * B[:, 0] + np.array([-1.0, 1.0])[:, None] * np.sqrt(1 - ratio**2) * B[:, 1]
    lines = normals @ np.linalg.inv(K)
    if np.min(abs(lines[:, 0])) < 1.0e-7:
        raise ValueError("side projection unreliable")
    # Only use rows before the start of the lower ellipse. From the center
    # of its rim the closest side tangency is at almost the same image row.
    v = float((K[1] @ b) / (K[2] @ b))
    end = min(int(0.5 * edge), int(v) - 3)
    if end < 8:
        return dict(width_mm=None, width_rows=0)
    rows = np.arange(1, end)
    xx = -(lines[:, 1:2] * rows + lines[:, 2:3]) / lines[:, 0:1]
    predicted = abs(xx[1] - xx[0])
    actual = region[rows].sum(1)
    err = actual - predicted
    if not np.isfinite(err).all() or np.min(predicted) < 15:
        raise ValueError("width geometry invalid")
    return dict(
        width_error=float(np.mean(err)),
        width_mm=float(np.mean(err / predicted) * 2 * RADIUS * 1.0e3),
        width_rows=int(len(rows)),
        width_deviation=float(np.std(err)),
    )


class Checked(Sleeve):
    def read(self, meta, plane, image, depth):
        result = super().read(meta, plane, image, depth)
        H = np.asarray(meta["T_base_camera"], dtype=float)
        K = np.asarray(meta["intrinsic_matrix"], dtype=float)
        tip, axis = self.pose(meta)
        end = tip + 0.001 * result["vector_mm"]
        c = H[:3, :3].T @ (end - H[:3, 3])
        a = unit(H[:3, :3].T @ axis)
        result.update(silhouette(image, K, c, a))
        return result


from assist import Agreement, Camera


class Guarded(Agreement):
    """Use the independent width estimate only as a veto, never as a new setpoint."""

    def sample(self, row):
        super().sample(row)
        if self.target <= 0.0:
            return
        widths = [r["width_mm"] for r in self.recent if r.get("width_mm") is not None]
        minimum = 1 if len(self.recent) == 3 else 2
        if len(widths) < minimum:
            self.block = "insufficient side view"
        elif (
            not np.isfinite(widths).all()
            or not -0.50 <= np.median(widths) <= 0.89
            or max(abs(w) for w in widths) > 1.18
        ):
            self.block = "diameter and depth disagree"
        elif self.bias <= -22.0 or row["rim_mm"] < 26.0:
            self.block = "low or displaced end"
        else:
            self.target = min(self.target, max(0.0, (22.0 + self.bias) / 13.0))
            return
        self.target = 0.0


class Auxiliary(Camera):
    def __init__(self, mode="normal", early=True):
        super().__init__(mode, early)
        self.gate = Guarded(early)
        self.sensor = Checked()
