"""Auxiliary paper sleeve fit. Independent RGB and registered depth checks.
No robot transport, camera timing overrides, future data or simulated poses.
"""
from unittest.mock import patch

import cv2
import numpy as np

import study
import sleeve
from sleeve import basis, RADIUS
from outline import Extended, UV
from local_mask import correct


def fragment(image):
    """Extract one top-clipped component with a visible lower edge on both sides."""
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    th = float(np.median(g[:32:2, ::4])) + 16.0
    raw = cv2.morphologyEx(np.uint8(g > th), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, ids, stats, _ = cv2.connectedComponentsWithStats(raw)
    items = [(i, x, w, h) for i, (x, y, w, h, n) in enumerate(stats[1:], 1)
             if y == 0 and n >= 380 and w >= 22]
    if len(items) != 1:
        raise ValueError("no unique top segment")
    i, x, w, h = items[0]
    if not (2 <= x and x + w < g.shape[1] - 2 and 15 <= h <= 45 and 40 <= w <= 103):
        raise ValueError("short view envelope")
    mask = np.uint8(ids == i)
    widths = mask.sum(1)
    edge = np.flatnonzero(widths >= 8)[-1]
    if edge + 2 < h or np.min(widths[:max(3, h // 3)]) < 34:
        raise ValueError("broken short arc")
    if np.median(g[mask != 0]) < th + 14:
        raise ValueError("weak short arc")
    return mask, int(edge)


def anchored(points, prior):
    """When the shaft is foreshortened, estimate only two lateral translations.
    Orientation is constrained by encoder FK and cannot be inferred from this crop.
    Require consistent depth across both halves, not just a small fit residual.
    """
    if len(points) < 310 or not np.isfinite(points).all():
        raise ValueError("insufficient inner points")
    a = prior
    b = np.median(points, axis=0)
    b = b + (RADIUS - 0.003) * basis(a, b)[:, 0]
    for _ in range(8):
        B = basis(a, b)
        xy = (points - b) @ B
        r = np.linalg.norm(xy, axis=1)
        J = xy / np.maximum(1e-6, r[:, None])
        w = 1.0 / (1.0 + ((r - RADIUS) / 0.0012) ** 2)
        normal = (J.T * w) @ J
        if np.linalg.cond(normal) > 13:
            raise ValueError("insufficient lateral depth")
        step = np.linalg.solve(normal, (J.T * w) @ (r - RADIUS))
        b = b + B @ step
        if np.linalg.norm(step) < 2e-7:
            break
    delta = points - b
    t = delta @ a
    xy = delta @ basis(a, b)
    error = abs(np.linalg.norm(xy, axis=1) - RADIUS)
    keep = error < 0.0025
    sides = xy[keep, 1]
    if (keep.sum() < 290 or keep.mean() < .85 or np.median(error) > .00085
            or np.mean(sides > .005) < .19 or np.mean(sides < -.005) < .19
            or np.ptp(np.percentile(t[keep], [5, 95])) < .008):
        raise ValueError("weak anchored depth")
    return b, a, error, keep, 0.0


def partial_width(K, c, a, mask, edge):
    """Compare visible widths only where both projected sides can be observed."""
    rows = np.arange(1, min(20, int(.57 * edge) + 1))
    rim = c + UV @ basis(a, c).T
    n = K[1] - rows[:, None] * K[2]
    if (n @ a < .12 * K[1, 1]).any():
        raise ValueError("edge-on surface")
    u = -(n @ rim.T) / (n @ a)[:, None]
    z = rim[:, 2] + u * a[2]
    valid = (u <= 0) & (u >= -.45) & (z > .1)
    projected = ((rim @ K[0])[None, :] + u * (a @ K[0])) / np.maximum(.1, z)
    width = np.where(valid, projected, -np.inf).max(1) - np.where(valid, projected, np.inf).min(1)
    usable = (valid.sum(1) >= 115) & (width >= 34) & np.isfinite(width)
    if usable.sum() < 6:
        raise ValueError("insufficient side support")
    delta = mask[rows[usable]].sum(1).astype(float) - width[usable]
    return dict(width_mm=float(2000 * RADIUS * np.mean(delta / width[usable])),
                width_deviation=float(delta.std()), width_rows=int(usable.sum()),
                width_error=float(delta.mean()))


def short_view(sensor, meta, plane, image, depth):
    mask, edge = fragment(image)
    # The original validator also checks encoders, registered depth, extrinsics,
    # floor, units, shape, data type, motion envelope and the projected rim.
    # Each trial runs in a separate single-threaded inference process.
    axis = []
    def fit(p, a):
        v = anchored(p, a)
        axis.append(v)
        return v
    with patch.object(sleeve, "paper", lambda _: (mask, edge)), patch.object(sleeve, "fit_cylinder", fit):
        r = sleeve.Sleeve.read(sensor, meta, plane, image, depth)
    H = np.asarray(meta["T_base_camera"])
    K = np.asarray(meta["intrinsic_matrix"])
    tip, _ = sensor.pose(meta)
    c = H[:3, :3].T @ (tip + r["vector_mm"] * .001 - H[:3, 3])
    a = axis[0][1]
    w = partial_width(K, c, a, mask, edge)
    # Check only observed rows. No artificial pixels are added.
    if (r["pixel"] > 1.6 or r["arc90"] > 1.5 or r["arc50"] > .95 or
            r["fraction"] < .80 or w["width_deviation"] > .70 or
            not -.43 <= w["width_mm"] <= .70 or not 42 <= r["rim_mm"] <= 118
            or not -19 <= r["bias_mm"] <= 12):
        raise ValueError("short arc not independently supported")
    r.update(w, method="anchored", axis_source="encoder", outline=True)
    return r


class EarlySensor(Extended):
    def __init__(self, local=False):
        super().__init__()
        self.local = local

    def read(self, meta, plane, image, depth):
        if self.local:
            image = correct(image)[0]
        try:
            r = super().read(meta, plane, image, depth)
            r.update(method="full", axis_source="depth")
            return r
        except ValueError as exc:
            if str(exc) not in ("ambiguous or incomplete sleeve", "sleeve width", "short depth span"):
                raise
            try:
                return short_view(self, meta, plane, image, depth)
            except ValueError:
                raise exc from None
