"""Read-only check of the visible white tube in archived, aligned rear RGB-D.

This module estimates the end of a paper-wrapped cylinder. The actual outlet
may protrude beyond it. It has no motion interface or calibration writer.
"""

import numpy as np
import cv2
from scipy.optimize import least_squares


def unit(v):
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm < 1.0e-8:
        raise ValueError("degenerate axis")
    return v / norm


def degrees(a, b):
    return float(np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1.0, 1.0))))


def component(im):
    if im is None or im.shape != (480, 640, 3) or im.dtype != np.uint8:
        raise ValueError("expected rear BGR 640 x 480")
    # These data use a white paper sleeve, cool light and dark tiles.
    crop = im[:265, 65:600].astype(np.int16)
    brightness = crop.mean(axis=2)
    limit = np.clip(np.median(brightness[:40]) + 11.0, 97.0, 130.0)
    mask = (brightness > limit) & (crop[:, :, 0] - crop[:, :, 2] > 13)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    candidates = []
    for j in range(1, n):
        x, y, w, h, area = stats[j]
        if (
            y == 0
            and 0 < x
            and x + w < mask.shape[1]
            and 33 <= w <= 130
            and 52 <= h < mask.shape[0]
            and area > 1200
        ):
            candidates.append(j)
    if len(candidates) != 1:
        raise ValueError("white tube absent, ambiguous or too short")
    j = candidates[0]
    x, y, w, h, area = stats[j]
    region = np.zeros(im.shape[:2], dtype=np.uint8)
    region[: mask.shape[0], 65:600] = labels == j
    yy, xx = np.nonzero(region)
    rows = np.arange(3, int(h * 0.67))
    left = np.array([np.where(region[row])[0].min() for row in rows])
    right = np.array([np.where(region[row])[0].max() for row in rows])
    widths = right - left
    if np.percentile(widths, 10) < 32 or np.percentile(widths, 90) > 106:
        raise ValueError("tube edges not reliable")
    center = (left + right) * 0.5
    line = np.polyfit(rows, center, 1)
    if np.percentile(abs(center - np.polyval(line, rows)), 90) > 2.0:
        raise ValueError("ambiguous centreline")
    # Last robust paper row, not the lowest depth return near a shiny edge.
    edge = int(np.max(np.where(np.bincount(yy) >= 6)[0]))
    return region, edge, line


def end_center(K, point, axis, row, radius):
    n = K[1] - row * K[2]
    h = n @ axis
    if h < 0.12 * K[1, 1]:
        raise ValueError("end is nearly parallel to viewing ray")
    c = point + axis * ((-radius * np.linalg.norm(n - h * axis) - n @ point) / h)
    if c[2] <= radius + 0.1 or c[2] > 1.3:
        raise ValueError("rim outside visible depth range")
    return c


def estimate(im, depth, meta, radius=0.028):
    if (
        depth.shape != (480, 640)
        or not meta.get("depth_aligned_to_rgb")
        or meta.get("depth_unit_m") != 1.0
        or np.any(meta.get("distortion_coefficients", []))
        or not 0.020 <= radius <= 0.04
    ):
        raise ValueError("unsupported rear depth format")
    K = np.asarray(meta["intrinsic_matrix"], dtype=float)
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("bad camera intrinsics")
    region, row, line = component(im)
    y, x = np.nonzero(cv2.erode(region, np.ones((9, 9), np.uint8)))
    mask = (y < row - 10) & (y >= 4)
    x, y = x[mask], y[mask]
    z = depth[y, x]
    good = (z > 0.15) & (z < 1.2) & np.isfinite(z)
    if good.sum() < 420 or np.mean(good) < 0.55:
        raise ValueError("depth holes on tube")
    x, y, z = x[good], y[good], z[good]
    # Estimate a depth trend through inner strips, reject mixed floor pixels.
    bins = np.arange(4, row - 10, 5)
    band = np.array(
        [
            (np.median(y[sel]), np.median(z[sel]))
            for sel in [(y >= k) & (y < k + 5) & (abs(x - np.polyval(line, y)) < 10) for k in bins]
            if sel.sum() >= 12
        ]
    )
    if len(band) < 6:
        raise ValueError("depth strips insufficient")
    a, b = np.triu_indices(len(band), 1)
    slope = np.median((band[a, 1] - band[b, 1]) / (band[a, 0] - band[b, 0]))
    origin = np.median(band[:, 1] - slope * band[:, 0])
    sel = abs(z - (origin + y * slope)) < 0.026
    if (
        sel.sum() < 380
        or np.mean(sel) < 0.55
        or np.percentile(z[sel], 90) - np.percentile(z[sel], 10) < 0.037
    ):
        raise ValueError("depth not longitudinally supported")
    x, y, z = x[sel], y[sel], z[sel]
    xyz = np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(K).T * z[:, None]
    center = np.median(xyz, axis=0)
    axis = np.linalg.eigh((xyz - center).T @ (xyz - center))[1][:, -1]
    if axis[2] < 0:
        axis = -axis
    if axis[2] < 0.35:
        raise ValueError("depth direction uncertain")
    ray = unit(center)
    b = center + radius * unit(ray - axis * (ray @ axis))
    uv0 = axis[:2] / axis[2]
    start = np.r_[b[:2] + uv0 * (center[2] - b[2]), uv0]

    def decode(par):
        return unit(np.r_[par[2:], 1.0]), np.r_[par[:2], center[2]]

    def res(par):
        u, c = decode(par)
        d = xyz - c
        return np.linalg.norm(d - (d @ u)[:, None] * u, axis=1) - radius

    sol = least_squares(res, start, loss="soft_l1", f_scale=0.0015, max_nfev=40)
    u, b = decode(sol.x)
    err = np.median(abs(sol.fun))
    if not sol.success or err > 0.0035 or u[2] < 0.35:
        raise ValueError("depth cylinder rejected")
    c = end_center(K, b, u, row, radius)
    if not -0.015 < np.percentile((c - xyz) @ u, 2) < 0.18:
        raise ValueError("end beyond fitted cylinder")

    # Independent check on the transverse centre using the segmented pixels.
    def mid(v):
        return b + u * ((v * b[2] - K[1] @ b) / (K[1] @ u - v * u[2]))

    rows = np.linspace(6, 0.6 * row, 8)
    xx = np.array([(K[0] @ mid(y)) / mid(y)[2] for y in rows])
    pix = float(np.median(abs(xx - np.polyval(line, rows))))
    if pix > 5.0:
        raise ValueError("depth and RGB disagree")
    return dict(
        axis_c=u,
        end_c=c,
        point_c=b,
        row=row,
        points=len(xyz),
        residual_mm=err * 1000.0,
        reprojection_px=pix,
    )
