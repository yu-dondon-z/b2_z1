"""Measure a visible cylindrical paper end. Only registered RGB-D and encoders.

The auxiliary estimate is of the sleeve. It cannot detect an inner outlet hidden
by the paper. This module has no simulator, actuator or deployment interface.
"""

import numpy as np
import cv2
from rim_sensor import Rim, paper, RADIUS, end_center


def unit(x):
    n = np.linalg.norm(x)
    if not np.isfinite(n) or n < 1e-7:
        raise ValueError("ambiguous projection")
    return x / n


def basis(axis, p):
    x = unit(p - axis * (axis @ p))
    return np.column_stack([x, np.cross(axis, x)])


def fit_cylinder(points, prior):
    """Robust orthogonal least squares, also fitting the two axis angles.
    Center the Jacobian about the middle of the observations so a short arc
    cannot masquerade as precise information about the viewing angle.
    """
    a = prior.copy()
    front = np.median(points, axis=0)
    b = front + (RADIUS - 0.003) * basis(a, front)[:, 0]
    for _ in range(10):
        B = basis(a, b)
        # The width is constrained by the known radius, axial position is a gauge.
        d = points - b
        t = d @ a
        xy = d @ B
        r = np.linalg.norm(xy, axis=1)
        residual = r - RADIUS
        J = -xy / np.maximum(1e-5, r[:, None])
        J = np.column_stack([J, J * t[:, None]])
        weights = 1.0 / (1.0 + (residual / 0.0018) ** 2)
        H = (J.T * weights) @ J
        rhs = (J.T * weights) @ residual
        # Dampen directions that are weakly observable under foreshortening.
        reg = len(r) * 0.000007
        H += np.diag([1.0e-3, 1.0e-3, reg, reg])
        rhs[2:] += reg * (B.T @ (a - prior))
        step = np.linalg.solve(H, rhs)
        b -= B @ step[:2]
        a = unit(a - B @ step[2:])
        if np.linalg.norm(step[:2]) < 5.0e-7 and np.linalg.norm(step[2:]) < 1.0e-5:
            break
    delta = points - b
    t = delta @ a
    err = abs(np.linalg.norm(delta - t[:, None] * a, axis=1) - RADIUS)
    keep = err < 0.004
    if keep.sum() < 270 or keep.mean() < 0.72 or np.median(err) > 0.002:
        raise ValueError("poor depth cylinder fit")
    if np.ptp(np.percentile(t[keep], [8, 92])) < 0.022:
        raise ValueError("short depth span")
    angle = np.degrees(np.arccos(np.clip(a @ prior, -1, 1)))
    if angle > 6.0:
        raise ValueError("axis and encoder disagree")
    return b, a, err, keep, float(angle)


def contour(K, center, axis, region):
    """Verify the curvature of the projected lower arc at independent columns."""
    # Points in the fitted end plane project to a conic. At one fixed u, the
    # larger v of the two intersections is the expected last paper pixel.
    u0 = (K[0] @ center) / center[2]
    cols = np.arange(
        int(np.ceil(u0 - 0.80 * K[0, 0] * RADIUS / center[2])),
        int(np.floor(u0 + 0.80 * K[0, 0] * RADIUS / center[2])) + 1,
    )
    if cols.size < 16 or cols.min() < 120 or cols.max() >= 520:
        raise ValueError("rim clipped laterally")
    B = basis(axis, center)
    n = K[0] - cols[:, None] * K[2]
    proj = n @ B
    foot = -((n @ center) / (proj**2).sum(1))[:, None] * proj
    dist2 = RADIUS**2 - (foot**2).sum(1)
    if dist2.min() <= 0:
        raise ValueError("rim projection degenerate")
    perp = np.column_stack([-proj[:, 1], proj[:, 0]]) * np.sqrt(dist2 / (proj**2).sum(1))[:, None]

    def line(xy):
        xyz = center + xy @ B.T
        return (xyz @ K[1]) / xyz[:, 2]

    v = np.maximum(line(foot + perp), line(foot - perp))
    pixels = region[:, cols - 120]
    actual = np.max((np.arange(region.shape[0])[:, None] + 0.5) * pixels, axis=0)
    diff = abs(actual - v)
    return float(np.percentile(diff, 90)), float(np.median(diff)), float(u0)


class Sleeve(Rim):
    """Identical input contract and radius as VD25 depth1, with geometric vetoes."""

    def read(self, meta, plane, image, depth):
        if (
            not meta.get("depth_aligned_to_rgb")
            or meta.get("depth_unit_m") != 1.0
            or np.any(meta.get("distortion_coefficients", []))
            or meta.get("camera_name") != "rear_d435i"
            or "unregistered_T_base_camera" not in meta
        ):
            raise ValueError("unregistered depth")
        if image.shape != (190, 400, 3) or image.dtype != np.uint8 or depth.shape != (190, 400):
            raise ValueError("wrong depth crop")
        H = np.asarray(meta["T_base_camera"], dtype=float)
        K = np.asarray(meta["intrinsic_matrix"], dtype=float)
        plane = np.asarray(plane, dtype=float)
        if (
            H.shape != (4, 4)
            or K.shape != (3, 3)
            or plane.shape != (4,)
            or not np.isfinite(np.r_[H.ravel(), K.ravel(), plane]).all()
        ):
            raise ValueError("invalid geometry")
        if not (
            0.999 < np.linalg.norm(plane[:3]) < 1.001
            and plane[2] > 0.94
            and 200 < K[0, 0] < 1500
            and 200 < K[1, 1] < 1500
            and np.allclose(K[2], [0, 0, 1])
            and np.allclose(H[3], [0, 0, 0, 1])
            and np.allclose(H[:3, :3].T @ H[:3, :3], np.eye(3), atol=1e-5)
            and np.linalg.det(H[:3, :3]) > 0
        ):
            raise ValueError("invalid floor or intrinsics")
        if not np.isfinite([meta["arm_encoder_timestamp"], meta["capture_timestamp"]]).all() or np.shape(
            meta["arm_joint_positions_rad"]
        ) != (6,):
            raise ValueError("invalid encoder")
        tip, prior = self.pose(meta)
        if not np.isfinite(tip).all():
            raise ValueError("invalid joints")
        prior = unit(H[:3, :3].T @ prior)
        if prior[2] < 0.30:
            raise ValueError("tilted sleeve")
        region, edge = paper(image)
        valid = cv2.erode(region, np.ones((7, 7), np.uint8))
        y, x = np.nonzero(valid)
        inner = (y >= 3) & (y < edge - 4)
        y, x = y[inner], x[inner]
        z = depth[y, x]
        good = (z > 0.15) & (z < 1.2) & np.isfinite(z)
        if good.sum() < 310 or good.mean() < 0.62:
            raise ValueError("depth holes")
        x, y, z = x[good] + 120, y[good], z[good]
        points = np.column_stack([x, y, np.ones(len(x))]) @ np.linalg.inv(K).T * z[:, None]
        b, a, residual, keep, angle = fit_cylinder(points, prior)
        c = end_center(K, b, a, edge + 0.5, RADIUS)
        if not -0.010 < np.percentile((c - points[keep]) @ a, 3) < 0.09:
            raise ValueError("rim outside depth support")
        rows = np.arange(4, int(0.6 * edge))
        profile = region[rows].astype(float)
        px = 120 + (profile @ np.arange(400)) / np.maximum(1.0, profile.sum(1))
        t = (rows * b[2] - K[1] @ b) / (K[1] @ a - rows * a[2])
        centers = b[None, :] + t[:, None] * a
        pix = float(np.median(abs(centers @ K[0] / centers[:, 2] - px)))
        if not pix <= 5.0:
            raise ValueError("image and cylinder disagree")
        arc90, arc50, u0 = contour(K, c, a, region)
        end = H[:3, :3] @ c + H[:3, 3]
        axis = H[:3, :3] @ a
        off = end - tip
        if np.linalg.norm(off) > 0.078 or abs(off[1]) > 0.051:
            raise ValueError("outside nominal envelope")

        # Keep low and negative values in passive logs. Never interpret a
        # negative estimate as measured contact. Eligibility is checked later.
        def edge_height(p, d):
            return plane[:3] @ p + plane[3] - RADIUS * np.sqrt(max(0.0, 1.0 - (plane[:3] @ d) ** 2))

        rim = edge_height(end, axis) * 1000
        bias = rim - edge_height(tip, H[:3, :3] @ prior) * 1000
        values = dict(
            row=edge,
            n=int(keep.sum()),
            fit_mm=float(np.median(residual) * 1e3),
            pixel=pix,
            rim_mm=float(rim),
            bias_mm=float(bias),
            vector_mm=off * 1e3,
            arc90=arc90,
            arc50=arc50,
            angle=angle,
            u0=u0,
            fraction=float(good.mean()),
        )
        if not all(np.isfinite(v).all() for v in values.values()):
            raise ValueError("nonfinite fit")
        return values
