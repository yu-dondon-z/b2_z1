"""Extra offline-only check of a white, 56 mm diameter paper sleeve.

Only uses aligned depth, colour, measured joint angles, corrected extrinsic
and the accepted rear floor. It cannot observe a protruding inner nozzle.
"""

from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from velocity import Velocity

B = Path(__file__).resolve().parents[3] / "outputs/vd24_board/r5s_20261222/offline/vd24_pc4_20261222_r5s"
sys.path.append(str(B))
from vd24_tool_audit import end_center

RADIUS = 0.028


def paper(image):
    # Use luminance, so the original R5S cool cast is not mandatory.
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    limit = float(np.median(g[0:32:2, ::4])) + 16.0
    light = (g > limit).astype("uint8")
    light = cv2.morphologyEx(light, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, ids, stats, _ = cv2.connectedComponentsWithStats(light)
    accepted = []
    for i, (x, y, w, h, n) in enumerate(stats[1:], 1):
        if (
            y == 0
            and 0 < x
            and x + w < g.shape[1]
            and 32 <= w <= 116
            and 27 <= h < g.shape[0] - 1
            and n >= 870
        ):
            accepted.append(i)
    if len(accepted) != 1:
        raise ValueError("ambiguous or incomplete sleeve")
    i = accepted[0]
    region = (ids == i).astype(np.uint8)
    edge = np.flatnonzero(region.sum(1) >= 8)[-1]
    widths = region[2 : int(0.6 * edge)].sum(1)
    if edge < 26 or not len(widths) or np.percentile(widths, 10) < 32 or np.percentile(widths, 90) > 105:
        raise ValueError("sleeve width")
    return region, int(edge)


class Rim:
    def __init__(self):
        self.fk = Velocity(np.zeros(18)).double()

    @torch.inference_mode()
    def pose(self, meta):
        if meta["arm_joint_names"] != [f"joint{i}" for i in range(1, 7)]:
            raise ValueError("unexpected axis order")
        if abs(meta["arm_encoder_timestamp"] - meta["capture_timestamp"]) > 0.04:
            raise ValueError("stale joint positions")
        x = torch.zeros((1, 18), dtype=torch.float64)
        x[0, [8, 13, 14, 15, 16, 17]] = torch.as_tensor(meta["arm_joint_positions_rad"], dtype=x.dtype)
        p, _, a = self.fk.arm_kinematics(x, x * 0.0)
        return p[0].numpy(), a[0].numpy()

    def read(self, meta, plane, image, depth):
        if (
            not meta.get("depth_aligned_to_rgb")
            or meta.get("depth_unit_m") != 1.0
            or np.any(meta.get("distortion_coefficients", []))
            or meta.get("camera_name") != "rear_d435i"
            or "unregistered_T_base_camera" not in meta
        ):
            raise ValueError("unregistered depth")
        if image.shape[:2] != (190, 400) or depth.shape != image.shape[:2]:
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
            0.999 < np.linalg.norm(plane[:3]) < 1.001 and plane[2] > 0.94 and K[0, 0] > 0 and K[1, 1] > 0
        ):
            raise ValueError("invalid floor or focal length")
        tip, axis = self.pose(meta)
        if not np.isfinite(tip).all():
            raise ValueError("invalid joints")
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
        rays = np.column_stack([x, y, np.ones(len(x))]) @ np.linalg.inv(K).T
        pts = z[:, None] * rays
        # The nominal Z1 orientation constrains a short visible arc. Solve only
        # for the two perpendicular translations of the fixed-radius axis.
        a = H[:3, :3].T @ axis
        if a[2] < 0.30:
            raise ValueError("tilted sleeve")
        front = np.median(pts, axis=0)
        sx = front - a * (a @ front)
        sx /= max(1e-8, np.linalg.norm(sx))
        sy = np.cross(a, sx)
        basis = np.stack([sx, sy], 1)
        xy = pts @ basis
        mid = np.median(xy, axis=0)
        center = mid + [RADIUS - 0.003, 0.0]
        for _ in range(6):
            diff = center - xy
            r = np.linalg.norm(diff, axis=1)
            err = r - RADIUS
            jac = diff / np.maximum(r[:, None], 1.0e-5)
            weighted = jac.T / (1.0 + (err / 0.002) ** 2)
            move = np.linalg.solve(weighted @ jac + np.eye(2) * 0.001, weighted @ err)
            center -= move
            if np.linalg.norm(move) < 1.0e-6:
                break
        residual = abs(np.linalg.norm(center - xy, axis=1) - RADIUS)
        keep = residual < 0.004
        if keep.sum() < 270 or keep.mean() < 0.72 or np.median(residual) > 0.002:
            raise ValueError("poor depth cylinder fit")
        along = pts[keep] @ a
        if np.ptp(np.percentile(along, [8, 92])) < 0.022:
            raise ValueError("short depth span")
        b = basis @ center + np.median(along) * a
        # Last robust paper row, not the nearest depth sample at the edge.
        c = end_center(K, b, a, edge + 0.5, RADIUS)
        if not -0.010 < np.percentile((c - pts[keep]) @ a, 3) < 0.09:
            raise ValueError("rim outside depth support")
        rows = np.arange(4, int(0.6 * edge))
        profile = region[rows].astype(float)
        px = 120 + (profile @ np.arange(400)) / np.maximum(1.0, profile.sum(1))
        t = (rows * b[2] - K[1] @ b) / (K[1] @ a - rows * a[2])
        centers = b[None, :] + t[:, None] * a
        predicted = (centers @ K[0]) / centers[:, 2]
        pix = float(np.median(abs(predicted - px)))
        if pix > 5.0:
            raise ValueError("image and cylinder disagree")
        end = H[:3, :3] @ c + H[:3, 3]
        off = end - tip
        if np.linalg.norm(off) > 0.078 or abs(off[1]) > 0.051:
            raise ValueError("outside nominal envelope")
        rim = plane[:3] @ end + plane[3] - RADIUS * np.sqrt(max(0.0, 1.0 - (plane[:3] @ axis) ** 2))
        if not -0.002 < rim < 0.180:
            raise ValueError("implausible rim")
        return dict(
            row=edge,
            n=int(keep.sum()),
            fit_mm=float(np.median(residual) * 1e3),
            pixel=pix,
            rim_mm=float(rim * 1e3),
            bias_mm=float(plane[:3] @ off * 1e3),
            vector_mm=off * 1e3,
        )
