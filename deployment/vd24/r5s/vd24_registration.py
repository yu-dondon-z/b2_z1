"""Rear RGB-D plane registration from static level-support observations.

No I/O, actuator or simulator dependencies. A plane does not establish yaw,
in-plane translation, the physical outlet, or whether any motion is safe.
"""

from dataclasses import dataclass
import numpy as np


def vec(x, shape):
    a = np.asarray(x, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("invalid finite array")
    return a


def norm(a):
    l = np.linalg.norm(a)
    if not np.isfinite(l) or l < 1.0e-8:
        raise ValueError("ill-conditioned normal")
    return a / l


def up(v):
    v = vec(v, (3,))
    if abs(np.linalg.norm(v) - 1) > 0.001 or v[2] < 0.90:
        raise ValueError("invalid upward direction")
    return norm(v)


def plane(p):
    p = vec(p, (4,))
    up(p[:3])
    if not 0.35 <= p[3] <= 0.75:
        raise ValueError("plane outside standing range")
    return p / np.linalg.norm(p[:3])


def extrinsic(T):
    T = vec(T, (4, 4))
    if not np.array_equal(T[3], [0.0, 0.0, 0.0, 1.0]) or np.linalg.norm(T[:3, 3]) > 0.85:
        raise ValueError("invalid transform")
    R = T[:3, :3]
    if np.max(abs(R.T @ R - np.eye(3))) > 1.0e-5 or np.linalg.det(R) < 0.9999:
        raise ValueError("invalid rotation")
    return T


def angle(v, w):
    return float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(v, w)), v @ w)))


def between(v, w):
    # Rodrigues' formula with a stable zero-angle case.
    v = up(v)
    w = up(w)
    x, y, z = np.cross(v, w)
    A = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + A + A @ A / (1.0 + v @ w)


def level(feet, gravity_up):
    p = vec(feet, (4, 3))
    n = up(gravity_up)
    heights = 0.032 - p @ n
    center = p.mean(0)
    a = p - center
    values, vectors = np.linalg.eigh(a.T @ a)
    v = vectors[:, 0] * np.sign(vectors[2, 0])
    if values[1] < 0.01 or np.ptp(heights) > 0.025 or angle(v, n) > 1.5:
        raise ValueError("uneven or uncertain foot support")
    return plane(np.r_[n, heights.min()]), float(angle(v, n))


def height_at(p, x=-1.12):
    return float(-(p[3] + p[0] * x) / p[2])


@dataclass(frozen=True)
class Registration:
    rotation: np.ndarray
    dz: float
    angle_deg: float
    delta_m: float
    frames: int

    def corrected(self, nominal):
        t = extrinsic(nominal).copy()
        t[:3, :3] = self.rotation @ t[:3, :3]
        t[2, 3] += self.dz
        return extrinsic(t)

    def reproject(self, nominal, rear):
        # New base point = R * old base point + shift.
        T = extrinsic(nominal)
        shift = self.corrected(T)[:3, 3] - self.rotation @ T[:3, 3]
        p = plane(rear)
        n = self.rotation @ p[:3]
        return np.r_[n, p[3] - n @ shift]


def register(nominal, samples):
    """Estimate only minimum rotation and vertical translation. No fixed angle bias."""
    t = extrinsic(nominal)[:3, 3]
    if len(samples) < 5:
        raise ValueError("need five independent static observations")
    stamps = vec([s[0] for s in samples], (len(samples),))
    if np.min(np.diff(stamps)) < 0.015 or stamps[-1] - stamps[0] < 0.6:
        raise ValueError("reused or unordered calibration frames")
    a = np.stack([plane(s[1]) for s in samples])
    b = np.stack([plane(s[2]) for s in samples])
    v = norm(np.median(a[:, :3], axis=0))
    w = norm(np.median(b[:, :3], axis=0))
    R = between(v, w)
    # The normal rotates about the optical center. Only its height is free.
    n = a[:, :3] @ R.T
    dz = (a[:, 3] - b[:, 3] + (a[:, :3] - n) @ t) / n[:, 2]
    angle_deg = angle(v, w)
    shift = float(np.median(dz))
    if (
        angle_deg > 12.0
        or abs(shift) > 0.06
        or np.ptp(dz) > 0.012
        or max(angle(x, v) for x in a[:, :3]) > 0.55
        or max(angle(x, w) for x in b[:, :3]) > 0.55
        or max(angle(x, y) for x, y in zip(n, b[:, :3])) > 0.55
    ):
        raise ValueError("unstable or out-of-range static geometry")
    delta = float(np.median([height_at(p) - height_at(q) for p, q in zip(a, b)]))
    return Registration(R, shift, angle_deg, delta, len(samples))
