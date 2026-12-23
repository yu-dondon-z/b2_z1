"""Offline-only selective leg input relaxation using measured joint/IMU observations."""

import numpy as np


class Recovery:
    def __init__(self, legs, dwell, ramp, release):
        self.chains = legs.chains
        self.dwell, self.ramp, self.release = dwell, ramp, release
        self.reset()

    def reset(self):
        self.last = None
        self.since = [None, None]
        self.activation = 0.0
        self.hold = -1.0
        self.events = 0

    def heights(self, q, n):
        xyz = []
        for chain in self.chains:
            R, p = np.eye(3), np.zeros(3)
            for offset, fixed, index, axis in chain:
                p = p + R @ offset
                R = R @ fixed
                if index is not None:
                    angle = q[index]
                    c, s = np.cos(angle), np.sin(angle)
                    if axis[0] == 1:
                        R = R @ np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
                    else:
                        R = R @ np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
            xyz.append(p @ n)
        return np.array(xyz) - min(xyz)

    def step(self, t, q, n):
        if self.last is None or not 0 < t - self.last < 0.05:
            self.reset()
        dt = 0.0 if self.last is None else t - self.last
        self.last = t
        if t < 2.0:
            return 0.0
        heights = self.heights(q, n)
        for k, (a, b) in enumerate(((0, 3), (1, 2))):
            if max(heights[a], heights[b]) > 0.010:
                self.since[k] = None
            elif self.since[k] is None:
                self.since[k] = t
            elif t - self.since[k] >= self.dwell:
                if self.hold < t:
                    self.events += 1
                self.hold = t + self.release
        self.activation = np.clip(
            self.activation + (1.0 if self.hold >= t else -1.0) * dt / self.ramp, 0.0, 1.0
        )
        return self.activation**2 * (3.0 - 2.0 * self.activation)
