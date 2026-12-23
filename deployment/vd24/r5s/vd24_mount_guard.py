"""R5S adds a separate camera check for the fitted sleeve model. Keep every R5R check."""

import numpy as np
from live_geometry import REAR_CAMERA_CENTER_B, REAR_CAMERA_HALF_M
from vd24_cycle import WalkingGuard

# Derived from the R5R white sleeve. These are simulation hypotheses in link06,
# not a replacement URDF or a calibrated outlet.
SLEEVE_END_M = np.array([0.774, 0.025, -0.262])
DOWN, SIDE = np.deg2rad([24.0, 1.5])
SLEEVE_AXIS = np.array([np.cos(DOWN) * np.cos(SIDE), np.sin(SIDE), -np.sin(DOWN) * np.cos(SIDE)])
SLEEVE_LENGTH_M = 1.10
SLEEVE_RADIUS_M = 0.028
STATIONS = np.linspace(0.0, SLEEVE_LENGTH_M, 33)[:, None]
COVER_M = np.hypot(SLEEVE_RADIUS_M, SLEEVE_LENGTH_M / (2 * (len(STATIONS) - 1)))
# The housing is at its separately surveyed physical center (rear_d435i.yaml).
# 13 mm covers the sweep of a box corner through 12 degrees about its center.
# The optical plane fit cannot establish a translation of the housing.
HALF_M = REAR_CAMERA_HALF_M + 0.013


def sleeve_housing_bound(position, rotation):
    end = position + rotation @ SLEEVE_END_M
    points = end - STATIONS * (rotation @ SLEEVE_AXIS)
    residual = np.maximum(0.0, np.abs(points - REAR_CAMERA_CENTER_B) - HALF_M)
    return float(np.linalg.norm(residual, axis=1).min() - COVER_M)


class MountedWalkingGuard(WalkingGuard):
    def rear_camera_clearance(self, q, poses=None):
        original, rod = super().rear_camera_clearance(q, poses)
        if poses is None:
            poses = self._arm_poses(q)
        added = sleeve_housing_bound(*poses["link06"])
        if not np.isfinite([original, rod, added]).all():
            raise ValueError("nonfinite camera clearance")
        return min(original, added), min(rod, added)
