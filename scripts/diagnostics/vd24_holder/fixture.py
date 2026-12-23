"""Isolated VD24 holder stress models. No deployment imports that open a device."""

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "vd24_gait"), str(HERE.parent)]
from plant import SCENE, whole_model, DT
from r5k_sim import OUT as PRIOR, verify_inputs, ARM, JOINTS
from vd24_contract import combined_properties
from vd25_calibration import setup


CLAMP = np.array([0.075, 0.0, 0.10])
AXIS = np.array([1.0, 0.0, 0.0])


def need(condition, message):
    if not condition:
        raise ValueError(message)


def unit(d):
    return np.asarray(d) / np.linalg.norm(d)


def rot(a, b):
    # Shortest rotation, no roll estimate for a round cylinder.
    a, b = unit(a), unit(b)
    u = np.cross(a, b)
    if np.linalg.norm(u) < 1.0e-10:
        if a @ b < 0:
            raise ValueError("opposite axes")
        return np.eye(3)
    return Rotation.from_rotvec(
        unit(u) * np.arctan2(np.linalg.norm(u), a @ b)
    ).as_matrix()


OUT = PRIOR.parent / "vd24_holder_sweep_20261220"
TUBE = "link06_collision_0"
MESH = "link06_visual_1"
CAM = "rear_d435i"
RADIUS = 0.028
LENGTH = 1.10
HALF = LENGTH / 2.0
FLIP = np.diag([1.0, -1.0, -1.0])
DEFAULT_END = CLAMP + 0.75 * AXIS
PITCHES = (30, 33, 36, 39, 42)
SIDES = (-10, -5, 0, 5, 10)


def quat(R):
    return Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]


def matrix(q):
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()


def direction(down, side):
    # The side angle is asin(local Y), not a rotation in world coordinates.
    a, b = np.radians([down, side])
    return np.array([np.cos(a) * np.cos(b), np.sin(b), -np.sin(a) * np.cos(b)])


def label(d, s):
    return f"d{d:02d}_s{'n' if s<0 else 'p'}{abs(s):02d}"


@dataclass(frozen=True)
class Holder:
    name: str
    down: float = 0.0
    side: float = 0.0
    lever: float = 0.75
    shift: tuple = (0.0, 0.0, 0.0)
    camera: str = "original"
    mass: float = 1.0

    @property
    def u(self):
        return direction(self.down, self.side)

    @property
    def pivot(self):
        return CLAMP + np.asarray(self.shift)

    @property
    def tip(self):
        return self.pivot + self.lever * self.u

    @property
    def center(self):
        return self.tip - HALF * self.u

    @property
    def turn(self):
        return rot(AXIS, self.u)

    @property
    def original(self):
        return (self.down, self.side, self.lever, self.shift, self.mass) == (
            0.0,
            0.0,
            0.75,
            (0.0, 0.0, 0.0),
            1.0,
        )

    @property
    def camera_R(self):
        return setup()[1][self.camera]

    def describe(self):
        return dict(
            **vars(self),
            axis=self.u.tolist(),
            pivot_m=self.pivot.tolist(),
            tip_m=self.tip.tolist(),
            camera_rotation=self.camera_R.tolist(),
        )


def inertia(spec):
    # Central inertia of a uniform annular cylinder plus the bare link, using
    # the same load convention as VD24. COM is held at the tube midpoint.
    values = [torch.tensor([v], dtype=torch.float64) for v in (0.0, 0.2, 1.0)]
    mb, pb, Ib = combined_properties(*values)
    mb = mb.item()
    center = pb[0].numpy()
    m = spec.mass
    offset = spec.center - center
    total = mb + m
    com = center + offset * (m / total)
    radii = RADIUS**2 + 0.026**2
    transverse = (3 * radii + LENGTH**2) / 12.0
    body = spec.turn @ np.diag([radii / 2.0, transverse, transverse]) @ spec.turn.T
    tensor = (
        Ib[0].numpy()
        + m * body
        + (mb * m / total) * ((offset @ offset) * np.eye(3) - np.outer(offset, offset))
    )
    return total, com, tensor


def collision_pose(spec):
    return quat(spec.turn @ Rotation.from_euler("y", np.pi / 2).as_matrix())


def update_tip(model, spec):
    site = model.site("tool_tcp")
    site.pos[:] = spec.tip
    site.quat[:] = quat(spec.turn)
    model.site_sameframe[site.id] = 0


def physical(spec, folder):
    if spec.original:
        return whole_model(SCENE, 1.0, 1.0)
    # Compile a private collision geometry so that the spatial bounds are
    # computed for this orientation. The controller always reads the stock URDF.
    source = ET.parse(SCENE)
    geom = source.find(f".//geom[@name='{TUBE}']")
    for key, vec in [("pos", spec.center), ("quat", collision_pose(spec))]:
        geom.set(key, " ".join(map(str, vec)))
    path = folder / "plant.xml"
    source.write(path)
    model = whole_model(path, 1.0, 1.0)
    link = model.body("link06")
    mass, com, tensor = inertia(spec)
    moments, axes = np.linalg.eigh(tensor)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1.0
    need(moments[0] > 0 and moments[2] < moments[0] + moments[1], "invalid inertia")
    link.mass[0] = mass
    link.ipos[:] = com
    link.iquat[:] = quat(axes)
    link.inertia[:] = moments
    update_tip(model, spec)
    mj.mj_setConst(model, mj.MjData(model))
    return model


class RenderPose:
    def __init__(self, m):
        self.m = m
        self.mount = matrix(m.geom(MESH).quat)
        self.rear = matrix(m.camera(CAM).quat)
        self.rgba = m.geom(MESH).rgba.copy()

    def put(self, spec):
        m = self.m
        mesh = m.geom(MESH)
        mesh.pos[:] = spec.center
        mesh.quat[:] = quat(spec.turn @ self.mount)
        mesh.rgba[:] = self.rgba
        # Use the original hollow mesh, including its real opening.
        tube = m.geom(TUBE)
        tube.pos[:] = spec.center
        tube.quat[:] = collision_pose(spec)
        m.geom_sameframe[[mesh.id, tube.id]] = 0
        update_tip(m, spec)
        m.camera(CAM).quat[:] = quat(spec.camera_R @ self.rear)
        need(abs(m.vis.map.znear * m.stat.extent - 0.07) < 1e-6, "rear clipping changed")


def verify_pose(m, d, spec, render=False):
    mj.mj_forward(m, d)
    link = d.body("link06")
    R = link.xmat.reshape(3, 3)
    p = link.xpos
    v = R @ spec.u
    geom = d.geom(TUBE)
    np.testing.assert_allclose(geom.xpos, p + R @ spec.center, atol=1e-8)
    np.testing.assert_allclose(geom.xmat.reshape(3, 3)[:, 2], v, atol=1e-8)
    np.testing.assert_allclose(d.site("tool_tcp").xpos, p + R @ spec.tip, atol=1e-8)
    if render:
        view = d.geom(MESH)
        np.testing.assert_allclose(view.xpos, geom.xpos, atol=1e-7)
        mesh = m.geom(MESH).dataid[0]
        first = m.mesh_vertadr[mesh]
        verts = m.mesh_vert[first : first + m.mesh_vertnum[mesh]] @ view.xmat.reshape(3, 3).T
        axial = verts @ v
        np.testing.assert_allclose([axial.min(), axial.max()], [-HALF, HALF], atol=1e-6)
        np.testing.assert_allclose(
            np.linalg.norm(verts - axial[:, None] * v, axis=1).max(), RADIUS, atol=1e-6
        )
        T = setup()[3]
        base = d.body("base_link")
        obs = base.xmat.reshape(3, 3).T @ d.camera(CAM).xmat.reshape(3, 3) @ FLIP
        np.testing.assert_allclose(obs, spec.camera_R @ T[:3, :3], atol=1e-7)
    return True


def dump(path, value):
    def convert(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o))

    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False, default=convert))
    tmp.replace(path)
