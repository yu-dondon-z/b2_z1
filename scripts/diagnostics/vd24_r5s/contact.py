"""Read-only MuJoCo evidence. Point velocity includes rotation of the foot sphere."""

from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import mujoco as mj


def contacts(machine):
    d, m = machine.data, machine.model
    forces = np.zeros(4)
    slip = np.zeros(4)
    wrench = np.zeros(6)
    twist = np.zeros(6)
    for k, c in enumerate(d.contact):
        if c.geom1 == machine.floor:
            foot = c.geom2
        elif c.geom2 == machine.floor:
            foot = c.geom1
        else:
            continue
        if foot not in machine.feet:
            continue
        idx = machine.feet.index(foot)
        mj.mj_contactForce(m, d, k, wrench)
        if wrench[0] <= 0.0:
            continue
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_GEOM, foot, twist, 0)
        v = twist[3:] + np.cross(twist[:3], c.pos - d.geom_xpos[foot])
        forces[idx] += wrench[0]
        slip[idx] += wrench[0] * np.hypot(v[0], v[1])
    return forces, slip / np.where(forces > 0, forces, 1.0)


@contextmanager
def observe(vt, where, frames=False):
    original = vt.Rig.physics
    rows = []
    video = []

    def physics(machine):
        idx = machine.tick
        if frames and idx % 20 == 0:
            video.append(machine.data.qpos.copy())
        original(machine)
        if idx % 5:
            return
        d = machine.data
        load, speed = contacts(machine)
        axis = d.geom_xmat[machine.tube, 8]
        gap = (
            d.geom_xpos[machine.tube, 2]
            - machine.half * abs(axis)
            - machine.radius * np.sqrt(max(0.0, 1.0 - axis**2))
        )
        rows.append(
            dict(
                t=idx * vt.DT,
                load=load,
                speed=speed,
                gap=gap,
                foot_height=d.geom_xpos[machine.feet, 2] - 0.032,
                base=d.qpos[:7].copy(),
                tip=d.site("tool_tcp").xpos.copy(),
            )
        )

    try:
        with patch.object(vt.Rig, "physics", physics):
            yield
    finally:
        if rows:
            np.savez_compressed(
                where / "contacts.npz", **{k: np.asarray([r[k] for r in rows]) for k in rows[0]}
            )
        if video:
            np.savez_compressed(where / "qpos.npz", qpos=video, fps=25)
