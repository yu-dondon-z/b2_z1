"""Offline policy I/O. True velocities are collected separately *after* the physics step."""

from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import torch
import mujoco as mj
import json
from speed import load


class Dispatch:
    def __init__(self, model):
        self.model = load(model)
        self.depth = None
        self.state = torch.zeros(1, json.loads((model / "model.json").read_text())["state_dim"])
        self.now = self.last = self.origin = None
        self.visual = None
        self.rows = []

    def accept(self, now, visual):
        # Only values from the already validated image packet and the control clock.
        self.now = float(now)
        self.visual = visual

    def __call__(self, infer, obs, mirror, blend, *unused):
        if not 0.0 <= blend <= 1.0 or np.shape(obs) != (70,) or not np.isfinite(obs).all():
            raise ValueError("invalid feedback input")
        now = self.now
        if self.origin is None:
            self.origin = now
        dt = 0.02 if self.last is None else now - self.last
        self.last = now
        if dt <= 0.0:
            raise ValueError("duplicate policy tick")
        if dt >= 0.05:
            # The last forward call can return an inference tensor even when
            # this adapter is called from a normal Python control loop.
            self.state = torch.zeros_like(self.state)
        vis = self.visual
        status = vis.get("source_status") or {}
        tangent = np.asarray(status.get("rear_tangent_b", []), dtype=float)
        age = float(now - vis["capture_time"])
        valid = (
            tangent.shape == (3,)
            and bool(np.isfinite(tangent).all())
            and 0.90 < np.linalg.norm(tangent) < 1.10
            and 0.0 <= age <= 0.8
            and dt < 0.05
            and bool(vis.get("valid"))
            and not status.get("rear_memory_used")
            and not status.get("rear_target_held")
        )
        if not valid:
            tangent = np.zeros(3)
        if not np.isfinite(age):
            raise ValueError("invalid frame age")
        x = np.concatenate((np.asarray(obs), [blend], tangent, [age, dt, float(valid)])).astype("f")
        if self.depth is not None:
            gain = self.depth.tick(now, vis, valid, dt)
            x = np.append(x, np.float32(gain))
        with torch.inference_mode(), torch.jit.optimized_execution(False):
            pair, self.state, report = self.model(torch.from_numpy(x[None, :]), self.state)
        a = pair[0].numpy()
        if a.shape != (2, 18) or not np.isfinite(a).all() or not torch.isfinite(self.state).all():
            raise ValueError("non-finite split output")
        self.rows.append(
            dict(
                time=now - self.origin,
                seq=int(vis.get("sequence", -1)),
                input=x.copy(),
                speed=report[0].numpy().copy(),
            )
        )
        return a


def save(dest, rows):
    if rows:
        np.savez_compressed(dest, **{k: np.asarray([r[k] for r in rows]) for k in rows[0]})


@contextmanager
def with_speed(vt, adapter, output):
    original = vt.engine_for
    physics = vt.Rig.physics
    actual = []

    def factory(*a, **kw):
        engine = original(*a, **kw)
        tick = engine.tick

        def step(*args, **kwargs):
            adapter.accept(args[0] if args else kwargs["now"], kwargs.get("visual"))
            return tick(*args, **kwargs)

        engine.tick = step
        return engine

    def measured(rig):
        idx = rig.tick
        physics(rig)
        if idx % 5 or idx > 31000:
            return
        v = np.empty(6)
        mj.mj_objectVelocity(rig.model, rig.data, mj.mjtObj.mjOBJ_SITE, rig.model.site("tool_tcp").id, v, 0)
        actual.append(dict(time=0.002 * idx, tip=rig.data.site("tool_tcp").xpos.copy(), vec=v[3:].copy()))

    try:
        with patch.object(vt, "engine_for", factory), patch.object(vt.Rig, "physics", measured):
            yield
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        save(output.with_suffix(".npz"), adapter.rows)
        save(output.with_name(output.name + "_gt.npz"), actual)
