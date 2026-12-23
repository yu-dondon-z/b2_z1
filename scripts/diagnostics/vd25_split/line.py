"""VF4-style line PI (8 channels) and tangential speed (3), measured inputs only."""

import torch
from torch import nn
import numpy as np
from velocity import Velocity
from speed import source, WORK, bake_columns, ACTOR_HASH, digest
from policy import Split
from batch import SNAP
import json

LINE_STATE = 22
LINE_N = 14


class LinePI(nn.Module):
    """Horizontal frame axes follow yaw only. Reconstruct the goal-to-tip vector
    using the existing validated rear goal, including its slew and lateral limits.
    The signed rim error is an FK estimate about the nominal, uncalibrated mount.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("front_axis", torch.tensor([[1.0, 0.0, 0.0]]))

    def forward(self, x: torch.Tensor, report: torch.Tensor, estimate: torch.Tensor, memory: torch.Tensor):
        t = report[:, 5:8]
        v = report[:, 8:11]
        tip = report[:, 2:5]
        gap = report[:, 16:17]
        goal = x[:, 3:6]
        up = -x[:, 13:16]
        fx = self.front_axis - up[:, :1] * up
        fx = fx / torch.sqrt((fx * fx).sum(1, keepdim=True)).clamp_min(0.1)
        fy = torch.cross(up, fx, dim=1)
        tx, ty = (fx * t).sum(1, keepdim=True), (fy * t).sum(1, keepdim=True)
        dt = x[:, 75:76].clamp(0.001, 0.049)
        age = x[:, 74:75].clamp(0.0, 0.8)
        u = (v * fx).sum(1, keepdim=True)
        w = (v * fy).sum(1, keepdim=True)
        speed = torch.cat((u, w), 1)
        filtered = memory[:, 3:5] + (1.0 - torch.exp(-dt / 0.18)) * (speed - memory[:, 3:5])
        turn = (estimate[:, 3:4] * age).clamp(-0.25, 0.25)
        x0, y0 = (fx * goal).sum(1, keepdim=True), (fy * goal).sum(1, keepdim=True)
        # Causal short-horizon transport to the present, in the actor encoder only.
        gx = x0 * torch.cos(turn) + y0 * torch.sin(turn) - filtered[:, :1] * age
        gy = (
            -x0 * torch.sin(turn)
            + y0 * torch.cos(turn)
            - (filtered[:, 1:2] - 0.5 * turn * filtered[:, :1]) * age
        )
        dx = gx - (fx * tip).sum(1, keepdim=True)
        dy = gy - (fy * tip).sum(1, keepdim=True)
        signed = (tx * dy - ty * dx).clamp(-0.15, 0.15)
        vertical = (0.045 - gap).clamp(-0.25, 0.25)
        err = torch.cat((-ty * signed, tx * signed, vertical), 1)
        valid = (report[:, 15:16] > 0.5) & (x[:, 70:71] > 0.998) & (x[:, :1] > 0.16)
        world = memory[:, :3]
        phase = estimate[:, 3:4] * dt
        prev = torch.cat(
            (world[:, 0:1] + phase * world[:, 1:2], world[:, 1:2] - phase * world[:, 0:1], world[:, 2:3]), 1
        )
        integral = (torch.pow(0.98, dt / 0.020) * prev + dt * err).clamp(-0.08, 0.08) * valid.float()
        obs = torch.cat((5.0 * err, tx, ty, 10.0 * integral), 1) * valid.float()
        return obs, torch.cat((integral, filtered), 1)


class PIActor(nn.Module):
    """Use a trained 73-input speed net as the source. The Z1 encoder now has 81 columns.
    In training a small matrix selects directions in weight space. Export folds it
    into the first layer, keeping the legs and the arm physically separate.
    """

    def __init__(self, meta, dim=1):
        super().__init__()
        self.sensor = Velocity(np.load(SNAP / "end.npz")["q0"])
        self.line = LinePI()
        self.actor = Split(meta["lateral_arm"], speed=True, pi=True).set_weights(meta["weights"])
        self.fitted = False
        self.active = True
        self.line_active = True
        self.randomize = False
        w = self.actor.arm[0].weight
        speed_basis = w[:, [3, 5, 47]] * torch.tensor([0.065, 0.032, 0.012])
        w[:, 70:73].copy_(speed_basis @ torch.as_tensor(meta["speed_weights"], dtype=torch.float32))
        bake_columns(self.actor, meta["tuned"])
        # Even (x,z,tx,Ix,Iz) and odd (y,ty,Iy) channels use separate bases.
        # Four directions and the reflection signs are enough for a low-rank update.
        e = w[:, [3, 4, 5, 47, 42, 29, 16, 31]] * torch.tensor(
            [0.05, 0.12, 0.06, 0.018, 0.025, 0.05, 0.05, 0.05]
        )
        w[:, 73:].copy_(e)
        self.register_buffer("basis", e.clone())
        self.register_buffer("projection", torch.zeros(dim, 8, 8))

    def bake(self, params, active=True, line=True):
        q = projection(torch.as_tensor(params, dtype=torch.float32).view(1, 14))[0]
        self.actor.arm[0].weight[:, 73:].copy_(self.basis @ q)
        self.active = active
        self.line_active = line
        self.fitted = True
        return self

    @torch.jit.export
    def combine(self, pair: torch.Tensor) -> torch.Tensor:
        return self.actor.combine(pair)

    def forward(self, x: torch.Tensor, h: torch.Tensor):
        if self.randomize:
            assert x.size(1) == 81
        else:
            assert x.size(1) == 77
        assert h.size(1) == 22
        speed, estimate, report = self.sensor(x, h[:, 12:17])
        line, mem = self.line(x, report, estimate, h[:, 17:])
        gate = ((x[:, 0:1] - 0.07) / 0.12).clamp(0.0, 1.0)
        feedback = speed * (gate * gate * (3.0 - 2.0 * gate))
        if not self.active:
            feedback = torch.zeros_like(feedback)
        if not self.line_active:
            line = torch.zeros_like(line)
        if not self.fitted:
            embed = torch.bmm(self.projection, line.unsqueeze(2)).squeeze(2)
        else:
            embed = line
        inp = torch.cat((x[:, :77], feedback, embed), 1)
        pair, hist = self.actor(inp, h[:, :12])
        return (
            pair,
            torch.cat((hist, estimate, mem), 1),
            torch.cat((report[:, :16], feedback, line, report[:, 16:17]), 1),
        )


def projection(p):
    # All even/odd mixing is prohibited. Every observation is used by at least one basis.
    p = p.reshape(-1, 14)
    q = torch.zeros(len(p), 8, 8, device=p.device, dtype=p.dtype)
    q[:, 1, 1] = p[:, 0]
    q[:, 1, 4] = p[:, 1]
    q[:, 1, 6] = p[:, 2]
    q[:, 4, 1] = p[:, 3]
    q[:, 4, 4] = p[:, 4]
    q[:, 4, 6] = p[:, 5]
    q[:, 2, 2] = p[:, 6]
    q[:, 2, 7] = p[:, 7]
    q[:, 2, 3] = 0.17 * p[:, 8]
    q[:, 0, 2] = p[:, 9]
    q[:, 0, 7] = p[:, 10]
    q[:, 0, 0] = p[:, 11]
    q[:, 3, 2] = p[:, 12]
    q[:, 3, 5] = p[:, 13]
    return q


def save_line(tag, parent, params, provenance, enabled=True, line_enabled=True):
    spec = source(parent)
    dest = WORK / "models" / tag
    assert tag.isidentifier()
    dest.mkdir(exist_ok=False, parents=True)
    model = PIActor(spec).bake(params, enabled, line_enabled).eval()
    torch.jit.script(model).save(str(dest / "policy.pt"))
    meta = dict(
        spec,
        version=tag,
        simulation_only=True,
        live_entry_available=False,
        source_hash=ACTOR_HASH,
        sha256=digest(dest / "policy.pt"),
        state_dim=LINE_STATE,
        arm_branch=[81, 512, 256, 128, 6],
        speed_enabled=enabled,
        line_enabled=line_enabled,
        line_weights=np.asarray(params).tolist(),
        line_columns_norm=float(model.actor.arm[0].weight[:, 73:].norm()),
        training=provenance,
    )
    (dest / "model.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return dest
