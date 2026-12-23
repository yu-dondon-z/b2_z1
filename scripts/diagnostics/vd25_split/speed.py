"""VF4 speed feedback port for the six-axis Z1. Separate offline export."""

import json
from typing import Tuple
from pathlib import Path
import torch
import numpy as np
from torch import nn
from policy import Split, WORK, ACTOR_HASH, MEM, digest
from velocity import Velocity
from batch import SNAP

HISTORY = MEM + 5
P = 9
TUNE = 10


def matrices():
    # Arm-only pitch/encoder sensitivity and bounded smaller leg sensitivity.
    # Folded directly into the corresponding input columns at export.
    a = torch.zeros(TUNE, 70)
    a[0, 11] = 0.40
    a[1, 47] = 0.42
    a[2, 48] = 0.42
    a[3, 49] = 0.42
    a[4, [10, 12]] = 0.28
    a[5, [34, 35, 36, 37, 38, 39, 40, 41, 43, 44, 45, 46]] = 0.30
    a[6, [42, 50, 51]] = 0.20
    b = torch.zeros(TUNE, 63)
    b[7, 4] = 0.035
    b[8, 27:35] = 0.028
    b[9, 36:40] = 0.028
    return a, b


def bake_columns(actor, p):
    a, b = matrices()
    v = torch.as_tensor(p, dtype=torch.float32).view(TUNE)
    actor.legs[0].weight.mul_(1.0 + v @ b)
    actor.arm[0].weight[:, :70].mul_(1.0 + v @ a)
    return actor


def source(tag):
    return json.loads((WORK / "models" / tag / "model.json").read_text())


class SpeedPolicy(nn.Module):
    """Leg MLP has 63 inputs, Z1 MLP has 73. The extra three columns are trained
    in the subspace of three independent directions in the existing Z1 encoder.
    Zero-initialization reproduces the warm-start arm network.
    """

    def __init__(self, gains, mask, dim=1):
        super().__init__()
        self.actor = Split(mask, speed=True).set_weights(gains)
        self.sensor = Velocity(np.load(SNAP / "end.npz")["q0"])
        self.active = True
        self.fitted = False
        self.randomize = False
        weights = self.actor.arm[0].weight
        # Bases span longitudinal, vertical and shoulder pitch-velocity responses.
        # These are columns of the network, not adjustments to measured signals.
        matrix = weights[:, [3, 5, 47]] * torch.tensor([0.065, 0.032, 0.012])
        self.actor.arm[0].weight[:, 70:].copy_(matrix)
        self.register_buffer("adapter", torch.zeros((dim, 3, 3)))
        self.register_buffer("basis", matrix.clone())

    def bake(self, p, active=True):
        weight = torch.as_tensor(p, dtype=torch.float32).view(3, 3)
        assert torch.isfinite(weight).all() and weight.abs().max() <= 4.0
        self.actor.arm[0].weight[:, 70:].copy_(self.basis @ weight)
        self.fitted = True
        self.active = bool(active)
        return self

    @torch.jit.export
    def combine(self, pair: torch.Tensor) -> torch.Tensor:
        return self.actor.combine(pair)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.randomize:
            assert x.size(1) == 81
        else:
            assert x.size(1) == 77
        assert h.size(1) == 17
        feedback, estimate, report = self.sensor(x, h[:, 12:17])
        gate = ((x[:, 0:1] - 0.07) / 0.12).clamp(0.0, 1.0)
        gate = gate * gate * (3.0 - 2.0 * gate)
        feedback = feedback * gate
        if not self.active:
            feedback = torch.zeros_like(feedback)
        if self.fitted:
            embedding = feedback
        else:
            embedding = torch.bmm(self.adapter, feedback.unsqueeze(2)).squeeze(2)
        # Append the speed features *after* calculating the independent leg input.
        inp = torch.cat((x[:, :77], embedding), 1)
        pair, hist = self.actor(inp, h[:, :12])
        return pair, torch.cat((hist, estimate), 1), torch.cat((report[:, :16], feedback), 1)


def save(tag, weights, mask, coefs, provenance, enabled=True, tuned=None):
    dest = WORK / "models" / tag
    assert tag.isidentifier()
    dest.mkdir(exist_ok=False, parents=True)
    model = SpeedPolicy(weights, mask).bake(coefs, enabled).eval()
    if tuned is not None:
        bake_columns(model.actor, tuned)
    exported = torch.jit.script(model)
    exported.save(str(dest / "policy.pt"))
    meta = dict(
        version=tag,
        simulation_only=True,
        live_entry_available=False,
        source_hash=ACTOR_HASH,
        sha256=digest(dest / "policy.pt"),
        weights=np.asarray(weights).tolist(),
        lateral_arm=mask,
        state_dim=HISTORY,
        leg_branch=[63, 512, 256, 128, 12],
        arm_branch=[73, 512, 256, 128, 6],
        speed_weights=np.asarray(coefs).reshape(3, 3).tolist(),
        speed_enabled=bool(enabled),
        tuned=np.array(tuned if tuned is not None else np.zeros(TUNE)).tolist(),
        arm_speed_columns_norm=float(model.actor.arm[0].weight[:, 70:].norm()),
        input="VD24 70 + blend + rear tangent(3) + age + dt + validity",
        training=provenance,
    )
    (dest / "model.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return dest


def load(path):
    p = Path(path)
    meta = json.loads((p / "model.json").read_text())
    if (
        not meta["simulation_only"]
        or meta["live_entry_available"]
        or meta["source_hash"] != ACTOR_HASH
        or meta["sha256"] != digest(p / "policy.pt")
        or meta["state_dim"] != (22 if "line_enabled" in meta else HISTORY)
    ):
        raise ValueError("unverified model")
    return torch.jit.load(str(p / "policy.pt"), map_location="cpu").eval()
