"""Independent control experiment. Dampen gait oscillation without sleeve data.

No vertical setpoint change, depth input or true fixture measurement. Only the
eight high-frequency arm/head velocity and pitch channels can be trained.
"""

import torch
from torch import nn
from paths import OUT, BASE, read, save, digest
from residual import Motor

NCOEF = 16


class Neutral(nn.Module):
    def __init__(self, n=1, noise=False):
        super().__init__()
        self.m = Motor(n, noise)
        self.noise = noise
        # Eliminate the lowering interpolation from this independent model.
        self.m.backbone.vertical.zero_()

    @torch.jit.export
    def combine(self, pair: torch.Tensor):
        return self.m.combine(pair)

    def forward(self, x: torch.Tensor, h: torch.Tensor):
        assert x.size(1) == (81 if self.noise else 77)
        # The last two columns of phi (height and vertical goal) are disabled.
        # The fixed 1 selects full residual strength; vertical is identically 0.
        return self.m(torch.cat((x, torch.ones_like(x[:, :1])), 1), h)


def export(tag, w, training):
    dest = OUT / "models" / tag
    dest.mkdir(parents=True, exist_ok=False)
    f = Neutral().eval()
    f.m.matrix[:, :8].copy_(torch.as_tensor(w).reshape(1, 8, 2))
    assert f.m.matrix[:, 8:].abs().max() == 0.0 and f.m.backbone.vertical.abs().max() == 0.0
    torch.jit.script(f).save(str(dest / "policy.pt"))
    meta = read(BASE / "models/line1/model.json")
    meta.update(
        version=tag,
        sha256=digest(dest / "policy.pt"),
        training=training,
        residual=f.m.matrix[0].tolist(),
        depth_feedback=False,
        backbone_hash=digest(BASE / "models/line1/policy.pt"),
    )
    save(dest / "model.json", meta)
