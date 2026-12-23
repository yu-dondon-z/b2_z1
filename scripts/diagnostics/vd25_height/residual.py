"""Small VD25 arm-encoder adaptation. Only the policy can see these inputs.

The frozen depth1 backbone, state and two branches retain the same dimensions.
The new low-rank directions are in the arm encoder only. A zero gain reverts
exactly to the frozen line1 model for the same inputs and state.
"""

import torch
import numpy as np
from torch import nn
from paths import BASE, OUT, read, save, digest
from depth_policy import SleevePI
from line import projection

CHANNELS = 10
DIM = CHANNELS * 2


class Motor(nn.Module):
    def __init__(self, n=1, training_noise=False):
        super().__init__()
        self.backbone = SleevePI().eval()
        self.noise = training_noise
        self.register_buffer("matrix", torch.zeros(n, CHANNELS, 2))
        # Use only the existing symmetric X and Z directions in the Z1 head.
        meta = read(BASE / "models/line1/model.json")
        q = projection(torch.tensor(meta["line_weights"], dtype=torch.float64))[0].numpy()
        target = np.eye(8)[:, [0, 2]]
        v = np.linalg.lstsq(q, target, rcond=1.0e-8)[0]
        np.testing.assert_allclose(q @ v, target, atol=1e-6)
        v[abs(v) < 1.0e-8] = 0.0
        assert np.all(v[[1, 4, 6]] == 0)
        self.register_buffer("axes", torch.tensor(v.T, dtype=torch.float32))

    @torch.jit.export
    def combine(self, pair: torch.Tensor):
        return self.backbone.combine(pair)

    def forward(self, x: torch.Tensor, h: torch.Tensor):
        assert h.size(1) == 22
        if self.noise:
            assert x.size(1) == 82
            obs = x[:, :81]
            gain = x[:, 81:82]
        else:
            assert x.size(1) == 78
            obs = x[:, :77]
            gain = x[:, 77:78]
        ok = torch.isfinite(gain) & (gain >= 0.0) & (gain <= 1.0)
        gain = torch.where(ok, gain, torch.zeros_like(gain))
        # These paths reproduce depth1, including the full-precision PI history.
        speed, estimate, report = self.backbone.sensor(obs, h[:, 12:17])
        line, mem = self.backbone.line(obs, report, estimate, h[:, 17:])
        gate = ((obs[:, 0:1] - 0.07) / 0.12).clamp(0.0, 1.0)
        feedback = speed * (gate * gate * (3.0 - 2.0 * gate))
        embedded = line + gain * (line @ self.backbone.vertical)
        # Height and longitudinal motion, separated from the leg network. The
        # derivative components anticipate the Z1 command delay. Gait and arm
        # motions are distinguished using support, gyroscope and encoders.
        up = -obs[:, 13:16]
        z_base = (report[:, 8:11] * up).sum(1, keepdim=True)
        z_arm = (report[:, 11:14] * up).sum(1, keepdim=True)
        zero = -obs[:, 13:14] + h[:, 3:4]
        z_model = report[:, 16:17]
        phi = torch.cat(
            [
                z_base * 11.0,
                z_arm * 12.0,
                obs[:, 11:12] * 50.0,
                zero * 150.0,
                feedback[:, :1] * 4.0,
                feedback[:, 1:2] * 9.0,
                obs[:, 47:48] * 235.0,
                obs[:, 48:49] * 270.0,
                (z_model - 0.07 + 0.022 * gain) * 125.0,
                (obs[:, 5:6] + 0.411) * 115.0,
            ],
            1,
        ).clamp(-2.0, 2.0)
        # Bound the learned embedding, including when hardware readings are
        # inconsistent. Scaling is latent and does not change joint stiffness.
        v = torch.matmul(phi.unsqueeze(1), self.matrix).squeeze(1)
        latent = 0.18 * torch.tanh(v)
        use = (report[:, 15:16] > 0.5) & (obs[:, 70:71] > 0.998) & (obs[:, :1] > 0.16)
        emb = embedded + (gain * use.float()) * (latent @ self.axes)
        pair, hist = self.backbone.actor(torch.cat((obs[:, :77], feedback, emb), 1), h[:, :12])
        return (
            pair,
            torch.cat((hist, estimate, mem), 1),
            torch.cat((report[:, :16], feedback, line, report[:, 16:17]), 1),
        )


def export(tag, params, provenance):
    dest = OUT / "models" / tag
    dest.mkdir(parents=True, exist_ok=False)
    module = Motor().eval()
    module.matrix.copy_(torch.as_tensor(params).reshape(1, CHANNELS, 2))
    torch.jit.script(module).save(str(dest / "policy.pt"))
    meta = read(BASE / "models/depth1/model.json")
    meta.update(
        version=tag,
        sha256=digest(dest / "policy.pt"),
        training=provenance,
        residual=module.matrix[0].tolist(),
        backbone_hash=digest(BASE / "models/depth1/policy.pt"),
    )
    save(dest / "model.json", meta)
