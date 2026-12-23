"""One Z1 branch with a bounded choice of two fitted vertical feedback gains.
Training and exports are offline. The slow input is computed in depth_gate.py.
"""

import json
import torch
import numpy as np
from torch import nn
from line import PIActor, projection
from speed import WORK, source, load, digest


class SleevePI(nn.Module):
    def __init__(self):
        super().__init__()
        p = source("line1")
        q = source("h45")
        for name in ("weights", "tuned", "speed_weights", "lateral_arm"):
            assert p[name] == q[name]
        model = PIActor(source("speed2")).bake(p["line_weights"])
        self.sensor = model.sensor
        self.line = model.line
        self.actor = model.actor
        # Both encoders share the same column span. Interpolate only changes
        # to the vertical PI path by transforming inputs to the one Z1 network.
        a, b = [projection(torch.tensor(x["line_weights"], dtype=torch.float64))[0].numpy() for x in (p, q)]
        transform = np.linalg.lstsq(a, b - a, rcond=1.0e-9)[0]
        transform[abs(transform) < 1.0e-8] = 0.0
        np.testing.assert_allclose(a + a @ transform, b, atol=1.0e-6)
        signs = self.actor.line_sign.numpy().reshape(-1)
        np.testing.assert_allclose(transform * signs[:, None], transform * signs[None, :])
        assert np.linalg.norm(transform) < 2.5
        self.register_buffer("vertical", torch.tensor(transform.T, dtype=torch.float32))

    @torch.jit.export
    def combine(self, pair: torch.Tensor) -> torch.Tensor:
        return self.actor.combine(pair)

    def forward(self, x: torch.Tensor, h: torch.Tensor):
        assert x.size(1) == 78 and h.size(1) == 22
        speed, estimate, report = self.sensor(x[:, :77], h[:, 12:17])
        line, mem = self.line(x, report, estimate, h[:, 17:])
        gate = ((x[:, 0:1] - 0.07) / 0.12).clamp(0.0, 1.0)
        feedback = speed * (gate * gate * (3.0 - 2.0 * gate))
        gain = x[:, 77:78]
        gain = torch.where(
            torch.isfinite(gain) & (gain >= 0.0) & (gain <= 1.0), gain, torch.zeros_like(gain)
        )
        embedded = line + gain * (line @ self.vertical)
        pair, hist = self.actor(torch.cat((x[:, :77], feedback, embedded), 1), h[:, :12])
        return (
            pair,
            torch.cat((hist, estimate, mem), 1),
            torch.cat((report[:, :16], feedback, line, report[:, 16:17]), 1),
        )


def check(f):
    baseline, low = [load(WORK / "models" / t) for t in ("line1", "h45")]
    leg = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12]
    errors = [0.0, 0.0]
    changed = 0
    samples = 0
    for i in range(10):
        p = WORK / "pair_line1/end/line1/offset_+0" / f"long_{i:02d}/velocity.npz"
        with np.load(p) as data:
            obs = torch.from_numpy(data["input"])
        for v in torch.split(obs, 200):
            h = torch.zeros(len(v), 22)
            a, _, _ = baseline(v, h)
            b, _, _ = low(v, h)
            for g in (0.0, 1.0, 0.4, -1.0, 1.1, float("nan")):
                pair, _, _ = f(torch.cat((v, torch.full((len(v), 1), g)), 1), h)
                assert torch.equal(a[:, :, leg], pair[:, :, leg])
                if g == 0.4:
                    changed += int((a != pair).any(2).sum())
                else:
                    idx = int(g == 1.0)
                    errors[idx] = max(errors[idx], float(abs(pair - [a, b][idx]).max()))
            samples += len(v)
    assert errors[0] == 0.0 and errors[1] < 1.0e-5 and changed > 100
    return dict(
        samples=samples, low_gain_error=errors[0], high_gain_error=errors[1], leg_error=0.0, changed=changed
    )


def export():
    tag = "depth1"
    dest = WORK / "models" / tag
    dest.mkdir(exist_ok=False)
    torch.jit.script(SleevePI().eval()).save(str(dest / "policy.pt"))
    path = dest / "policy.pt"
    meta = dict(
        source("line1"),
        version=tag,
        sha256=digest(path),
        depth_feedback=True,
        input="line1 observation (77) and bounded paper sleeve estimate (1)",
        training=dict(parent="line1", precision="h45", method="bounded vertical interpolation"),
        depth_source=digest(WORK / "models/h45/policy.pt"),
    )
    (dest / "model.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode(), torch.jit.optimized_execution(False):
        if not (WORK / "models/depth1").exists():
            export()
        result = check(load(WORK / "models/depth1"))
    (WORK / "verify_depth1.json").write_text(json.dumps(result, indent=1))
    print(result)
