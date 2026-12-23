"""Offline signed trim for well observed extremes of fixture position.

This experiment only changes the Z1 vertical PI embedding. It is kept separate
from steady1 because it permits a small extrapolation beyond the trained PI
settings, for a maximum of 0.32 of their difference, never a joint target.
"""

import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from paths import HERE, OUT, B, digest, read, save
from outline import OutlineCamera
from scale_guard import Guarded
from residual import Motor
from speed import load


class Cautious(Guarded):
    def __init__(self, early=True):
        super().__init__(early)
        self.trim = self.want = 0.0

    def lost(self, why="missing or stale"):
        super().lost(why)
        self.want = 0.0

    def sample(self, row):
        super().sample(row)
        self.want = 0.0
        if len(self.recent) != 6:
            return
        widths = [r.get("width_mm") for r in self.recent]
        if any(w is None for w in widths) or not np.isfinite(widths).all():
            return
        if max(abs(w) for w in widths) > 1.0 or np.ptp(widths) > 1.0:
            return
        if any(
            r["arc90"] > 1.9
            or r["pixel"] > 1.6
            or r["angle"] > 2.2
            or r["fraction"] < 0.76
            or r["fit_mm"] > 1.1
            for r in self.recent
        ):
            return
        if np.ptp([r["bias_mm"] for r in self.recent]) > 4.5:
            return
        z = [r["rim_mm"] for r in self.recent]
        width = np.median(widths)
        # Only extend at one end of the normal range. These are fixture
        # residuals in mm, not instantaneous trajectory errors. The height
        # test below is a veto to prevent pursuing a spurious displacement.
        if (
            self.target == 1.0
            and self.bias >= 3
            and 0.0 <= width <= 0.70
            and min(z) > 36
            and np.median(z) >= 45
            and z[-1] > 39
        ):
            self.want = min(0.32, (self.bias + 2.0) / 23.0)
        elif (
            self.target == 0.0
            and self.bias <= -31
            and -0.45 <= width <= 0.15
            and np.median(z) <= 48
            and z[-1] < 54
        ):
            self.want = max(-0.32, (self.bias + 28.0) / 23.0)

    def advance(self, dt):
        gain = super().advance(dt)
        if not 0.0 < dt < 0.05:
            self.trim = 0.0
        else:
            want = (
                self.want if ((self.want > 0 and gain >= 0.98) or (self.want < 0 and gain <= 0.02)) else 0.0
            )
            speed = 0.34 if want * self.trim >= 0 and abs(want) > abs(self.trim) else 0.90
            self.trim += float(np.clip(want - self.trim, -speed * dt, speed * dt))
        return gain


class TrimCamera(OutlineCamera):
    def __init__(self, mode="normal", early=True):
        super().__init__(mode, early)
        self.gate = Cautious(early)

    def tick(self, now, vis, valid, dt):
        g = super().tick(now, vis, valid, dt)
        self.used[-1].update(trim=self.gate.trim, want=self.gate.want)
        return [g, self.gate.trim]


class Signed(Motor):
    """A single frozen encoder with one extra scalar. No new actuator head."""

    def forward(self, x: torch.Tensor, h: torch.Tensor):
        assert x.size(1) == 79 and h.size(1) == 22
        obs = x[:, :77]
        gain = x[:, 77:78]
        trim = x[:, 78:79]
        ok = (
            torch.isfinite(gain)
            & (gain >= 0.0)
            & (gain <= 1.0)
            & torch.isfinite(trim)
            & (torch.abs(trim) <= 0.32)
        )
        gain = torch.where(ok, gain, torch.zeros_like(gain))
        trim = torch.where(ok, trim, torch.zeros_like(trim))
        speed, estimate, report = self.backbone.sensor(obs, h[:, 12:17])
        line, mem = self.backbone.line(obs, report, estimate, h[:, 17:])
        gate = ((obs[:, 0:1] - 0.07) / 0.12).clamp(0.0, 1.0)
        feedback = speed * (gate * gate * (3.0 - 2.0 * gate))
        # The only numerical change from Motor is this signed addend.
        embedded = line + (gain + trim) * (line @ self.backbone.vertical)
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


def export():
    src = OUT / "models/steady1"
    prev = load(src)
    policy = Signed().eval()
    policy.load_state_dict(prev.state_dict())
    dst = OUT / "models/trim1"
    dst.mkdir(exist_ok=False)
    torch.jit.script(policy).save(str(dst / "policy.pt"))
    meta = read(src / "model.json")
    meta.update(
        version="trim1",
        parent=meta["sha256"],
        sha256=digest(dst / "policy.pt"),
        input="77 base plus guarded gain and signed trim",
        formula=digest(HERE / "trim.py"),
        bound=0.32,
    )
    save(dst / "model.json", meta)


if __name__ == "__main__":
    if sys.argv[1:] == ["--export"]:
        export()
        raise SystemExit
    import trial
    import advanced

    trial.check()
    tag, scene, index, offset, group, mode, roads = sys.argv[1:]
    assert tag == "trim1" and read(OUT / "models/trim1/model.json")["formula"] == digest(HERE / "trim.py")
    original = trial.identity

    def identity(*args):
        result = original(*args)
        for n in ("outline.py", "trim.py"):
            result["code"][n] = digest(HERE / n)
        result.update(clipped_width=True, signed_trim=True)
        return result

    with TemporaryDirectory() as build, torch.inference_mode(), patch.object(
        advanced, "weight", lambda _: OUT / "models/trim1"
    ), patch.object(advanced, "Auxiliary", TrimCamera), patch.object(
        trial, "identity", identity
    ), advanced.context(
        tag
    ):
        engine = trial.ex.closed
        pipe = engine.load(B)
        advance = engine.rig.baseline.replay.native_filter(build)
        trial.run(pipe, advance, tag, scene, int(index), int(offset), group, mode, int(roads))
