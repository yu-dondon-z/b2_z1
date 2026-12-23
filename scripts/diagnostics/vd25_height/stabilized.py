"""Offline hysteresis on the *lifting* correction only. Frozen trim1 model."""

import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import torch
from paths import B, OUT, HERE, read, digest
from trim import Cautious, TrimCamera


class Settled(Cautious):
    def sample(self, row):
        held = self.want < 0.0
        super().sample(row)
        if self.want < 0.0:
            self.want = max(self.want, -0.24)
        # Extend a previously authorized lift through small gait peaks.
        # Any discontinuity, mismatch, loss, or incomplete support cancels
        # the extension. Never preserve a downward request in this branch.
        if not (
            held
            and self.want == 0.0
            and self.target == 0.0
            and len(self.recent) == 6
            and self.bias <= -31.0
        ):
            return
        widths = [r.get("width_mm") for r in self.recent]
        if any(w is None for w in widths) or not np.isfinite(widths).all():
            return
        if not (
            -0.45 <= np.median(widths) <= 0.15
            and max(abs(w) for w in widths) <= 1.0
            and np.ptp(widths) <= 1.0
        ):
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
        if np.median(z) <= 54.0 and z[-1] < 62.0:
            self.want = max(-0.24, (self.bias + 28.0) / 23.0)


class Gated(TrimCamera):
    def __init__(self, mode="normal", early=True):
        super().__init__(mode, early)
        self.gate = Settled(early)


if __name__ == "__main__":
    import trial
    import advanced

    trial.check()
    tag, scene, index, offset, group, mode, roads = sys.argv[1:]
    assert tag == "trim2" and read(OUT / "models/trim1/model.json")["formula"] == digest(HERE / "trim.py")
    original = trial.identity

    def identity(*args):
        result = original(*args)
        for n in ("outline.py", "trim.py", "stabilized.py"):
            result["code"][n] = digest(HERE / n)
        result.update(clipped_width=True, signed_trim=True, lift_hysteresis=True)
        return result

    with TemporaryDirectory() as build, torch.inference_mode(), patch.object(
        advanced, "weight", lambda _: OUT / "models/trim1"
    ), patch.object(advanced, "Auxiliary", Gated), patch.object(
        trial, "identity", identity
    ), advanced.context(
        tag
    ):
        engine = trial.ex.closed
        pipe = engine.load(B)
        advance = engine.rig.baseline.replay.native_filter(build)
        trial.run(pipe, advance, tag, scene, int(index), int(offset), group, mode, int(roads))
