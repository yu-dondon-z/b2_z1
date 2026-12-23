"""Offline VD25 auxiliary height evidence for the existing trim2 policy."""
import numpy as np
import study
from stabilized import Gated, Settled
from arc import EarlySensor


class EntryGate(Settled):
    """Enable a faster rise only with mutually consistent, independent evidence.

    One anchored partial view can help establish continuity. It cannot change
    the calibrated end on its own and never permits extra signed trim.
    """
    def __init__(self, early=True, fast=True):
        super().__init__(early)
        self.fast = fast
        self.accelerate = False

    def lost(self, why="missing or stale"):
        super().lost(why)
        self.accelerate = False

    def sample(self, row):
        self.accelerate = False
        super().sample(row)
        if len(self.recent) < 3:
            return
        recent = list(self.recent)
        tail = recent[-3:]
        if any(x.get("method") == "anchored" for x in recent):
            self.want = 0.0
            full = [x for x in tail if x.get("method") == "full"]
            if (len(full) < 2 or not any(v.get("width_mm") is not None for v in full)
                    or np.ptp([v["bias_mm"] for v in recent]) > 4.5):
                self.target = 0.0
                self.block = "partial view needs two full confirmations"
                return
        if self.target <= 0 or not self.fast:
            return
        z = [q["rim_mm"] for q in tail]
        widths = [q["width_mm"] for q in tail if q.get("width_mm") is not None]
        if (min(z) < 54 or np.median(z) < 62 or z[-1] < 57
                or len(widths) < 2 or not all(-.40 <= w <= .85 for w in widths)
                or np.ptp(widths) > .85 or np.ptp([q["bias_mm"] for q in recent]) > 3.5
                or any(q["arc90"] > 1.9 or q["pixel"] > 1.6 or q["angle"] > 2.0
                       or q["fit_mm"] > 1.1 or q["fraction"] < .80 for q in tail)):
            return
        # The two original PI embeddings still delimit the change. No extra
        # signed trim, joint command, controller gain or leg-network change.
        self.accelerate = True
        desired = min(1.0, (28 + self.bias) / 24, (22 + self.bias) / 13)
        self.target = max(self.target, min(desired, (.72, .93, 1, 1)[len(recent) - 3]))

    def advance(self, dt):
        old = self.gain
        super().advance(dt)
        if self.accelerate and 0 < dt < .05 and self.gain < self.target:
            self.gain = min(self.target, old + 2.1 * dt)
        return self.gain


class EntryCamera(Gated):
    def __init__(self, mode="normal", early=True, version="start2"):
        super().__init__(mode=mode, early=early)
        assert version in ("start1", "start2", "start3", "short")
        if version != "start1":
            self.sensor = EarlySensor(local=version == "start3")
        self.gate = EntryGate(early=early, fast=version != "short")

    def tick(self, now, vis, valid, dt):
        result = super().tick(now, vis, valid, dt)
        self.used[-1].update(fast=self.gate.accelerate)
        return result
