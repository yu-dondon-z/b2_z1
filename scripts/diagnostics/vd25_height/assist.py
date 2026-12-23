"""Causal auxiliary feedback for the offline VD25 arm. No deployment entry."""

from collections import deque
import numpy as np
from depth_gate import DepthGate
from sleeve import Sleeve


def reject(r):
    if not r.get("valid"):
        return r.get("reason", "no measurement")
    keys = ["fit_mm", "pixel", "arc90", "arc50", "angle", "rim_mm", "bias_mm"]
    if not np.isfinite([r[k] for k in keys]).all():
        return "nonfinite measurement"
    if r["arc90"] > 2.50 or r["arc50"] > 1.50:
        return "end outline mismatch"
    if r["fit_mm"] > 1.55 or r["pixel"] > 2.5 or r["angle"] > 4.5:
        return "uncertain fit"
    if not 22.0 <= r["rim_mm"] <= 125.0:
        return "outside height window"
    if not -52.0 <= r["bias_mm"] <= 15.0:
        return "outside offset window"
    return ""


class Agreement:
    def __init__(self, early):
        self.early = early
        self.last = None
        self.recent = deque(maxlen=6)
        self.target = 0.0
        self.gain = 0.0
        self.block = "waiting for depth"
        self.bias = None

    def lost(self, why="missing or stale"):
        self.recent.clear()
        self.target = 0.0
        self.block = why
        self.bias = None

    def sample(self, row):
        last = self.last
        if last is not None and (
            row["seq"] != last["seq"] + 1
            or not 0.12 <= row["t"] - last["t"] <= 0.46
            or row["generation"] != last["generation"]
        ):
            self.lost("discontinuity")
        self.last = row
        why = reject(row)
        if why:
            self.lost(why)
            return
        self.recent.append(row)
        vals = [r["bias_mm"] for r in self.recent]
        self.bias = float(np.median(vals))
        n = len(vals)
        self.target = 0.0
        self.block = "insufficient samples"
        if n < 3:
            return
        if np.ptp(vals) > 7.0:
            self.lost("inconsistent offsets")
            return
        # The controller has ~23 mm of total vertical authority between the
        # two fitted PI heads. Never exceed either head or use the measured
        # instantaneous height as a 50 Hz position command.
        limit = 1.0
        if n < 6:
            if (
                not self.early
                or np.ptp(vals) > 4.5
                or not all(
                    r["rim_mm"] >= 42.0
                    and r["fit_mm"] <= 1.1
                    and r["arc90"] <= 1.9
                    and r["pixel"] <= 1.6
                    and r["fraction"] >= 0.76
                    and r["angle"] <= 2.0
                    for r in self.recent
                )
            ):
                return
            limit = [0.34, 0.58, 0.80][n - 3]
        self.target = float(np.clip((28.0 + self.bias) / 24.0, 0.0, limit))
        self.block = "" if self.target > 0.0 else "lower end, keep baseline"

    def advance(self, dt):
        if not 0.0 < dt < 0.05:
            self.lost("tick discontinuity")
            self.gain = 0.0
            return 0.0
        self.gain += float(np.clip(self.target - self.gain, -1.15 * dt, 1.05 * dt))
        return self.gain


def perturb(mode, seq, z, im, meta):
    # Never mutate images, metadata or the plane consumed by the main detector.
    if mode == "missing" or (mode == "interrupted" and 40 <= seq < 53):
        z = np.zeros_like(z)
    elif mode == "noisy":
        rng = np.random.default_rng(39852 + seq)
        z = np.where(rng.random(z.shape) < 0.15, 0.0, z + rng.normal(0.0, 0.0015, z.shape))
    elif mode == "stale":
        meta = dict(meta, capture_timestamp=meta["capture_timestamp"] - 0.31)
    elif mode == "blind":
        im = np.zeros_like(im)
    elif mode == "holes":
        rng = np.random.default_rng(10031 + seq)
        z = np.where(rng.random(z.shape) < 0.60, 0.0, z)
    elif mode == "shift":
        z = np.roll(z, 16, axis=1)
    elif mode in ("near", "far"):
        z = z + (0.020 if mode == "far" else -0.020)
    elif mode == "cut":
        im = im.copy()
        im[32:] = 70
    elif mode == "old_encoder":
        meta = dict(meta, arm_encoder_timestamp=meta["arm_encoder_timestamp"] - 0.08)
    return z, im, meta


class Camera(DepthGate):
    def __init__(self, mode="normal", early=True):
        self.sensor = Sleeve()
        self.records = {}
        self.gate = Agreement(early)
        self.mode = mode
        self.used = []

    def capture(self, meta, image, z, packet):
        seq = meta["sequence"]
        # The R5S offline harness shifts the camera clock by 10 seconds.
        row = dict(
            seq=seq,
            generation=meta["capture_generation"],
            t=meta["capture_timestamp"] - 10.0,
            metadata_time=meta["capture_timestamp"],
            valid=False,
        )
        try:
            if not packet.get("valid") or packet["r5s_floor"]["state"] != "frozen":
                raise ValueError("unaccepted packet")
            rear = packet["rear"]
            if (
                not rear.get("valid")
                or rear["sequence"] != seq
                or not abs(rear["capture_timestamp"] - row["metadata_time"]) < 1.0e-6
                or rear["capture_generation"] != row["generation"]
            ):
                raise ValueError("identity mismatch")
            dz, im, aux = perturb(self.mode, seq, z[:190, 120:520], image[:190, 120:520], meta)
            row["t"] = aux["capture_timestamp"] - 10.0
            row.update(self.sensor.read(aux, rear["ground_plane_b"], im, dz), valid=True)
        except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as exc:
            row.update(reason=str(exc))
        row["reject"] = reject(row)
        self.records[seq] = row

    def tick(self, now, vis, valid, dt):
        seq = int(vis.get("sequence", -1))
        item = self.records.get(seq)
        t = float(vis["capture_time"])
        ok = (
            valid
            and item is not None
            and abs(item["t"] - t) < 1.0e-6
            and 0.0 <= now - t <= 0.80
            and 0.0 < dt < 0.05
        )
        if not ok:
            self.gate.lost()
        elif self.gate.last is None or seq != self.gate.last["seq"]:
            self.gate.sample(item)
        gain = self.gate.advance(dt)
        self.used.append(
            dict(
                t=now,
                dt=dt,
                seq=seq,
                capture=t,
                accepted=bool(ok),
                evidence=len(self.gate.recent),
                bias=self.gate.bias,
                target=self.gate.target,
                gain=gain,
                block=self.gate.block,
            )
        )
        return gain
