"""Time-matched depth evidence for a slow Z1-only vertical gain. No correction
to the leg policy, detector, action postprocessing, or the original stop logic.
"""

from contextlib import contextmanager
from unittest.mock import patch
from collections import deque
import json
import numpy as np
from rim_sensor import Rim


class Evidence:
    def __init__(self):
        self.recent = deque(maxlen=6)
        self.last = None
        self.target = 0.0
        self.gain = 0.0

    def lost(self):
        self.target = 0.0
        self.recent.clear()

    def sample(self, row):
        if self.last is not None and (
            row["seq"] != self.last["seq"] + 1
            or not 0.0 < row["t"] - self.last["t"] <= 0.46
            or row["generation"] != self.last["generation"]
        ):
            self.lost()
        self.last = row
        if (
            not row["valid"]
            or row["fit_mm"] > 1.55
            or row["pixel"] > 2.5
            or row["rim_mm"] < 22.0
            or row["rim_mm"] > 125.0
            or not -52.0 <= row["bias_mm"] <= 15.0
        ):
            self.lost()
            return
        self.recent.append(row["bias_mm"])
        self.target = 0.0
        if len(self.recent) == 6 and np.ptp(self.recent) <= 7.0:
            # With nominal FK the two vertical fits settle ~23 mm apart.
            # A sleeve already ~25 mm below the nominal estimate gets no boost.
            self.target = float(np.clip((25.0 + np.median(self.recent)) / 23.0, 0.0, 1.0))

    def advance(self, dt):
        if not 0.0 < dt < 0.05:
            self.lost()
            self.gain = 0.0
        self.gain += float(np.clip(self.target - self.gain, -0.90 * dt, 0.45 * dt))
        return self.gain


class DepthGate:
    def __init__(self, mode):
        self.sensor = Rim()
        self.records = {}
        self.gate = Evidence()
        self.mode = mode
        self.used = []

    def capture(self, meta, image, z, packet):
        seq = meta["sequence"]
        # Offline harness only. vd24_dynamic.Vision.observe adds 10 s at capture
        # and vd24_gait/vision_test.acquire subtracts the same origin on delivery.
        row = dict(
            seq=seq,
            generation=meta["capture_generation"],
            t=meta["capture_timestamp"] - 10.0,
            metadata_time=meta["capture_timestamp"],
            valid=False,
        )
        rear = packet["rear"]
        try:
            if not packet.get("valid") or packet["r5s_floor"]["state"] != "frozen":
                raise ValueError("unaccepted packet")
            if rear["sequence"] != seq or abs(rear["capture_timestamp"] - row["metadata_time"]) > 1.0e-6:
                raise ValueError("identity mismatch")
            local = z[:190, 120:520]
            if self.mode == "missing" or (self.mode == "interrupted" and 40 <= seq < 53):
                local = np.zeros_like(local)
            elif self.mode == "noisy":
                rng = np.random.default_rng(39852 + seq)
                local = np.where(
                    rng.random(local.shape) < 0.15, 0.0, local + rng.normal(0.0, 0.0015, local.shape)
                )
            elif self.mode == "stale":
                row["t"] -= 0.31
            res = self.sensor.read(meta, rear["ground_plane_b"], image[:190, 120:520], local)
            row.update(res, valid=True)
        except (ValueError, KeyError, np.linalg.LinAlgError) as err:
            row.update(reason=str(err))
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
            and dt < 0.05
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
                target=self.gate.target,
                gain=gain,
            )
        )
        return gain

    @contextmanager
    def recording(self, log):
        import vd24_mount

        fn = vd24_mount.FloorSession.process

        def process(instance, packet_fn, fm, fi, rm, ri, depth, sensor):
            packet, meta = fn(instance, packet_fn, fm, fi, rm, ri, depth, sensor)
            self.capture(meta, ri, depth, packet)
            return packet, meta

        try:
            with patch.object(vd24_mount.FloorSession, "process", process):
                yield
        finally:
            log.parent.mkdir(exist_ok=True, parents=True)
            (log.parent / "rim.json").write_text(
                json.dumps(
                    dict(mode=self.mode, records=list(self.records.values()), used=self.used),
                    default=lambda x: x.tolist(),
                    allow_nan=False,
                )
            )
