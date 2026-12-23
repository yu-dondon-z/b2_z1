"""Offline regression checks. Run under the crack_vision Python environment."""

import unittest
import json
import numpy as np
import torch
from depth_gate import Evidence, DepthGate
from rim_sensor import Rim
from policy import WORK, LEGS, ARM
from speed import load
from feedback_trace import Dispatch


def record(seq, **extra):
    r = dict(
        seq=seq, t=0.30 * seq, generation=7, valid=True, rim_mm=61.0, bias_mm=-2.0, fit_mm=0.8, pixel=1.3
    )
    r.update(extra)
    return r


def locked(gain=True):
    gate = Evidence()
    for seq in range(1, 7):
        gate.sample(record(seq, bias_mm=-2.0 if gain else -34.0))
    return gate


class Gating(unittest.TestCase):
    def test_needs_six_different_frames(self):
        e = Evidence()
        for k in range(1, 6):
            e.sample(record(k))
            self.assertEqual(e.target, 0.0)
        e.sample(record(6))
        self.assertEqual(e.target, 1.0)
        self.assertLessEqual(e.advance(0.02), 0.009001)
        self.assertEqual(locked(False).target, 0.0)

    def test_wrong_clock_and_generation(self):
        for invalid in [record(6), record(8), record(7, t=3.1), record(7, generation=8), record(7, t=0.7)]:
            e = locked()
            e.sample(invalid)
            self.assertLessEqual(len(e.recent), 1)
            self.assertEqual(e.target, 0.0)

    def test_unreliable_fit(self):
        for kv in [
            dict(fit_mm=1.6),
            dict(pixel=3.0),
            dict(bias_mm=-21.0),
            dict(rim_mm=20.0),
            dict(valid=False),
            dict(bias_mm=float("nan")),
            dict(rim_mm=140.0),
        ]:
            e = locked()
            e.sample(record(7, **kv))
            self.assertEqual(e.target, 0.0)

    def test_slew_and_reset(self):
        e = locked()
        for _ in range(120):
            e.advance(0.02)
        self.assertEqual(e.gain, 1.0)
        e.lost()
        self.assertAlmostEqual(e.advance(0.02), 0.982)
        self.assertEqual(e.advance(0.05), 0.0)
        self.assertEqual(len(e.recent), 0)

    def test_repeat_frame_cannot_accrue_credit(self):
        gate = DepthGate("normal")
        gate.records[1] = record(1)
        for _ in range(30):
            out = gate.tick(0.70, dict(sequence=1, capture_time=0.30), True, 0.02)
            self.assertEqual(out, 0.0)
        self.assertEqual(len(gate.gate.recent), 1)

    def test_future_or_time_mismatch(self):
        for capture, now in ((1.8, 1.7), (1.8, 3.0), (2.00, 2.25)):
            gate = DepthGate("normal")
            gate.gate = locked()
            gate.records[6] = record(6)
            gate.tick(now, dict(sequence=6, capture_time=capture), True, 0.02)
            self.assertEqual(gate.gate.target, 0.0)
            self.assertFalse(gate.used[-1]["accepted"])

    def test_no_depth_and_no_calibration(self):
        sensor = Rim()
        with np.load(WORK / "probes/end/0/0039.npz") as data:
            e = json.loads(str(data["meta"]))
            with self.assertRaises(ValueError):
                sensor.read(e["meta"], e["plane"], data["image"], np.zeros_like(data["z"]))
            meta = e["meta"].copy()
            del meta["unregistered_T_base_camera"]
            with self.assertRaises(ValueError):
                sensor.read(meta, e["plane"], data["image"], data["z"])
            meta = e["meta"].copy()
            meta["arm_encoder_timestamp"] -= 0.1
            with self.assertRaises(ValueError):
                sensor.read(meta, e["plane"], data["image"], data["z"])
            r = sensor.read(e["meta"], e["plane"], data["image"], data["z"])
            self.assertTrue(0.0 < r["rim_mm"] < 125.0)


class Actors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.system = load(WORK / "models/line1")
        with np.load(WORK / "probes/line1_velocity.npz") as z:
            cls.x = torch.from_numpy(z["input"][350:417])

    def setUp(self):
        self.policy = torch.jit.optimized_execution(False)
        self.policy.__enter__()

    def tearDown(self):
        self.policy.__exit__(None, None, None)

    def test_pose_and_arm_axis_isolation(self):
        z = self.x.clone()
        h = torch.zeros(len(z), 22)
        a, _, _ = self.system(z, h)
        z[:, 3:10] += 0.025
        for shift in (16, 34, 52):
            z[:, [shift + j for j in (8, 16, 17)]] += 0.015
        z[:, 71:74] = torch.tensor([0.93, -0.36, 0.02])
        b, _, _ = self.system(z, h)
        self.assertTrue(torch.equal(a[:, :, LEGS], b[:, :, LEGS]))
        self.assertGreater(float(abs(a[:, :, ARM] - b[:, :, ARM]).max()), 0.01)

    def test_integration_disabled(self):
        for col, value in ((76, 0.0), (75, 0.05), (75, -0.01), (74, 0.801), (74, -0.01), (0, 0.0)):
            z = self.x.clone()
            z[:, col] = value
            h = torch.full((len(z), 22), 0.04)
            _, new, report = self.system(z, h)
            self.assertFalse(torch.any(new[:, 16:20]))
            self.assertFalse(torch.any(report[:, 16:27]))

    def test_held_and_paused(self):
        obs = self.x[0, :70].numpy()
        d = Dispatch(WORK / "models/line1")
        for k, status in enumerate(({}, dict(rear_memory_used=True), dict(rear_target_held=True), {})):
            t = (0.04, 0.06, 0.08, 0.16)[k]
            vis = dict(
                valid=True,
                capture_time=t - 0.36,
                sequence=12,
                source_status=dict(rear_tangent_b=[1.0, 0.0, 0.0], **status),
            )
            d.accept(t, vis)
            d(None, obs, None, 1.0)
            if k:
                self.assertEqual(float(abs(d.rows[-1]["speed"][16:27]).max()), 0.0)
                self.assertFalse(torch.any(d.state[:, 16:20]))
        with self.assertRaises(ValueError):
            d(None, obs, None, 1.0)

    def test_invalid_observation(self):
        d = Dispatch(WORK / "models/line1")
        for x in (np.full(70, np.nan), np.full(70, np.inf), np.zeros(69)):
            with self.assertRaises(ValueError):
                d(None, x, None, 1.0)


if __name__ == "__main__":
    unittest.main()
