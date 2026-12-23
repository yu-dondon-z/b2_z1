"""Pure offline regression tests. Use python -m unittest -v test_height."""

import copy
import json
import unittest
import numpy as np
import torch
import cv2
from paths import BASE, OUT
from assist import reject
from scale_guard import Checked, Guarded, Auxiliary
from sensor_check import run
from speed import load


def row(i, **kw):
    d = dict(
        seq=i,
        t=0.3 * i,
        generation=2,
        valid=True,
        fit_mm=0.9,
        arc90=1.0,
        arc50=0.65,
        angle=0.3,
        pixel=0.4,
        bias_mm=-3.0,
        rim_mm=66.0,
        width_mm=0.2,
        fraction=0.84,
    )
    d.update(kw)
    return d


class AgreementTest(unittest.TestCase):
    def test_minimum(self):
        g = Guarded(True)
        for i, limit in enumerate([0.0, 0.0, 0.34, 0.58, 0.80, 1.0]):
            g.sample(row(i))
            self.assertAlmostEqual(g.target, limit)
        g = Guarded(False)
        for i in range(6):
            g.sample(row(i))
            self.assertEqual(g.target, float(i == 5))

    def test_range(self):
        for wrong in [
            dict(width_mm=None),
            dict(width_mm=1.5),
            dict(width_mm=-1.7),
            dict(width_mm=float("nan")),
            dict(rim_mm=24.0),
            dict(bias_mm=-30.0),
        ]:
            g = Guarded(True)
            for i in range(15):
                g.sample(row(i, **wrong))
                self.assertEqual(g.target, 0.0)

    def test_reset(self):
        for item in (
            row(7),
            row(5),
            row(6, t=1.5001),
            row(6, generation=3),
            row(6, valid=False),
            row(6, t=2.3),
            row(6, bias_mm=14.0),
        ):
            g = Guarded(True)
            for i in range(6):
                g.sample(row(i))
            self.assertEqual(g.target, 1.0)
            g.sample(item)
            self.assertEqual(g.target, 0.0)
            self.assertLessEqual(len(g.recent), 1)

    def test_rate(self):
        g = Guarded(True)
        for i in range(6):
            g.sample(row(i))
        self.assertAlmostEqual(g.advance(0.02), 0.021)
        for _ in range(80):
            g.advance(0.02)
        self.assertEqual(g.gain, 1.0)
        g.lost()
        self.assertAlmostEqual(g.advance(0.02), 0.977)
        self.assertEqual(g.advance(0.05), 0.0)
        self.assertEqual(g.advance(-0.01), 0.0)

    def test_reject(self):
        for bad in (
            dict(arc90=3.0),
            dict(arc50=1.7),
            dict(fit_mm=1.6),
            dict(pixel=2.6),
            dict(rim_mm=21.9),
            dict(bias_mm=-53.0),
            dict(bias_mm=16.0),
            dict(rim_mm=np.nan),
            dict(arc90=np.inf),
            dict(valid=False),
        ):
            self.assertTrue(reject(row(4, **bad)))

    def test_repeated_capture(self):
        a = Auxiliary()
        a.records[3] = row(3)
        v = dict(sequence=3, capture_time=0.90)
        for i in range(15):
            self.assertEqual(a.tick(1.25 + i * 0.02, v, True, 0.02), 0.0)
        self.assertEqual(len(a.gate.recent), 1)
        a.tick(1.73, v, True, 0.02)
        self.assertEqual(len(a.gate.recent), 0)
        a.records[4] = row(4)
        a.tick(1.74, dict(sequence=4, capture_time=1.2001), True, 0.02)
        self.assertEqual(len(a.gate.recent), 0)
        a.tick(1.76, dict(sequence=4, capture_time=1.2), False, 0.02)
        self.assertEqual(len(a.gate.recent), 0)


class ImagesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        with np.load(BASE / "probes/end/0/0021.npz") as z:
            meta = json.loads(str(z["meta"]))
            cls.m = meta["meta"]
            cls.plane = meta["plane"]
            cls.image = z["image"]
            cls.depth = z["z"]
        cls.s = Checked()

    def test_pose_and_shape(self):
        m = self.m
        r = self.s.read(m, self.plane, self.image, self.depth)
        self.assertLess(r["arc90"], 2.0)
        self.assertLess(abs(r["width_mm"]), 0.6)
        with self.assertRaises(ValueError):
            self.s.read(m, self.plane, self.image[:90], self.depth[:90])
        with self.assertRaises(ValueError):
            self.s.read(m, self.plane, self.image, np.zeros_like(self.depth))
        with self.assertRaises(ValueError):
            self.s.read(m, self.plane, np.zeros_like(self.image), self.depth)
        with self.assertRaises(ValueError):
            self.s.read(m, [0, 0, 0.5, 0.2], self.image, self.depth)
        for mod in (
            dict(arm_joint_names=[]),
            dict(arm_encoder_timestamp=m["capture_timestamp"] - 0.041),
            dict(arm_encoder_timestamp=np.nan),
            dict(depth_unit_m=0.001),
            dict(depth_aligned_to_rgb=False),
            dict(camera_name="front"),
            dict(T_base_camera=np.zeros((4, 4))),
            dict(arm_joint_positions_rad=[0.0] * 5),
            dict(arm_joint_positions_rad=[np.nan] * 6),
        ):
            with self.assertRaises(ValueError):
                self.s.read(dict(m, **mod), self.plane, self.image, self.depth)

    def test_no_mutation(self):
        m = copy.deepcopy(self.m)
        p = dict(
            valid=True,
            r5s_floor=dict(state="frozen"),
            rear=dict(
                valid=True,
                sequence=m["sequence"],
                capture_generation=m["capture_generation"],
                capture_timestamp=m["capture_timestamp"],
                ground_plane_b=self.plane,
            ),
        )
        im = np.pad(self.image, ((0, 290), (120, 120), (0, 0)))
        z = np.pad(self.depth, ((0, 290), (120, 120)))
        for mode in (
            "normal",
            "stale",
            "noisy",
            "holes",
            "near",
            "far",
            "cut",
            "shift",
            "old_encoder",
            "missing",
        ):
            c = Auxiliary(mode)
            c.capture(m, im, z, p)
            self.assertEqual(m, self.m)
            np.testing.assert_equal(im[:190, 120:520], self.image)
            np.testing.assert_equal(z[:190, 120:520], self.depth)
        c = Auxiliary()
        p["rear"]["capture_generation"] += 1
        c.capture(m, im, z, p)
        self.assertFalse(c.records[m["sequence"]]["valid"])

    def test_extended_tool(self):
        for mode in ("normal", "near", "far", "range-10", "range-5", "range5", "range10", "noisy"):
            a, _ = run("longer", mode, self.s, Guarded)
            self.assertEqual(a["peak"], 0.0)
        for mode in ("near", "far", "top_cut", "cut_edge", "old_encoder"):
            a, _ = run("end", mode, self.s, Guarded)
            self.assertEqual(a["peak"], 0.0)


class NetworksTest(unittest.TestCase):
    def test_gated_branch(self):
        torch.set_num_threads(1)
        model = load(OUT / "models/steady1")
        base = load(BASE / "models/line1")
        legs = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12]
        with np.load(BASE / "probes/depth1_velocity.npz") as f:
            x = torch.from_numpy(f["input"][::3])
        with torch.inference_mode(), torch.jit.optimized_execution(False):
            h = torch.randn(len(x), 22) * 0.01
            a = base(x[:, :77], h)
            for alpha in (0.0, -1.0, 1.01, float("nan"), 1.0, 0.36):
                x[:, 77] = alpha
                b = model(x, h)
                self.assertTrue(torch.equal(a[0][:, :, legs], b[0][:, :, legs]))
                self.assertTrue(torch.equal(a[1], b[1]))
                self.assertTrue(torch.equal(a[2], b[2]))
                self.assertEqual(torch.equal(a[0], b[0]), alpha not in (1.0, 0.36))


if __name__ == "__main__":
    unittest.main()
