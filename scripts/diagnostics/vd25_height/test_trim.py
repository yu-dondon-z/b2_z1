"""Regression checks for the optional offline trim and diagnostics."""

import unittest

import cv2
import numpy as np
import torch

from paths import BASE, OUT, read
from speed import load
from stabilized import Settled
from test_height import row
from evidence import load_scores, pair_stats, faults
from reserved import specification, GROUPS
from surface import field_data


def packet(i, up=False, **kw):
    x = dict(bias_mm=-34.0 if up else 5.0, rim_mm=39.0 if up else 56.0, width_mm=-0.1 if up else 0.25)
    x.update(kw)
    return row(i, **x)


def observe(controller, item):
    controller.sample(item)
    for j in range(15):
        controller.advance(0.02)


class Bounded(unittest.TestCase):
    def test_require_six_fresh(self):
        for direction in (True, False):
            g = Settled()
            for i in range(5):
                observe(g, packet(i, direction))
                self.assertEqual(g.want, 0.0)
                self.assertEqual(g.trim, 0.0)
            for i in range(5, 20):
                observe(g, packet(i, direction))
            self.assertEqual(g.gain, 0.0 if direction else 1.0)
            self.assertAlmostEqual(g.trim, -0.24 if direction else 7.0 / 23.0)
            self.assertLessEqual(abs(g.trim), 0.32)

    def test_withdrawal(self):
        for up in (True, False):
            for change in (
                dict(generation=9),
                dict(valid=False),
                dict(t=10.0),
                dict(bias_mm=19.0),
                dict(width_mm=None),
                dict(width_mm=float("nan")),
                dict(width_mm=2.0),
                dict(arc90=2.2),
                dict(rim_mm=21.0),
                dict(pixel=3.0),
            ):
                g = Settled()
                for i in range(15):
                    observe(g, packet(i, up))
                self.assertNotEqual(g.trim, 0.0)
                prev = abs(g.trim)
                g.sample(packet(15, up, **change))
                self.assertEqual(g.want, 0.0)
                g.advance(0.02)
                self.assertLess(abs(g.trim), prev)
                for _ in range(30):
                    g.advance(0.02)
                self.assertEqual(g.trim, 0.0)

    def test_hysteresis_not_entry(self):
        g = Settled()
        for i in range(10):
            observe(g, packet(i, True, rim_mm=50.0))
        self.assertEqual(g.trim, 0.0)
        for i in range(10, 20):
            observe(g, packet(i, True))
        self.assertAlmostEqual(g.trim, -0.24)
        for i in range(20, 32):
            observe(g, packet(i, True, rim_mm=50.0))
            self.assertAlmostEqual(g.trim, -0.24)
        observe(g, packet(32, True, rim_mm=62.1))
        self.assertEqual(g.trim, 0.0)
        # A single high point disallows renewed lift.
        observe(g, packet(33, True, rim_mm=50.0))
        self.assertEqual(g.trim, 0.0)

    def test_missing_clears(self):
        for up in (True, False):
            g = Settled()
            for i in range(20):
                observe(g, packet(i, up))
            g.lost()
            self.assertEqual(len(g.recent), 0)
            self.assertEqual(g.want, 0.0)
            self.assertEqual(g.target, 0.0)
            g.advance(0.05)
            self.assertEqual(g.trim, 0.0)
            self.assertEqual(g.gain, 0.0)

    def test_lowering_veto(self):
        for change in (
            dict(width_mm=-0.1),
            dict(width_mm=0.75),
            dict(bias_mm=1.0),
            dict(rim_mm=41.0),
            dict(fraction=0.74),
            dict(arc90=1.91),
        ):
            g = Settled()
            for i in range(15):
                observe(g, packet(i, **change))
            self.assertEqual(g.want, 0.0)
            self.assertEqual(g.trim, 0.0)

    def test_bounds_after_noise(self):
        rng = np.random.default_rng(2170)
        g = Settled()
        for i in range(1200):
            if i % 30 < 10:
                observe(g, packet(i, i % 60 < 30))
            else:
                observe(
                    g, packet(i, rim_mm=float(rng.uniform(8, 132)), bias_mm=float(rng.uniform(-64, 22)))
                )
            self.assertTrue(-0.24 <= g.trim <= 0.32 and 0 <= g.gain <= 1)
            self.assertTrue(-0.24 <= g.want <= 0.32)
            if g.want != 0.0:
                self.assertEqual(len(g.recent), 6)

    def test_actor(self):
        torch.set_num_threads(1)
        baseline = load(BASE / "models/line1")
        steady = load(OUT / "models/steady1")
        trim = load(OUT / "models/trim1")
        with np.load(OUT / "optics/trim2_velocity.npz") as f:
            raw = torch.from_numpy(f["input"][::4])
        with torch.inference_mode(), torch.jit.optimized_execution(False):
            h = torch.zeros(len(raw), 22)
            a = baseline(raw[:, :77], h)
            b = trim(raw, h)
            self.assertFalse(torch.equal(a[0], b[0]))
            self.assertTrue(torch.equal(a[1], b[1]) and torch.equal(a[2], b[2]))
            self.assertTrue(
                torch.equal(
                    a[0][:, :, list(range(8)) + list(range(9, 13))],
                    b[0][:, :, list(range(8)) + list(range(9, 13))],
                )
            )
            raw[:, 77] = 0.66
            raw[:, 78] = 0.0
            self.assertTrue(torch.equal(steady(raw[:, :78], h)[0], trim(raw, h)[0]))
            for u in (float("nan"), float("inf"), -0.34, 0.33):
                raw[:, 78] = u
                self.assertTrue(torch.equal(a[0], trim(raw, h)[0]))


class Metrics(unittest.TestCase):
    def test_snapshot(self):
        for group in GROUPS:
            for i in range(10):
                metadata = read(OUT / "reserved_plan.json")["cases"][GROUPS.index(group) * 10 + i]
                self.assertEqual(specification(group, i), metadata)
        self.assertEqual(
            {specification(group, i)["seed"] for group in GROUPS for i in range(10)},
            set(range(65710, 65740)),
        )

    def test_pair_mismatch(self):
        a = load_scores("trim2", "primary")
        with self.assertRaises(AssertionError):
            pair_stats(a, [dict(a[0], road_key="changed")] + a[1:])
        with self.assertRaises(AssertionError):
            pair_stats(a, [dict(a[0], seed=120)] + a[1:])

    @unittest.skipUnless("frames" in read(OUT / "observation.json"), "requires private field camera records")
    def test_surface(self):
        cv2.setNumThreads(1)
        item = next(
            x for x in read(OUT / "observation.json")["frames"] if x["release"] == "R5R" and x["seq"] == 172
        )
        v, layers, _ = field_data(item)
        self.assertLess(v["p10_4"], v["p10_7"])
        self.assertGreater(v["n4"], v["n7"])
        self.assertFalse(np.any(layers["adjacent"] & layers["mask"]))
        self.assertLess(abs(v["floor_p50"]), 4.0)
        self.assertFalse(item["eligible"])

    def test_protections(self):
        a = faults("trim2")
        self.assertEqual(sum(v["calls"] == 0 for v in a), 5)
        self.assertEqual(sum(v["end"] == "prone_hold" for v in a), 3)


if __name__ == "__main__":
    unittest.main()
