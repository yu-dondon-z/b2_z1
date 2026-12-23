"""Test image-only perturbations independently of full MuJoCo."""

import unittest
import cv2
import numpy as np
import torch
from paths import read, digest, HERE
from optical import edges
from rim_sensor import paper
from local_mask import correct
from focus_probe import data, run
from transfer import Transfer, OPTICS


class Mask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        cls.raw = list(data("end", "normal"))
        cls.both = list(data("end", "combined"))

    def test_mask_contents(self):
        meta = read(OPTICS / "meta.json")
        self.assertEqual(meta["source"], digest(HERE / "optical.py"))
        self.assertEqual(meta["library"], digest(OPTICS / "library.npz"))
        with np.load(OPTICS / "library.npz") as f:
            self.assertEqual(len(f.files), 29)
            for k in f:
                self.assertEqual(f[k].dtype, np.int8)
                self.assertEqual(set(np.unique(f[k])), {0, 1, 2})

    def test_shape_and_count(self):
        p = Transfer(7)
        q = Transfer(7)
        count = 0
        for m, plane, im, z, h in self.raw:
            raw = z.copy()
            rgb = im.copy()
            left = p.apply("pattern", m["sequence"], z, im, m)
            right = q.apply("permuted", m["sequence"], z, im, m)
            d1 = z != left[0]
            d2 = z != right[0]
            self.assertEqual(p.history[-1], q.history[-1])
            self.assertEqual(d1.sum(), d2.sum())
            self.assertEqual(d1.sum(), p.history[-1]["removed"])
            self.assertTrue((left[0][d1] == 0).all() and (right[0][d2] == 0).all())
            if d1.any():
                body = paper(im)[0].astype(bool)
                self.assertFalse(((d1 | d2) & ~body).any())
                count += int(not np.array_equal(d1, d2))
            self.assertIs(left[1], im)
            self.assertIs(left[2], m)
            np.testing.assert_array_equal(raw, z)
            np.testing.assert_array_equal(rgb, im)
        self.assertGreater(count, 40)

    def test_keeps_clean(self):
        for m, plane, im, z, h in self.raw:
            out, desc = correct(im)
            self.assertIs(out, im)
            self.assertNotEqual(desc, "refined")

    def test_invalid_crop_cannot_appear(self):
        for level in (0, 100, 255):
            im = np.full((190, 400, 3), level, np.uint8)
            out, why = correct(im)
            self.assertIs(im, out)
            self.assertEqual(why, "no initial component")
        for _, _, im, _, _ in data("shorter", "combined"):
            self.assertIs(correct(im)[0], im)

    def test_defocus_is_applied_only_to_color(self):
        t = Transfer(1)
        for m, plane, im, z, h in self.raw:
            d, x, a = t.apply("defocus", m["sequence"], z, im, m)
            self.assertIs(z, d)
            self.assertIs(m, a)
            self.assertFalse(np.array_equal(im, x))
            if correct(x)[1] == "refined":
                self.assertGreater(np.median(edges(x, *paper(x))), 1.6)

    def test_known_sequence(self):
        first = run(self.both, lambda x: x)
        local = run(self.both, lambda x: correct(x)[0])
        self.assertEqual(first["requested"], 0)
        self.assertGreater(local["requested"], 0)
        self.assertGreater(local["passed"], first["passed"])
        self.assertLess(local["peak"], 3.0)

    def test_cohort_has_matching_seeds(self):
        from campaign import cases

        for name in ("defocus", "combined"):
            common = [(j[1], j[2]) for j in cases("trim2", "transfer") if j[5] == name]
            extra = [(j[1], j[2]) for j in cases("trim2", "refine") if j[5] == name]
            self.assertEqual(len(common), 30)
            self.assertEqual(len(set(common)), 30)
            self.assertEqual(common, extra)

    def test_early_bound(self):
        from sensitivity import single

        self.assertFalse(single({"valid": False}))
        f = single(
            dict(
                valid=True, rim_mm=14.0, bias_mm=0.0, pixel=0.0, angle=0.0, fit_mm=1.0, arc90=0.3, arc50=0.1
            )
        )
        self.assertTrue(f["arc_ok"])
        self.assertFalse(f["height_ok"])
        self.assertFalse(f["width_support"])


if __name__ == "__main__":
    unittest.main()
