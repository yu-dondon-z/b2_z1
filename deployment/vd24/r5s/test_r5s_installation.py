"""R5S regression using synthetic poses and isolated camera packets. No native transport."""

import io
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(ROOT / "python/vision")]
from control import ARM, LEGS, JOINTS, STAND
from live_control import mirror_observation70
from vd24_board import dual_camera_input
from vd24_mount import (
    ARM_IDS,
    HOVER,
    ARM_HEIGHT_M,
    ARM_LATERAL_M,
    HoverCamera,
    LateralRelief,
    paired_actions,
    hover_epoch,
    verified,
)
from vd24_registration import level, register, extrinsic, angle, plane
from vd24_mount_guard import MountedWalkingGuard
from vd24_cycle import WalkingGuard
from vd24_tool_audit import estimate, end_center


def rig():
    T = np.eye(4)
    T[:3, 3] = [-0.43, 0.0, 0.026]
    T[:3, :3] = Rotation.from_euler("zyx", [0.1, 0.3, 0.1]).as_matrix()
    R = Rotation.from_euler("y", -8.0, degrees=True).as_matrix()
    n = R.T[:, 2]
    shift = T[:3, 3] - R @ T[:3, 3] + np.array([0.0, 0.0, 0.03])
    a = np.r_[n, 0.52 + shift[2]]
    b = np.array([0.0, 0.0, 1.0, 0.52])
    return T, a, b


def feet():
    return np.array([[x, y, -0.488] for x in [0.3, -0.3] for y in [0.2, -0.2]])


class RegistrationTests(unittest.TestCase):
    def test_sign_and_camera_pivot(self):
        T, a, b = rig()
        fit = register(T, [(i * 0.25, a, b) for i in range(5)])
        self.assertAlmostEqual(fit.angle_deg, 8.0)
        self.assertAlmostEqual(fit.dz, 0.03)
        np.testing.assert_allclose(fit.reproject(T, a), b, atol=1.0e-10)
        np.testing.assert_allclose(fit.corrected(T).T @ b, T.T @ a, atol=1.0e-10)
        self.assertAlmostEqual(T[2, 3], 0.026)

    def test_no_offset_on_matched_data(self):
        T, _, b = rig()
        fit = register(T, [(i * 0.2, b, b) for i in range(5)])
        np.testing.assert_array_equal(fit.corrected(T), T)
        self.assertEqual(angle(b[:3], b[:3]), 0.0)

    def test_reject_scale_flip_and_nan(self):
        for pose in (np.eye(3), np.diag([-1, 1, 1, 1]), np.eye(4) * 2, np.full((4, 4), np.nan)):
            with self.assertRaises(ValueError):
                extrinsic(pose)
        for p in ([0, 0, -1, 0.5], [0.0, 0.0, 0.91, 0.5], [0, 0, 1, 0.8], [0, 0, 1, np.inf]):
            with self.assertRaises(ValueError):
                plane(p)

    def test_minimum_span_and_distinctness(self):
        T, a, b = rig()
        for times in (
            [],
            [0, 0.2, 0.4, 0.6],
            [0, 0.2, 0.2, 0.4, 0.6],
            [0, 0.3, 0.2, 0.6, 0.8],
            np.arange(5) * 0.1,
        ):
            with self.assertRaises(ValueError):
                register(T, [(t, a, b) for t in times])

    def test_shape_and_foot_support(self):
        np.testing.assert_allclose(level(feet(), [0.0, 0.0, 1.0])[0], rig()[2])
        points = feet()
        points[0, 2] += 0.04
        for p in (points, feet()[:3], np.zeros((4, 3))):
            with self.assertRaises(ValueError):
                level(p, [0.0, 0.0, 1.0])

    def test_no_outlier_or_excessive_shift(self):
        T, a, b = rig()
        for items in (
            [a] * 4 + [a + [0, 0, 0, 0.02]],
            [a + [0, 0, 0, 0.08]] * 5,
            [[0.28, 0, np.sqrt(1 - 0.28**2), 0.60]] * 5,
        ):
            with self.assertRaises(ValueError):
                register(T, [(i * 0.3, x, b) for i, x in enumerate(items)])


class Acquisition(unittest.TestCase):
    def setUp(self):
        self.T, self.raw, self.true = rig()
        self.legs = SimpleNamespace(evaluate=lambda q, qd: (feet(), None))
        self.cam = HoverCamera(self.legs)
        self.epoch = 2.0

    def step(self, i, offset=0.0, override=None, feedback=None, mutate=None, period=0.25, gen=1):
        t = 2.0 + i * period
        fm = dict(capture_generation=gen, sequence=i, capture_timestamp=t)
        rm = dict(fm, T_base_camera=self.T.tolist())
        if mutate:
            mutate(fm, rm)
        q = STAND.copy()
        q[ARM] = HOVER
        s = dict(
            q=q,
            qd=np.zeros(18),
            gravity_b=[0, 0, -1],
            gyro_b=[0, 0, 0],
            b2_receipt=t,
            z1_receipt=t,
            fault=False,
        )
        s.update(feedback or {})

        def detector(front, fi, rear, ri, z):
            adjusted = "unregistered_T_base_camera" in rear
            if adjusted:
                self.assertAlmostEqual(rear["T_base_camera"][2][3], 0.056)
            p = (self.true if adjusted else self.raw).copy()
            p[3] += offset
            r = dict(
                fm,
                valid=True,
                ground_plane_b=p,
                ground_source="rear_aligned_depth_ransac",
                ground_inlier_ratio=0.94,
                ground_rms_m=0.004,
                ground_depth_points=4000,
            )
            r.update(override or {})
            return dict(valid=True, front=dict(fm, valid=True), rear=r)

        packet, out = self.cam.capture(detector, fm, None, rm, None, None, s, self.epoch)
        np.testing.assert_array_equal(rm["T_base_camera"], self.T)
        return packet, out

    def fit(self):
        for i in range(5):
            p, m = self.step(i)
            self.assertFalse(p["valid"])
            self.assertNotIn("unregistered_T_base_camera", m)
        self.assertEqual(p["r5s_floor"]["state"], "validating")

    def test_future_holdout_frozen_and_not_refit(self):
        self.fit()
        packet, m = self.step(5)
        self.assertTrue(verified(packet, self.epoch))
        self.assertFalse(verified(packet, self.epoch + 1))
        self.assertTrue(packet["valid"])
        for i in range(6, 10):
            p2, m2 = self.step(i, offset=0.022, feedback=dict(qd=np.ones(18)))
            self.assertTrue(p2["valid"])
            self.assertEqual(m2["T_base_camera"], m["T_base_camera"])
            self.assertEqual(p2["r5s_floor"]["count"], 5)

    def test_high_cadence_not_confused_with_independent_fit(self):
        for i in range(15):
            p, _ = self.step(i, period=0.05)
        self.assertFalse(p["valid"])
        for i in range(15, 21):
            p, _ = self.step(i, period=0.05)
        self.assertTrue(p["valid"])

    def test_no_holdout_reuse(self):
        self.fit()
        with self.assertRaises(ValueError):
            self.step(4)
        self.assertFalse(self.cam.session.validated)

    def test_reject_bad_holdout_until_new_epoch(self):
        self.fit()
        p, _ = self.step(5, offset=0.013)
        self.assertFalse(p["valid"])
        with self.assertRaises(ValueError):
            self.step(6)
        self.epoch = 4.0
        p, _ = self.step(8)
        self.assertFalse(p["valid"])
        self.assertEqual(p["r5s_floor"]["count"], 1)

    def test_different_camera_or_transform(self):
        self.fit()
        with self.assertRaises(ValueError):
            self.step(5, gen=2)
        self.setUp()
        self.fit()

        def alter(f, r):
            r["T_base_camera"][0][3] += 0.002

        with self.assertRaises(ValueError):
            self.step(5, mutate=alter)

    def test_stale_or_moving_inputs(self):
        for bad in (
            dict(gyro_b=[0, 0, 0.12]),
            dict(qd=np.full(18, 0.14)),
            dict(fault=True),
            dict(b2_receipt=1.0),
            dict(z1_receipt=np.nan),
            dict(q=np.zeros(18)),
            dict(repeated_moving_feedback=True),
        ):
            self.setUp()
            self.step(0)
            p, _ = self.step(1, feedback=bad)
            self.assertFalse(p["valid"])
            self.assertEqual(p["r5s_floor"]["count"], 0)

    def test_depth_quality_gate(self):
        for bad in (
            dict(ground_depth_points=499),
            dict(ground_rms_m=0.009),
            dict(ground_inlier_ratio=0.2),
            dict(ground_rms_m=np.nan),
            dict(ground_source="model"),
        ):
            self.setUp()
            self.fit()
            p, _ = self.step(5, override=bad)
            self.assertFalse(p["valid"])

    def test_expired_confirmation(self):
        self.fit()
        p, _ = self.step(9)
        self.assertFalse(p["valid"])
        self.assertEqual(p["r5s_floor"]["state"], "rejected")

    def test_dynamic_tilt_rejected(self):
        self.fit()
        self.step(5)
        p, _ = self.step(6, override=dict(ground_plane_b=self.raw))
        self.assertFalse(p["valid"])
        self.assertFalse(verified(p, self.epoch))

    def test_epoch_and_stale_pair(self):
        self.assertEqual(hover_epoch(-1.0, "arm_prepare_vd22", "raising", 2.0), -1.0)
        self.assertEqual(hover_epoch(-1.0, "arm_prepare_vd22", "await_visual", 2.0), 2.0)
        self.assertEqual(hover_epoch(2.0, "ready", "ready", 3.0), 2.0)
        self.assertEqual(hover_epoch(2.0, "tracking", None, 4.0), 2.0)
        self.assertEqual(hover_epoch(2.0, "arm_return_vd22", None, 5.0), -1.0)
        self.epoch = 2.3
        p, _ = self.step(1)
        self.assertEqual(p["r5s_floor"]["state"], "inactive")

    def test_no_early_walk_even_with_stale_previous_success(self):
        self.fit()
        p, _ = self.step(5)
        eng = SimpleNamespace(prepare_only=False, mount_adapter=True, hover_since=3.0)
        for key in ("2", "9", "B", None):
            self.assertEqual(
                dual_camera_input(eng, {}, key, p, {}, 6.0), (None if key == "2" else key, None)
            )

    def test_inconsistent_metadata_rejected(self):
        with self.assertRaises(ValueError):
            self.step(0, mutate=lambda f, r: f.update(sequence=2))
        self.setUp()
        with self.assertRaises(ValueError):
            self.step(0, mutate=lambda f, r: f.update(capture_timestamp=2.1))
        self.setUp()
        with self.assertRaises(ValueError):
            self.step(0, mutate=lambda f, r: r.update(unregistered_T_base_camera=np.eye(4)))


class Inference(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(70, dtype=np.float32) * 0.001
        self.x[5] = -0.38
        self.calls = []

    def infer(self, pair):
        self.calls.append(pair.copy())
        return np.repeat((pair[:, 4] + pair[:, 5])[:, None], 18, axis=1)

    def test_exact_zero_blend(self):
        out = paired_actions(self.infer, self.x, mirror_observation70, 0.0)
        self.assertEqual(len(self.calls), 1)
        np.testing.assert_array_equal(out, self.infer(self.calls[0]))

    def test_outputs_and_mirror_are_separate(self):
        np.testing.assert_array_equal(ARM_IDS, ARM)
        before = self.x.copy()
        out = paired_actions(self.infer, self.x, mirror_observation70, 0.5)
        self.assertEqual(len(self.calls), 2)
        a, b = self.calls
        np.testing.assert_array_equal(self.x, before)
        np.testing.assert_array_equal(a[0], self.x)
        self.assertAlmostEqual(b[0, 4], before[4] + 0.5 * ARM_LATERAL_M)
        self.assertAlmostEqual(b[0, 5], before[5] + 0.5 * ARM_HEIGHT_M)
        np.testing.assert_array_equal(b[1], mirror_observation70(b[0]))
        np.testing.assert_array_equal(out[:, LEGS], self.infer(a)[:, LEGS])
        np.testing.assert_array_equal(out[:, ARM], self.infer(b)[:, ARM])
        np.testing.assert_array_equal(a[:, 10:], b[:, 10:])

    def test_reject_invalid_actions_and_blend(self):
        for strength in [np.nan, -0.1, 1.1]:
            with self.assertRaises(ValueError):
                paired_actions(self.infer, self.x, mirror_observation70, strength)
        with self.assertRaises(ValueError):
            paired_actions(self.infer, self.x[:69], mirror_observation70, 0.2)
        with self.assertRaises(ValueError):
            paired_actions(lambda x: np.full((2, 18), np.nan), self.x, mirror_observation70, 0.2)
        with self.assertRaises(ValueError):
            paired_actions(lambda x: np.zeros((18,)), self.x, mirror_observation70, 0.2)

    def test_lateral_scaling_is_only_on_first_call(self):
        self.x[4] = 0.08
        before = self.x.copy()
        out = paired_actions(self.infer, self.x, mirror_observation70, 1.0, 0.75)
        a, b = self.calls
        self.assertAlmostEqual(a[0, 4], 0.02)
        self.assertAlmostEqual(b[0, 4], 0.08)
        np.testing.assert_array_equal(a[0, :4], before[:4])
        np.testing.assert_array_equal(a[0, 5:], before[5:])
        np.testing.assert_array_equal(b[0, 6:], before[6:])
        np.testing.assert_array_equal(a[1], mirror_observation70(a[0]))
        np.testing.assert_array_equal(out[:, ARM], self.infer(b)[:, ARM])
        np.testing.assert_array_equal(out[:, LEGS], self.infer(a)[:, LEGS])
        np.testing.assert_array_equal(before, self.x)
        for relief in [np.inf, -0.01, 1.1]:
            with self.assertRaises(ValueError):
                paired_actions(self.infer, self.x, mirror_observation70, 1.0, relief)


class Steering(unittest.TestCase):
    def test_persistent_saturation_only(self):
        a = LateralRelief()
        values = np.array([a.sample(i * 0.02, 0.07, -0.079) for i in range(120)])
        self.assertTrue(np.all(values[:51] == 0.0))
        self.assertTrue(np.all(np.diff(values) >= 0.0))
        self.assertAlmostEqual(values[68], 1.0)
        self.assertLess(np.max(np.diff(values)), 0.101)
        decay = np.array([a.sample(i * 0.02, 0.07, 0.0) for i in range(120, 161)])
        self.assertAlmostEqual(decay[-1], 0.0)
        self.assertTrue(np.all(np.diff(decay) <= 0.0))

    def test_transients_and_switch_do_not_accumulate(self):
        for sign in (1.0, -1.0):
            a = LateralRelief()
            for i in range(250):
                val = sign * 0.08 * (-1.0 if i // 40 % 2 else 1.0)
                self.assertEqual(a.sample(i * 0.02, 0.0, val), 0.0)
        for i in range(250):
            self.assertEqual(a.sample(i * 0.02, 0.0, 0.074), 0.0)

    def test_sustained_turn_and_symmetry(self):
        a, b = LateralRelief(), LateralRelief()
        for i in range(170):
            v = a.sample(0.02 * i, 0.34, 0.02)
            self.assertAlmostEqual(v, b.sample(0.02 * i, -0.34, -0.02))
            self.assertTrue(0.0 <= v <= 1.0)
            if i < 25:
                self.assertEqual(v, 0.0)
        self.assertAlmostEqual(v, 1.0)

    def test_reset_reentry_and_fault(self):
        a = LateralRelief()
        for i in range(120):
            a.sample(i * 0.02, 0.4, 0.08)
        self.assertGreater(a.weight, 0.9)
        self.assertEqual(a.sample(3.0, 0.0, 0.08), 0.0)
        self.assertEqual(a.sample(0.0, 0.0, 0.08), 0.0)
        a.reset()
        self.assertIsNone(a.last)
        for bad in ((np.nan, 0.1, 0.02), (1.0, np.inf, 0.03), (1.0, 0.0, np.nan), (-0.1, 0.0, 0.03)):
            with self.assertRaises(ValueError):
                a.sample(*bad)
            self.assertEqual(a.weight, 0.0)


class OfflineEntry(unittest.TestCase):
    def test_block_motion_before_loading_policy_or_transport(self):
        import run_real

        with patch.object(run_real, "library") as library, patch.object(
            run_real, "Pipeline"
        ) as pipeline, patch.object(run_real, "run") as run, patch.object(
            sys, "stderr", new_callable=io.StringIO
        ) as errors, patch.object(
            sys, "argv", ["run_real.py", "--run"]
        ):
            with self.assertRaises(SystemExit) as complete:
                run_real.main()
            self.assertEqual(complete.exception.code, 2)
            self.assertIn("R5S 仅供离线复核", errors.getvalue())
            library.assert_not_called()
            run.assert_not_called()
            pipeline.assert_not_called()


class Tube(unittest.TestCase):
    def test_ambiguous_and_missing_depth(self):
        meta = dict(
            depth_unit_m=1.0,
            depth_aligned_to_rgb=True,
            intrinsic_matrix=[[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1.0]],
        )
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        for n in (0, 1, 2):
            if n:
                image[:120, 100 * n : 100 * n + 64] = [200, 190, 165]
            with self.assertRaises(ValueError):
                estimate(image, np.zeros((480, 640)), meta)

    def test_reprojection_matches_rim(self):
        K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1.0]])
        axis = np.array([0.0, 0.6, 0.8])
        end = end_center(K, np.array([0.0, -0.10, 0.40]), axis, 215, 0.028)
        n = K[1] - 215 * K[2]
        self.assertAlmostEqual(float(n @ end + 0.028 * np.linalg.norm(n - (n @ axis) * axis)), 0.0)

    def test_housing_uses_smaller_bound_and_maintains_old_rejects(self):
        model = ROOT / "model/robot.urdf"
        original = WalkingGuard(model, JOINTS)
        guard = MountedWalkingGuard(model, JOINTS)
        q = STAND.copy()
        q[ARM] = HOVER
        self.assertLessEqual(guard.rear_camera_clearance(q)[0], original.rear_camera_clearance(q)[0])
        with patch("vd24_mount_guard.sleeve_housing_bound", return_value=0.002):
            self.assertFalse(guard(q, dict(gravity_b=np.array([0.0, 0.0, -1.0]))))
        self.assertFalse(guard(q, dict(gravity_b=np.array([0.0, 0.0, 1.0]))))


if __name__ == "__main__":
    unittest.main()
