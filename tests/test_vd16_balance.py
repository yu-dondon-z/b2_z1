"""CPU checks for VD16 measured balance, task-relative load and recovery."""
from copy import deepcopy
from contextlib import redirect_stderr
import io
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

import test_vd15_gait as previous

old, cpu = previous.previous, previous.previous.runner_cpu
ROOT = previous.ROOT
contract = old.load("vd14_assets_cpu.vd16_contract", previous.ASSETS / "vd16_contract.py")
balance = old.load("vd11_physics_cpu.vd16_balance", previous.MDP / "vd16_balance.py")
with patch.dict(sys.modules, {"isaaclab.managers": NS(ManagerTermBase=previous.physics.ManagerTermBase)}):
    rewards = old.load("vd11_physics_cpu.vd16_rewards", previous.MDP / "vd16_rewards.py")


class LoadAlignment(unittest.TestCase):
    def state(self, actual_y=0., target_y=0., angle=0., roll=0.):
        # Rotate the gun about world/base z, then optionally its own axis.
        q = torch.tensor([[math.cos(angle/2), 0., 0., math.sin(angle/2)]])
        frame = sys.modules["vd11_physics_cpu.tcp_frame"]
        q = frame.quat_mul(q, torch.tensor([[math.cos(roll/2), math.sin(roll/2), 0., 0.]]))
        command = torch.tensor([[0., target_y, 0., 1., 0., 0., 0.]])
        return balance.gun_load_lateral_state(torch.tensor([[0., actual_y, 0.]]), q,
                                               command, contract.balance_profile())

    def test_centered_load_has_no_cost(self):
        cost, actual, target = self.state()
        self.assertEqual(float(cost), 0.)
        self.assertEqual(float(actual), float(target))

    def test_sideways_seam_is_followed_not_forced_to_body_center(self):
        self.assertEqual(float(self.state(.2, .2)[0]), 0.)

    def test_tip_can_match_while_gun_com_is_sideways(self):
        cost, actual, target = self.state(angle=math.radians(20.))
        self.assertGreater(float(cost), 0.)
        self.assertAlmostEqual(float(actual), -.55*math.sin(math.radians(20.)), places=6)
        self.assertEqual(float(target), 0.)

    def test_left_right_are_symmetric_and_axial_spin_is_free(self):
        torch.testing.assert_close(self.state(angle=.4)[0], self.state(angle=-.4)[0])
        torch.testing.assert_close(self.state(angle=.4)[0], self.state(angle=.4, roll=1.2)[0])

    def test_lateral_deadzone_and_scale_are_used(self):
        self.assertEqual(float(self.state(.02)[0]), 0.)
        self.assertAlmostEqual(float(self.state(.13)[0]), 1., places=5)


class GaitBalance(unittest.TestCase):
    def tracker(self, n=1):
        return balance.BalanceTracker(n, "cpu", .005, contract.balance_profile(), previous.contract.gait_profile())

    def run_pattern(self, *, bias=False, height_gap=0., duty_bias=False):
        tracker = self.tracker()
        totals = {k: 0. for k in ("rate_cost", "duty_cost", "height_cost")}
        result = None
        # Exact measured contacts; no reference/target contacts enter tracker.
        for tick in range(2400):
            phase = tick % 120
            swing_a = 10 <= phase < 34
            swing_b = 70 <= phase < (112 if duty_bias else 94)
            if bias and tick // 120 % 3 == 2:
                swing_a = False
            flight = torch.tensor([[swing_a, swing_b, swing_b, swing_a]])
            force = torch.where(flight, 0., 200.)
            clearance = torch.where(flight, .03, 0.)
            height = torch.tensor([.55 + height_gap*float(swing_a)])
            result = tracker.step(clearance, force, height, torch.tensor([True]))
            if tick >= 1200:
                for key in totals:
                    totals[key] += float(result[key]) / 1200
        return totals, result

    def test_unequal_diagonal_counts_cost_more_than_balanced_exchange(self):
        regular, _ = self.run_pattern()
        biased, result = self.run_pattern(bias=True)
        self.assertGreater(biased["rate_cost"], regular["rate_cost"] * 2.)
        self.assertLess(float(result["front_rate_gap_hz"]), 0.)
        self.assertGreater(float(result["hind_rate_gap_hz"]), 0.)

    def test_different_flight_duration_is_detected_even_with_equal_counts(self):
        regular, _ = self.run_pattern()
        biased, _ = self.run_pattern(duty_bias=True)
        self.assertGreater(biased["duty_cost"], regular["duty_cost"] + .05)

    def test_phase_conditioned_height_detects_gap_but_not_uniform_height(self):
        regular, _ = self.run_pattern()
        biased, result = self.run_pattern(height_gap=.012)
        self.assertAlmostEqual(regular["height_cost"], 0., places=6)
        self.assertGreater(biased["height_cost"], .05)
        # Debounce includes the touchdown confirmation samples in the flight.
        self.assertGreater(float(result["front_height_gap_m"]), .010)
        self.assertLessEqual(float(result["front_height_gap_m"]), .0121)

    def test_missing_phase_evidence_is_not_a_fake_zero_height(self):
        t = self.tracker()
        for tick in range(100):
            r = t.step(torch.tensor([[.03, 0., 0., 0.]]),
                       torch.tensor([[0., 200., 200., 200.]]),
                       torch.tensor([.55]), torch.tensor([True]))
        self.assertEqual(float(r["height_cost"]), 0.)
        self.assertEqual(float(r["phase_evidence"]), 0.)

    def test_stand_and_partial_reset_do_not_demand_marching(self):
        t = self.tracker(2)
        t.rate[:] = 2.
        t.phase_weight[:] = 1.
        t.reset(torch.tensor([0]))
        self.assertEqual(float(t.rate[0].sum()), 0.)
        self.assertEqual(float(t.rate[1].sum()), 8.)
        r = t.step(torch.zeros(2, 4), torch.full((2, 4), 200.),
                   torch.full((2,), .55), torch.tensor([False, False]))
        self.assertTrue(all(float(r[key].sum()) == 0. for key in ("rate_cost", "duty_cost", "height_cost")))

    def test_invalid_memory_and_scales_fail_before_simulation(self):
        for key in ("memory_s", "height_scale_m", "phase_evidence_fraction"):
            for value in (0., -1., float("nan")):
                p = contract.balance_profile()
                p[key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    balance.BalanceTracker(1, "cpu", .005, p, previous.contract.gait_profile())


def fake_env(n=2):
    env, cfg, _ = previous.fake_env()
    env.num_envs = n
    env.scene.env_origins = torch.zeros(n, 3)
    env.scene["robot"].data = NS(
        body_link_pos_w=torch.full((n, 4, 3), .032),
        root_pos_w=torch.tensor([[0., 0., .55]]).repeat(n, 1),
        projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(n, 1))
    env.scene["contact_forces"].data.net_forces_w = torch.tensor([[[0., 0., 200.]]*4]).repeat(n, 1, 1)
    command = torch.tensor([[.2, 0., 0.]]).repeat(n, 1)
    env.command_manager.get_command = lambda _: command
    env.episode_length_buf = torch.full((n,), 150)
    cfg.params["gait_profile"] = previous.contract.gait_profile()
    cfg.params["profile"] = contract.balance_profile()
    return env, cfg, command


class Runtime(unittest.TestCase):
    def test_gun_reward_uses_existing_command_and_startup_mask(self):
        env, _, _ = fake_env()
        position = torch.tensor([[0., .13, 0.], [0., .13, 0.]])
        quaternion = torch.tensor([[1., 0., 0., 0.]]).repeat(2, 1)
        env.episode_length_buf[0] = 0
        env.command_manager.get_command = lambda _: torch.tensor([[0., 0., 0., 1., 0., 0., 0.]]).repeat(2, 1)
        with patch.object(rewards, "tcp_pose_b", return_value=(position, quaternion)):
            cost = rewards.gun_load_lateral_penalty(env, NS(name="robot"), contract.balance_profile())
        torch.testing.assert_close(cost, torch.tensor([0., 1.]))

    def test_measured_physics_samples_are_averaged_not_event_scaled(self):
        env, cfg, _ = fake_env()
        angle = .04
        env.scene["robot"].data.projected_gravity_b[:] = torch.tensor([0., -math.sin(angle), -math.cos(angle)])
        term = rewards.PhysicsRateGaitBalance(cfg, env)
        for _ in range(4):
            term._sample()
        expected = ((angle-.01)/.05)**2
        torch.testing.assert_close(term(env, **cfg.params), torch.full((2,), expected))
        with self.assertRaises(RuntimeError):
            term(env, **cfg.params)

    def test_each_environment_uses_its_own_motion_command(self):
        env, cfg, command = fake_env()
        command[0] = 0.
        env.scene["robot"].data.projected_gravity_b[:] = torch.tensor([0., -.1, -.995])
        term = rewards.PhysicsRateGaitBalance(cfg, env)
        for _ in range(4):
            term._sample()
        costs = term(env, **cfg.params)
        self.assertEqual(float(costs[0]), 0.)
        self.assertGreater(float(costs[1]), 0.)

    def test_turn_gate_reduces_pair_symmetry_not_roll_or_safety(self):
        env, cfg, command = fake_env()
        command[1, 2] = .5
        term = rewards.PhysicsRateGaitBalance(cfg, env)
        term.tracker.rate[:] = torch.tensor([0., 2., 2., 0.])
        for _ in range(4):
            term._sample()
        cost = term(env, **cfg.params)
        self.assertAlmostEqual(float(cost[1] / cost[0]), math.exp(-4.), places=5)

    def test_bad_sensor_order_or_clock_is_rejected(self):
        for mode in ("order", "clock"):
            env, cfg, _ = fake_env()
            if mode == "order":
                env.scene["contact_forces"].body_names = list(reversed(previous.contract.gait_profile()["foot_names"]))
            else:
                env.scene["contact_forces"].cfg.update_period = .02
            with self.assertRaises(ValueError):
                rewards.PhysicsRateGaitBalance(cfg, env)


def checkpoint(migration=False):
    saved = previous.checkpoint()
    if not migration:
        saved["training_experiment_name"] = contract.EXPERIMENT
        saved["vd16_balance_profile"] = contract.balance_profile()
    return saved


class Recovery(unittest.TestCase):
    def validate(self, saved, migration=False):
        contract.validate_checkpoint(saved, contract.balance_profile(), previous.contract.gait_profile(),
                                     old.contract.posture_profile(), old.mount.mount_profile(),
                                     old.geometry.geometry_profile(old.mount.ASSET),
                                     migration=migration, load_optimizer=not migration, restore_curriculum=True)

    def configured_runner(self):
        runner = cpu.fake_runner(contract.EXPERIMENT)
        cfg = runner.env.cfg
        for key, value in checkpoint().items():
            if key.endswith("profile"):
                setattr(cfg, key, deepcopy(value))
        return runner

    def test_source_and_resume_must_have_exact_profiles(self):
        self.validate(checkpoint())
        self.validate(checkpoint(True), migration=True)
        for key in ("vd16_balance_profile", "vd15_gait_profile", "vd14_posture_profile",
                    "vd13_mount_profile", "vd12_geometry_profile", "optimizer_state_dict",
                    "vd5_curriculum_state", "discriminator_state_dict"):
            saved = checkpoint()
            saved.pop(key)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(saved)
        saved = checkpoint(True)
        saved["training_experiment_name"] = old.contract.EXPERIMENT
        with self.assertRaises(ValueError):
            self.validate(saved, migration=True)

    def test_changed_balance_profile_is_not_resumed(self):
        saved = checkpoint()
        saved["vd16_balance_profile"]["height_weight"] = 0.
        with self.assertRaises(ValueError):
            self.validate(saved)

    def test_runtime_configuration_overrides_cannot_leave_stale_metadata(self):
        p, gp, pp = contract.balance_profile(), previous.contract.gait_profile(), old.contract.posture_profile()
        function = lambda name: NS(__name__=name)
        selector = lambda name: NS(name=name, body_names=gp["foot_names"], preserve_order=True)
        cfg = NS(scene=NS(robot=NS(spawn=NS(asset_path=old.mount.ASSET))),
                 commands=NS(ee_target=NS(vd5_seam_trailing_distance=.95)), sim=NS(dt=.005), decimation=4,
                 vd13_mount_profile=old.mount.mount_profile(),
                 vd12_geometry_profile=old.geometry.geometry_profile(old.mount.ASSET),
                 vd14_posture_profile=pp, vd15_gait_profile=gp, vd16_balance_profile=p,
                 rewards=NS(
                     base_tilt=NS(func=function("base_tilt_penalty"), weight=-8., params=dict(deadzone=.07, scale=.15)),
                     vd14_front_width=NS(func=function("front_stance_width_penalty"), weight=-2.,
                         params=dict(minimum_width=.42, scale=.10, asset_cfg=NS(body_names=["FL_foot", "FR_foot"], preserve_order=True))),
                     vd9_foot_descent_200hz=NS(weight=-4., params=dict(band=.12, speed_limit=.35, scale=.5, active_after=2.)),
                     vd11_foot_impact_200hz=NS(weight=-1., params=dict(force_limit=300., force_scale=200., window_s=.05,
                         contact_threshold=10., airborne_duration=.02, active_after=2.))))
        for name, func, weight, profile in (
            ("vd15_swing_clearance_200hz", "PhysicsRateSwingClearance", -1., gp),
            ("vd15_gait_rhythm_200hz", "PhysicsRateGaitRhythm", -.5, gp),
            ("vd16_gait_balance_200hz", "PhysicsRateGaitBalance", -1., p),
        ):
            setattr(cfg.rewards, name, NS(func=function(func), weight=weight,
                params=dict(asset_cfg=selector("robot"), sensor_cfg=selector("contact_forces"),
                            profile=profile, gait_profile=gp, command_name="base_velocity")))
        cfg.rewards.vd16_gun_load_lateral = NS(func=function("gun_load_lateral_penalty"), weight=-2.,
            params=dict(asset_cfg=selector("robot"), command_name="ee_target", profile=p))
        contract.validate_environment_profile(cfg)
        for changed in ("profile", "weight", "sensor", "force_threshold", "descent_speed"):
            bad = deepcopy(cfg)
            if changed == "profile":
                bad.vd16_balance_profile["height_weight"] = 99.
            elif changed == "weight":
                bad.rewards.vd16_gun_load_lateral.weight = 99.
            elif changed == "sensor":
                bad.rewards.vd16_gait_balance_200hz.params["sensor_cfg"].name = "fake"
            elif changed == "force_threshold":
                bad.rewards.vd11_foot_impact_200hz.params["force_limit"] = 1000.
            else:
                bad.rewards.vd9_foot_descent_200hz.params["speed_limit"] = 9.
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                contract.validate_environment_profile(bad)

    def test_real_save_preserves_new_and_inherited_profiles(self):
        runner = self.configured_runner()
        namespace = dict(torch=torch, deepcopy=deepcopy, os=os, tempfile=tempfile,
                         capture_vd5_curriculum_state=Mock(return_value={"version": 2}))
        save = cpu.runner_method("save", namespace)
        with tempfile.TemporaryDirectory(prefix="vd16_checkpoint_") as directory:
            path = str(Path(directory) / "model_777.pt")
            save(runner, path)
            saved = torch.load(path, map_location="cpu", weights_only=False)
        self.validate(saved)
        runner.env.cfg.vd16_balance_profile["height_weight"] = 99.
        self.assertEqual(saved["vd16_balance_profile"]["height_weight"], 1.5)

    def test_real_load_checks_contract_before_mutating_and_restores_iteration(self):
        for migration in (True, False):
            saved = checkpoint(migration)
            method, namespace = cpu.load_method(saved)
            runner = self.configured_runner()
            with patch.dict(sys.modules, {"b2_z1.assets.vd16_contract": contract}):
                method(runner, "saved.pt", load_optimizer=not migration,
                       restore_curriculum=True, migrate_vd16=migration)
                saved["vd15_gait_profile"]["clearance_target_m"] = .1
                runner.alg.policy.reset_mock()
                namespace["restore_vd5_curriculum_state"].reset_mock()
                with self.assertRaises(ValueError):
                    method(runner, "bad.pt", load_optimizer=not migration,
                           restore_curriculum=True, migrate_vd16=migration)
                runner.alg.policy.load_state_dict.assert_not_called()
                namespace["restore_vd5_curriculum_state"].assert_not_called()
            self.assertEqual(runner.alg.optimizer.load_state_dict.call_count, int(not migration))
            self.assertEqual(runner.current_learning_iteration, 0 if migration else 6199)

    def test_options_transfer_and_resume_are_distinct(self):
        runner, env = Mock(), Mock()
        old.options.load_training_checkpoint(runner, env, contract.EXPERIMENT, vd16_from="vd15.pt")
        runner.load.assert_called_once_with("vd15.pt", load_optimizer=False, restore_curriculum=True, migrate_vd16=True)
        self.assertEqual(runner.current_learning_iteration, 0)
        runner.reset_mock()
        old.options.load_training_checkpoint(runner, env, contract.EXPERIMENT, resume_path="vd16.pt")
        runner.load.assert_called_once_with("vd16.pt", restore_curriculum=True, legacy_curriculum=None)

    def test_load_mode_conflicts_and_wrong_target_rejected(self):
        for value in ("vd15.pt", ""):
            for key in ("resume_path", "warm_start", "vd12_from", "vd13_from", "vd14_from", "vd15_from"):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    old.options.load_training_checkpoint(Mock(), Mock(), contract.EXPERIMENT,
                                                         vd16_from=value, **{key: "other.pt"})
        with self.assertRaises(ValueError):
            old.options.load_training_checkpoint(Mock(), Mock(), previous.contract.EXPERIMENT, vd16_from="vd15.pt")

    def test_cli_conflicts_fail_before_app_launch(self):
        for extra in (["--resume"], ["--vd15-from="], ["--vd5-warm-start=x"]):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cpu.parse_training_args(["--vd16-from=x", *extra])

    def test_shell_launch_default_resume_and_fresh_do_not_mix(self):
        with tempfile.TemporaryDirectory(prefix="vd16_launch_") as directory:
            env = dict(os.environ, VD16_PYTHON="/usr/bin/echo", VD16_CACHE_ROOT=directory)
            for extra in ([], ["--resume", "--load_run", "saved"], ["--vd16-from="], ["--vd16-from", "source.pt"]):
                output = subprocess.check_output(["bash", str(ROOT / "scripts/train_vd16.sh"), *extra], env=env, text=True)
                self.assertEqual(output.count("--vd16-from"), int(not extra or extra[0] != "--resume"))
                self.assertIn("--task Unitree-b2z1-VD16-Velocity", output)
                self.assertIn("--max_iterations 10000", output)
                self.assertIn("--keep-last-checkpoints 0", output)
                self.assertIn("--logger tensorboard", output)


if __name__ == "__main__":
    unittest.main()
