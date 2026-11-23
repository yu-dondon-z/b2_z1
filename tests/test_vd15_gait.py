"""CPU tests for measured gait events, event scaling and safe VD15 recovery."""
from copy import deepcopy
from contextlib import redirect_stderr
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

import test_vd14_posture as previous
import test_vd11_physics as physics

ROOT, MDP, ASSETS = previous.ROOT, previous.MDP, previous.ASSETS
contract = previous.load("vd14_assets_cpu.vd15_contract", ASSETS / "vd15_contract.py")
gait = previous.load("vd11_physics_cpu.vd15_gait", MDP / "vd15_gait.py")
with patch.dict(sys.modules, {"isaaclab.managers": NS(ManagerTermBase=physics.ManagerTermBase)}):
    rewards = previous.load("vd11_physics_cpu.vd15_rewards", MDP / "vd15_rewards.py")


def checkpoint(migration=False):
    saved = previous.checkpoint()
    if not migration:
        saved["training_experiment_name"] = contract.EXPERIMENT
        saved["vd15_gait_profile"] = contract.gait_profile()
    return saved


class GaitEvents(unittest.TestCase):
    def setUp(self):
        self.tracker = gait.SwingTracker(1, "cpu", .005, contract.gait_profile())
        self.contact()

    def sample(self, force, height=None, active=True):
        return self.tracker.step(torch.zeros(1, 4) if height is None else torch.tensor([height]),
                                 torch.tensor([force], dtype=torch.float), torch.tensor([active]))

    def contact(self):
        for _ in range(4):
            result = self.sample([100.] * 4)
        return result

    def swing(self, foot, height=.025, ticks=20):
        force, heights = [100.] * 4, [0.] * 4
        force[foot], heights[foot] = 0., height
        for _ in range(ticks):
            self.sample(force, heights)
        self.sample([100.] * 4)
        return self.sample([100.] * 4)

    def test_initial_support_is_not_a_completed_swing(self):
        self.assertFalse(bool(self.contact()["landing"].any()))

    def test_shortfall_once_per_landing_and_no_bonus_above_target(self):
        low = self.swing(0, .01)
        self.assertAlmostEqual(float(low["clearance_cost"][0, 0]), .36, places=5)
        self.assertAlmostEqual(float(low["peak_at_landing_m"][0, 0]), .01, places=5)
        self.assertEqual(float(self.contact()["clearance_cost"].sum()), 0.)
        for height in (.025, .04, .08):
            self.assertEqual(float(self.swing(0, height)["clearance_cost"].sum()), 0.)

    def test_repeated_same_foot_costs_but_left_right_exchange_does_not(self):
        self.assertEqual(float(self.swing(1)["repeat_cost"].sum()), 0.)
        self.assertEqual(float(self.swing(1)["repeat_cost"].sum()), 1.)
        self.assertEqual(float(self.swing(0)["repeat_cost"].sum()), 0.)
        self.assertEqual(float(self.swing(1)["repeat_cost"].sum()), 0.)

    def test_front_and_hind_exchange_are_independent(self):
        self.swing(1)
        self.swing(2)
        self.assertEqual(float(self.swing(1)["repeat_cost"].sum()), 1.)
        self.assertEqual(float(self.swing(2)["repeat_cost"].sum()), 1.)
        self.swing(3)
        self.assertEqual(float(self.swing(2)["repeat_cost"].sum()), 0.)

    def test_tiny_lift_does_not_forge_rhythm_exchange(self):
        self.swing(1)
        tiny = self.swing(0, .002)
        self.assertTrue(bool(tiny["landing"][0, 0]))
        self.assertFalse(bool(tiny["meaningful"][0, 0]))
        self.assertEqual(float(self.swing(1)["repeat_cost"].sum()), 1.)

    def test_short_unload_is_not_a_swing(self):
        result = self.swing(0, .02, ticks=3)
        self.assertFalse(bool(result["landing"].any()))

    def test_force_hysteresis_and_debounce_reject_chatter(self):
        self.sample([0., 100., 100., 100.])
        self.assertTrue(bool(self.tracker.contact[0, 0]))
        for _ in range(30):
            result = self.sample([7., 100., 100., 100.])
        self.assertFalse(bool(result["landing"].any()))
        self.assertTrue(bool(self.tracker.contact[0, 0]))

    def test_stale_leg_cost_has_grace_period_and_is_bounded(self):
        for _ in range(180):
            r = self.sample([100.] * 4)
        self.assertEqual(float(r["overdue_cost"].sum()), 0.)
        for _ in range(200):
            r = self.sample([100.] * 4)
        torch.testing.assert_close(r["overdue_cost"], torch.ones(1, 4))
        r = self.swing(0)
        self.assertEqual(float(r["overdue_cost"][0, 0]), 0.)

    def test_stopped_or_startup_mask_resets_phase_and_age(self):
        self.swing(0)
        for _ in range(400):
            r = self.sample([0.] * 4, [.1] * 4, active=False)
        self.assertEqual(float(r["overdue_cost"].sum()), 0.)
        self.assertEqual(float(self.tracker.age.sum()), 0.)
        self.contact()
        self.assertEqual(float(self.swing(0)["repeat_cost"].sum()), 0.)

    def test_partial_reset_preserves_other_environments(self):
        tracker = gait.SwingTracker(2, "cpu", .005, contract.gait_profile())
        tracker.age[:] = 1.
        tracker.pending[:] = True
        tracker.reset(torch.tensor([0]))
        torch.testing.assert_close(tracker.age, torch.tensor([[0.] * 4, [1.] * 4]))
        self.assertTrue(bool(tracker.pending[1].all()))

    def test_simultaneous_pair_events_are_order_independent(self):
        for _ in range(20):
            self.sample([0., 0., 100., 100.], [.025, .025, 0., 0.])
        self.sample([100.] * 4)
        result = self.sample([100.] * 4)
        self.assertEqual(float(result["repeat_cost"].sum()), 0.)
        self.assertFalse(bool(self.tracker.pending[0, :2].any()))

    def test_invalid_thresholds_or_sample_shapes_are_rejected(self):
        for key in ("clearance_target_m", "contact_debounce_s", "overdue_scale_s"):
            for value in (0., -1., float("nan")):
                p = contract.gait_profile()
                p[key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    gait.SwingTracker(1, "cpu", .005, p)
        with self.assertRaises(ValueError):
            self.tracker.step(torch.zeros(1, 3), torch.zeros(1, 4), torch.tensor([True]))


def fake_env():
    p = contract.gait_profile()
    asset = NS(body_names=p["foot_names"],
               data=NS(body_link_pos_w=torch.full((1, 4, 3), .032)))
    sensor = NS(body_names=p["foot_names"], cfg=NS(update_period=.005),
                data=NS(net_forces_w=torch.tensor([[[0., 0., 100.]] * 4])))
    scene = {"robot": asset, "contact_forces": sensor}
    class Scene(dict):
        env_origins = torch.zeros(1, 3)
    command = torch.tensor([[.2, 0., 0.]])
    goal = NS(metrics={})
    env = NS(scene=Scene(scene), num_envs=1, device="cpu", physics_dt=.005, step_dt=.02,
             cfg=NS(decimation=4, scene=NS(terrain=NS(terrain_type="plane"))),
             episode_length_buf=torch.tensor([150]), _physics_step_callbacks=[],
             command_manager=NS(get_command=lambda name: command, get_term=lambda name: goal))
    selector = lambda name: NS(name=name, body_ids=[0, 1, 2, 3])
    params = dict(asset_cfg=selector("robot"), sensor_cfg=selector("contact_forces"),
                  profile=p, command_name="base_velocity")
    return env, NS(params=params), command


class RuntimeTerms(unittest.TestCase):
    def test_real_callback_event_is_charged_once_after_actor_dt_scaling(self):
        env, cfg, _ = fake_env()
        term = rewards.PhysicsRateSwingClearance(cfg, env)
        total = 0.
        for i in range(44):
            airborne = 8 <= i < 28
            env.scene["robot"].data.body_link_pos_w[0, 0, 2] = .042 if airborne else .032
            env.scene["contact_forces"].data.net_forces_w[0, 0, 2] = 0. if airborne else 100.
            env._physics_step_callbacks[0]()
            if i % 4 == 3:
                total += float(term(env, **cfg.params)) * env.step_dt
        self.assertAlmostEqual(total, .36 / 4., places=5)
        self.assertEqual(term.sample_count, 0)
        with self.assertRaises(RuntimeError):
            term(env, **cfg.params)

    def test_stand_command_has_no_gait_cost(self):
        env, cfg, command = fake_env()
        command.zero_()
        term = rewards.PhysicsRateGaitRhythm(cfg, env)
        for i in range(400):
            term._sample()
            if i % 4 == 3:
                self.assertEqual(float(term(env, **cfg.params)), 0.)

    def test_sensor_order_and_update_rate_are_audited(self):
        for changed in ("order", "clock"):
            env, cfg, _ = fake_env()
            if changed == "order":
                env.scene["contact_forces"].body_names = list(reversed(contract.gait_profile()["foot_names"]))
            else:
                env.scene["contact_forces"].cfg.update_period = .02
            with self.assertRaises(ValueError):
                rewards.PhysicsRateGaitRhythm(cfg, env)


class CheckpointAndLaunch(unittest.TestCase):
    def validate(self, saved, migration=False):
        contract.validate_checkpoint(saved, contract.gait_profile(), previous.contract.posture_profile(),
                                     previous.mount.mount_profile(),
                                     previous.geometry.geometry_profile(previous.mount.ASSET),
                                     migration=migration, load_optimizer=not migration,
                                     restore_curriculum=True)

    def test_transfer_only_vd14_and_resume_only_exact_vd15(self):
        self.validate(checkpoint(migration=True), migration=True)
        self.validate(checkpoint())
        self.assertEqual(checkpoint(migration=True)["training_experiment_name"], previous.contract.EXPERIMENT)
        for key in ("vd15_gait_profile", "vd14_posture_profile", "vd13_mount_profile",
                    "vd12_geometry_profile", "optimizer_state_dict", "vd5_curriculum_state"):
            saved = checkpoint()
            saved.pop(key)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(saved)
        saved = checkpoint()
        saved["vd15_gait_profile"]["clearance_target_m"] = .05
        with self.assertRaises(ValueError):
            self.validate(saved)

    def test_saved_checkpoint_preserves_all_four_profiles_independently(self):
        runner = previous.runner_cpu.fake_runner(contract.EXPERIMENT)
        cfg = runner.env.cfg
        cfg.vd12_geometry_profile = previous.geometry.geometry_profile(previous.mount.ASSET)
        cfg.vd13_mount_profile = previous.mount.mount_profile()
        cfg.vd14_posture_profile = previous.contract.posture_profile()
        cfg.vd15_gait_profile = contract.gait_profile()
        namespace = dict(torch=torch, deepcopy=deepcopy, os=os, tempfile=tempfile,
                         capture_vd5_curriculum_state=Mock(return_value={"version": 1}))
        save = previous.runner_cpu.runner_method("save", namespace)
        with tempfile.TemporaryDirectory(prefix="vd15_checkpoint_") as directory:
            path = str(Path(directory) / "model_777.pt")
            save(runner, path)
            saved = torch.load(path, map_location="cpu", weights_only=False)
            self.validate(saved)
            self.assertEqual(saved["iter"], 777)
        cfg.vd15_gait_profile["clearance_target_m"] = .08
        self.assertEqual(saved["vd15_gait_profile"]["clearance_target_m"], .025)

    def test_real_runner_loads_correct_states_and_rejects_bad_profile_before_mutating(self):
        for migration in (True, False):
            saved = checkpoint(migration)
            method, namespace = previous.runner_cpu.load_method(saved)
            runner = previous.runner_cpu.fake_runner(contract.EXPERIMENT)
            cfg = runner.env.cfg
            cfg.vd15_gait_profile = contract.gait_profile()
            cfg.vd14_posture_profile = previous.contract.posture_profile()
            cfg.vd13_mount_profile = previous.mount.mount_profile()
            cfg.vd12_geometry_profile = saved["vd12_geometry_profile"]
            with patch.dict(sys.modules, {"b2_z1.assets.vd15_contract": contract}):
                method(runner, "saved.pt", load_optimizer=not migration,
                       restore_curriculum=True, migrate_vd15=migration)
                saved["vd14_posture_profile"]["front_min_width_m"] = .1
                runner.alg.policy.reset_mock()
                namespace["restore_vd5_curriculum_state"].reset_mock()
                with self.assertRaises(ValueError):
                    method(runner, "bad.pt", load_optimizer=not migration,
                           restore_curriculum=True, migrate_vd15=migration)
                runner.alg.policy.load_state_dict.assert_not_called()
                namespace["restore_vd5_curriculum_state"].assert_not_called()
            self.assertEqual(runner.alg.optimizer.load_state_dict.call_count, int(not migration))
            self.assertEqual(runner.current_learning_iteration, 0 if migration else 6199)

    def test_options_transfer_resume_and_mode_conflicts(self):
        runner, env = Mock(), Mock()
        previous.options.load_training_checkpoint(runner, env, contract.EXPERIMENT, vd15_from="vd14.pt")
        runner.load.assert_called_once_with("vd14.pt", load_optimizer=False,
                                           restore_curriculum=True, migrate_vd15=True)
        self.assertEqual(runner.current_learning_iteration, 0)
        runner.reset_mock()
        previous.options.load_training_checkpoint(runner, env, contract.EXPERIMENT, resume_path="vd15.pt")
        runner.load.assert_called_once_with("vd15.pt", restore_curriculum=True, legacy_curriculum=None)
        for value in ("vd14.pt", ""):
            for key in ("resume_path", "warm_start", "vd12_from", "vd13_from", "vd14_from"):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    previous.options.load_training_checkpoint(Mock(), Mock(), contract.EXPERIMENT,
                                                             vd15_from=value, **{key: "other.pt"})

    def test_cli_conflicts_rejected_before_app_launch(self):
        for extra in (["--resume"], ["--vd14-from="], ["--vd5-warm-start=x"]):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                previous.runner_cpu.parse_training_args(["--vd15-from=x", *extra])

    def test_shell_default_resume_and_explicit_source_do_not_mix(self):
        with tempfile.TemporaryDirectory(prefix="vd15_launch_") as directory:
            environment = dict(os.environ, VD15_PYTHON="/usr/bin/echo", VD15_CACHE_ROOT=directory)
            for extra in ([], ["--resume", "--load_run", "saved"], ["--vd15-from="]):
                command = subprocess.check_output(["bash", str(ROOT / "scripts/train_vd15.sh"), *extra],
                                                  env=environment, text=True)
                self.assertEqual("--vd15-from " in command, not extra)
                self.assertIn("--task Unitree-b2z1-VD15-Velocity", command)
                self.assertIn("--max_iterations 8000", command)
                self.assertIn("--keep-last-checkpoints 0", command)
                self.assertIn("--logger tensorboard", command)


if __name__ == "__main__":
    unittest.main()
