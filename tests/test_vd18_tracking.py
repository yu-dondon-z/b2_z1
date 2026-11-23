"""CPU checks: task signal, pre-reset physical evidence and isolated VD18 resume."""
import ast
from contextlib import redirect_stdout
from copy import deepcopy
import io
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch
import test_vd17_reference as previous

ROOT, old, amp = previous.ROOT, previous.old, previous.amp
contract = old.load("vd14_assets_cpu.vd18_contract", old.ASSETS / "vd18_contract.py")
with patch.dict("sys.modules", {"b2_z1": amp.package}):
    rewards = old.load("vd14_mdp_cpu.vd18_rewards", old.MDP / "vd18_rewards.py")
    from b2_z1.rsl_rl.utils.vd18_tracking_metrics import (
        TOTAL_NAMES, tracking_sample_totals, tracking_log_values,
    )


def env_cfg():
    cfg = previous.env_cfg()
    del cfg.vd17_reference_profile
    cfg.vd18_tracking_profile = contract.tracking_profile()
    cfg.rewards.track_lin_vel_xy.params["std"] = .15
    cfg.rewards.end_effector_position_tracking_exp = NS(
        weight=5., func=rewards.position_command_error_multiscale,
        params=dict(fine_std=.1, coarse_std=.5, fine_fraction=.5))
    return cfg


def checkpoint():
    cfg = env_cfg()
    return dict(model_state_dict={}, discriminator_state_dict={},
                amp_normalizer_state_dict=dict(mean=0., var=1., count=100), iter=100,
                optimizer_state_dict={"state": {}}, vd5_curriculum_state={"version": 1},
                training_experiment_name=contract.EXPERIMENT,
                vd18_tracking_profile=cfg.vd18_tracking_profile,
                vd13_mount_profile=cfg.vd13_mount_profile,
                vd12_geometry_profile=cfg.vd12_geometry_profile)


class DenseTaskSignals(unittest.TestCase):
    def test_kernel_is_bounded_monotonic_symmetric_and_peaks_at_one(self):
        distance = torch.linspace(0., 1.5, 101)
        error = torch.stack((distance, torch.zeros_like(distance), torch.zeros_like(distance)), dim=-1)
        mixed, coarse, fine = rewards.multiscale_position_kernel(error)
        self.assertEqual(float(mixed[0]), 1.)
        self.assertTrue(bool(((mixed >= 0) & (mixed <= 1)).all()))
        self.assertTrue(bool((mixed[:-1] > mixed[1:]).all()))
        torch.testing.assert_close(mixed, .5 * coarse + .5 * fine)
        torch.testing.assert_close(mixed, rewards.multiscale_position_kernel(-error)[0])
        torch.testing.assert_close(mixed, rewards.multiscale_position_kernel(error.roll(1, -1))[0])

    def test_observed_far_error_has_a_nonvanishing_local_signal(self):
        error = torch.tensor([[.6, 0., 0.]], requires_grad=True)
        mixed, _, _ = rewards.multiscale_position_kernel(error)
        self.assertGreater(float(mixed), .1)
        self.assertLess(math.exp(-(.6/.1)**2), 1e-12)
        mixed.sum().backward()
        self.assertLess(float(error.grad[0, 0]), -.5)
        self.assertAlmostEqual(float(mixed), .5*math.exp(-(.6/.5)**2), places=6)

    def test_approaching_target_always_improves_reward_in_observed_range(self):
        points = torch.tensor([[d, 0., 0.] for d in (.8, .6, .4, .2, .1, .05, .02, 0.)])
        value = rewards.multiscale_position_kernel(points)[0]
        self.assertTrue(bool((value[1:] > value[:-1]).all()))

    def test_invalid_scales_fail_instead_of_generating_bad_rewards(self):
        for kwargs in (dict(fine_std=0), dict(coarse_std=.05), dict(coarse_std=float("nan")),
                       dict(fine_fraction=0), dict(fine_fraction=1), dict(fine_fraction=float("inf"))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                rewards.multiscale_position_kernel(torch.zeros(1, 3), **kwargs)

    def test_low_speed_standing_is_not_almost_full_tracking_reward(self):
        std = contract.tracking_profile()["velocity_std_mps"]
        self.assertLess(math.exp(-(.2/std)**2), .17)
        self.assertGreater(math.exp(-(.2/.5)**2), .85)
        self.assertEqual(math.exp(-(0./std)**2), 1.)  # no command does not require marching

    def test_reward_uses_actual_tcp_and_caches_before_reset_without_mutating_commands(self):
        commands = {"ee_target": torch.tensor([[0., 0., 0., 1., 0., 0., 0.]]),
                    "base_velocity": torch.tensor([[.2, 0., 0.]])}
        before = {k: v.clone() for k, v in commands.items()}
        robot = NS(data=NS(root_lin_vel_b=torch.zeros(1, 3)))
        env = NS(scene={"robot": robot}, command_manager=NS(get_command=commands.__getitem__),
                 episode_length_buf=torch.tensor([100]), step_dt=.02)
        with patch.object(rewards, "tcp_pose_b", return_value=(torch.tensor([[.6, 0., 0.]]), None)):
            value = rewards.position_command_error_multiscale(env, "ee_target", NS(name="robot"))
        stats = tracking_log_values(env._vd18_tracking_sample)
        self.assertGreater(float(value), .1)
        self.assertAlmostEqual(float(stats["tcp_error_steady_mean_m"]), .6, places=6)
        self.assertEqual(float(stats["moving_stationary_steady_fraction"]), 1.)
        for k in commands:
            torch.testing.assert_close(commands[k], before[k])
        # Physical reset after reward evaluation cannot rewrite the cached evidence.
        robot.data.root_lin_vel_b[:] = .2
        self.assertEqual(float(tracking_log_values(env._vd18_tracking_sample)["body_vx_steady_moving_mean_mps"]), 0.)


class PhysicalStatistics(unittest.TestCase):
    def sample(self, time, velocity=None, command=None, error=None):
        n = len(time)
        return tracking_sample_totals(
            torch.zeros(n, 3) if velocity is None else torch.tensor(velocity),
            torch.tensor([[.2, 0., 0.]]).repeat(n, 1) if command is None else torch.tensor(command),
            torch.full((n,), .6) if error is None else torch.tensor(error), torch.tensor(time),
            torch.ones(n), torch.zeros(n))

    def test_startup_is_excluded_and_missing_evidence_is_not_fake_zero(self):
        values = tracking_log_values(self.sample([0., 1.99]))
        self.assertNotIn("tcp_error_steady_mean_m", values)
        self.assertNotIn("moving_stationary_steady_fraction", values)
        self.assertAlmostEqual(float(values["tcp_error_all_samples_mean_m"]), .6, places=6)
        self.assertEqual(float(values["episode_sample_count"]), 2.)
        self.assertEqual(float(values["steady_sample_count"]), 0.)

    def test_standing_command_is_not_false_stalling(self):
        values = tracking_log_values(self.sample([3.], command=[[0., 0., 0.]]))
        self.assertNotIn("moving_stationary_steady_fraction", values)
        self.assertNotIn("moving_stationary_all_fraction", values)
        self.assertAlmostEqual(float(values["tcp_error_steady_mean_m"]), .6, places=6)

    def test_sample_weighted_counts_not_average_of_episode_averages(self):
        a = self.sample([3.], error=[.2])
        b = self.sample([3., 4., 5.], velocity=[[.2, 0., 0.]]*3, error=[.04, .03, .01])
        values = tracking_log_values(a+b)
        self.assertEqual(float(values["steady_sample_count"]), 4.)
        self.assertAlmostEqual(float(values["tcp_error_steady_mean_m"]), .07, places=6)
        self.assertEqual(float(values["moving_stationary_steady_fraction"]), .25)
        self.assertEqual(float(values["tcp_under_100mm_steady_fraction"]), .75)
        self.assertEqual(float(values["tcp_under_50mm_steady_fraction"]), .75)
        self.assertEqual(float(values["tcp_under_20mm_steady_fraction"]), .25)

    def test_startup_does_not_dilute_steady_error_and_empty_counts_are_explicit(self):
        values = tracking_log_values(self.sample([0., 3.], error=[0., .6]))
        self.assertAlmostEqual(float(values["tcp_error_all_samples_mean_m"]), .3, places=6)
        self.assertAlmostEqual(float(values["tcp_error_steady_mean_m"]), .6, places=6)
        empty = tracking_log_values(torch.zeros(len(TOTAL_NAMES)))
        self.assertEqual(len(empty), 4)
        self.assertNotIn("tcp_error_all_samples_mean_m", empty)

    def test_actual_amp_runner_logs_cached_samples_with_no_actor_input_change(self):
        sample = self.sample([3.]*4)

        class Env(amp.FakeEnv):
            def step(self, actions):
                self._vd18_tracking_sample = sample.clone()
                return super().step(actions)

        cfg = amp.runner_config()
        cfg["experiment_name"] = contract.EXPERIMENT
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            runner = amp.AMP_OnPolicyRunner(Env(), cfg, log_dir=directory, device="cpu")
            with patch.object(runner, "save"):
                runner.learn(1)
            runner.writer.flush()
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            data = EventAccumulator(directory); data.Reload()
            self.assertEqual(data.Scalars("TaskTracking/steady_sample_count")[-1].value, 8.)
            self.assertEqual(data.Scalars("TaskTracking/moving_stationary_steady_fraction")[-1].value, 1.)
            self.assertAlmostEqual(data.Scalars("TaskTracking/tcp_error_steady_mean_m")[-1].value, .6, places=6)
            self.assertAlmostEqual(data.Scalars("TaskTracking/tcp_error_all_samples_mean_m")[-1].value, .6, places=6)
            self.assertTrue(any(t.startswith("AMPReward/") for t in data.Tags()["scalars"]))


class VersionIsolation(unittest.TestCase):
    def test_only_two_reward_definitions_override_vd17(self):
        p = ROOT / "source/b2_z1/b2_z1/tasks/manager_based/b2_z1/b2_z1_vd18_env_cfg.py"
        tree = ast.parse(p.read_text())
        cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "VD18RewardsCfg")
        names = {x.targets[0].id for x in cls.body if isinstance(x, ast.Assign)}
        self.assertEqual(names, {"track_lin_vel_xy", "end_effector_position_tracking_exp"})
        self.assertIn("B2Z1VD13EnvCfg", p.read_text())
        self.assertNotIn("B2Z1VD17EnvCfg", p.read_text())
        self.assertEqual(contract.REWARD_WEIGHTS, previous.contract.REWARD_WEIGHTS)
        self.assertEqual(len(contract.REWARD_WEIGHTS), 20)
        contract.validate_environment_profile(env_cfg())

    def test_profile_or_kernel_drift_is_rejected(self):
        for kind in ("profile", "std", "kernel", "weights"):
            cfg = env_cfg()
            if kind == "profile": cfg.vd18_tracking_profile["tcp_coarse_std_m"] = .2
            if kind == "std": cfg.rewards.track_lin_vel_xy.params["std"] = .5
            if kind == "kernel": cfg.rewards.end_effector_position_tracking_exp.func = lambda: None
            if kind == "weights": cfg.rewards.track_lin_vel_xy.weight = 5.
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                contract.validate_environment_profile(cfg)

    def test_resume_and_read_only_loading_preserve_same_version_curriculum(self):
        for optimizer in (True, False):
            contract.validate_checkpoint(checkpoint(), env_cfg(), load_optimizer=optimizer, restore_curriculum=True)
        for key in ("vd18_tracking_profile", "optimizer_state_dict", "vd5_curriculum_state", "amp_normalizer_state_dict"):
            ck = checkpoint(); ck.pop(key)
            with self.subTest(key=key), self.assertRaises(ValueError):
                contract.validate_checkpoint(ck, env_cfg(), load_optimizer=True, restore_curriculum=True)
        ck = checkpoint(); ck["training_experiment_name"] = "b2_z1_vd17_amp_reference"
        with self.assertRaises(ValueError):
            contract.validate_checkpoint(ck, env_cfg(), load_optimizer=True, restore_curriculum=True)
        with self.assertRaises(ValueError):
            contract.validate_checkpoint(checkpoint(), env_cfg(), load_optimizer=True, restore_curriculum=False)

    def test_load_modes_are_fresh_or_full_resume_only(self):
        runner, env = Mock(), Mock()
        old.options.load_training_checkpoint(runner, env, contract.EXPERIMENT)
        runner.load.assert_not_called(); env.reset.assert_not_called()
        old.options.load_training_checkpoint(runner, env, contract.EXPERIMENT, resume_path="same-version")
        runner.load.assert_called_once_with("same-version", load_optimizer=True, restore_curriculum=True)
        env.reset.assert_called_once_with()
        for key in ("warm_start", "vd17_from", "vd16_from", "vd13_from", "legacy_curriculum"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                old.options.load_training_checkpoint(Mock(), Mock(), contract.EXPERIMENT, **{key: ""})


if __name__ == "__main__":
    unittest.main()
