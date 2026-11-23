"""Test split velocity shaping, reset isolation and checkpoint mode checks on CPU."""
import ast
import contextlib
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
import test_vd20_alignment as parent

old, ROOT, MDP, ASSETS = parent.old, parent.ROOT, parent.MDP, parent.ASSETS
contract = old.load("vd14_assets_cpu.vd21_contract", ASSETS / "vd21_contract.py")


class ManagerTermBase:
    def __init__(self, cfg, env):
        self.cfg, self._env = cfg, env


with patch.dict(sys.modules, {"isaaclab.managers": NS(ManagerTermBase=ManagerTermBase)}):
    rewards = old.load("vd14_mdp_cpu.vd21_rewards", MDP / "vd21_rewards.py")


def configure(cfg):
    path = MDP.parent / "b2_z1_vd21_env_cfg.py"
    fn = next(n for n in ast.parse(path.read_text()).body
              if isinstance(n, ast.FunctionDef) and n.name == "_configure_vd21")
    ns = dict(speed_profile=contract.speed_profile, RewTerm=lambda **kw: NS(**kw),
              SceneEntityCfg=lambda name: NS(name=name), track_forward_vel_x_exp=rewards.track_forward_vel_x_exp,
              PersistentLateralDrift=rewards.PersistentLateralDrift)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
    ns["_configure_vd21"](cfg)
    return cfg


class Velocity(unittest.TestCase):
    def setUp(self):
        self.actual = torch.zeros(4, 3)
        self.command = torch.tensor([[.2, 0., .4], [.2, 0., 0.], [.2, 0., 0.], [-.2, -.06, -.3]])
        self.env = NS(step_dt=.02, num_envs=4, device="cpu", episode_length_buf=torch.zeros(4, dtype=torch.long),
                      scene={"robot": NS(data=NS(root_lin_vel_b=self.actual))},
                      command_manager=NS(get_command=lambda name: self.command))
        self.asset, self.profile = NS(name="robot"), contract.speed_profile()
        self.term = rewards.PersistentLateralDrift(NS(params={"profile": self.profile}), self.env)

    def step(self):
        self.env.episode_length_buf += 1
        return self.term(self.env, self.asset, "base_velocity", self.profile)

    def test_forward_credit_independent_of_sideways_error_and_direction(self):
        self.actual[:, 0] = torch.tensor([.05, .2, .2, -.2])
        self.actual[:, 1] = torch.tensor([0., .04, -.04, .7])
        score = rewards.track_forward_vel_x_exp(self.env, self.asset, "base_velocity", .20)
        torch.testing.assert_close(score, torch.tensor([math.exp(-.75**2), 1., 1., 1.]))
        self.assertGreater(6 * float(score[1]) - .75, 6 * float(score[0]))

    def test_signed_filter_rejects_sway_but_charges_persistent_drift(self):
        for i in range(150):
            self.actual[:, 1] = torch.tensor([.04 * math.sin(4 * math.pi * i * .02), .04, -.04, -.06])
            cost = self.step()
            if i < 99:
                self.assertTrue(bool((cost == 0).all()))
            else:
                torch.testing.assert_close(cost, torch.tensor([0., 1., 1., 0.]))

    def test_partial_reset_clears_only_reset_episodes(self):
        self.actual[:, 1] = .04
        for i in range(120):
            self.step()
        before = self.term.average_error_mps.clone()
        self.term.reset(torch.tensor([0, 2]))
        torch.testing.assert_close(self.term.average_error_mps, before * torch.tensor([0., 1., 0., 1.]))
        self.term.reset()
        self.assertTrue(bool((self.term.average_error_mps == 0).all()))


class TrainingContract(unittest.TestCase):
    def test_only_planar_reward_changes(self):
        cfg = parent.config()
        terms, scene, commands = vars(cfg.rewards).copy(), cfg.scene, cfg.commands
        configure(cfg)
        self.assertIs(scene, cfg.scene)
        self.assertIs(commands, cfg.commands)
        for name, term in terms.items():
            if name != "track_lin_vel_xy":
                self.assertIs(getattr(cfg.rewards, name), term)
        self.assertEqual(set(vars(cfg.rewards)) - set(terms), {"vd21_forward_velocity", "vd21_lateral_drift"})
        contract.validate_environment_profile(cfg)
        cfg.rewards.track_lin_vel_xy = terms["track_lin_vel_xy"]
        with self.assertRaises(ValueError):
            contract.validate_environment_profile(cfg)

    def test_verified_source_or_exact_resume(self):
        cfg = configure(parent.config())
        saved = parent.checkpoint()
        saved["iter"] = 1000
        migrate = dict(migration=True, load_optimizer=False, restore_curriculum=True)
        contract.validate_checkpoint(saved, cfg, source_sha256=contract.PARENT_SHA256, **migrate)
        with self.assertRaisesRegex(ValueError, "model_1000"):
            contract.validate_checkpoint(saved, cfg, source_sha256="wrong", **migrate)
        saved.update(training_experiment_name=contract.EXPERIMENT, iter=32,
                     vd21_speed_profile=contract.speed_profile(),
                     vd21_parent_checkpoint={"experiment": parent.contract.EXPERIMENT, "iteration": 1000,
                                             "sha256": contract.PARENT_SHA256})
        resume = dict(migration=False, load_optimizer=True, restore_curriculum=True)
        contract.validate_checkpoint(saved, cfg, **resume)
        saved["vd21_speed_profile"]["lateral_tau_s"] = .5
        with self.assertRaisesRegex(ValueError, "identical objectives"):
            contract.validate_checkpoint(saved, cfg, **resume)

    def test_options_and_real_argument_validation(self):
        runner, env = Mock(), Mock()
        old.options.load_training_checkpoint(runner, env, contract.EXPERIMENT, vd21_from="model_1000.pt")
        runner.load.assert_called_once_with("model_1000.pt", load_optimizer=False, restore_curriculum=True, migrate_vd21=True)
        runner.reset_mock()
        old.options.load_training_checkpoint(runner, env, contract.EXPERIMENT, resume_path="vd21.pt")
        runner.load.assert_called_once_with("vd21.pt", load_optimizer=True, restore_curriculum=True)
        for args in ({}, {"vd21_from": ""}, {"vd21_from": "x", "resume_path": "y"}, {"resume_path": "y", "vd20_from": ""}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                old.options.load_training_checkpoint(runner, env, contract.EXPERIMENT, **args)
        for args in (["--vd21-from="], ["--vd21-from=x", "--resume"], ["--vd21-from=x", "--vd20-from="]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                old.runner_cpu.parse_training_args(args)

    def test_launcher_pins_reviewed_source_and_never_injects_it_for_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, VD21_PYTHON="/usr/bin/echo", VD21_CACHE_ROOT=tmp)
            script = str(Path(ROOT) / "scripts/train_vd21.sh")
            normal = subprocess.check_output(["bash", script], env=env, text=True)
            self.assertIn("vd20_alignment_long_20261118/model_1000.pt", normal)
            self.assertIn("--max_iterations 10000", normal)
            resumed = subprocess.check_output(["bash", script, "--resume", "--load_run", "saved"], env=env, text=True)
            self.assertNotIn("--vd21-from", resumed)


if __name__ == "__main__":
    unittest.main()
