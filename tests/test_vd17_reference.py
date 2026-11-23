"""CPU checks for clean reward allowlist, AMP mixing, loading and logging."""
import ast
from copy import deepcopy
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import subprocess
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch
import test_amp as amp
import test_vd14_posture as old

ROOT = old.ROOT
contract = old.load("vd14_assets_cpu.vd17_contract", old.ASSETS / "vd17_contract.py")
metrics = old.load("amp_metrics_cpu", ROOT / "source/b2_z1/b2_z1/rsl_rl/utils/amp_reward_metrics.py")


class RewardAccounting(unittest.TestCase):
    def test_matches_actual_discriminator_for_all_mixing_modes_and_single_env(self):
        for lerp in (0., .3, .8, 1.):
            for n in (1, 8):
                d = amp.AMP_Discriminator(86, .2, [8], "cpu", task_reward_lerp=lerp)
                task = torch.linspace(-1, 2, n)
                combined, score = d.predict_amp_reward(torch.randn(n, 43), torch.randn(n, 43), task)
                values = dict(zip(metrics.METRIC_NAMES, metrics.reward_metrics(d, task, combined, score)))
                torch.testing.assert_close(values["combined"], values["task_weighted"] + values["style_weighted"])
                torch.testing.assert_close(values["task_raw"], task.mean())

    def test_does_not_transform_the_mean_score_or_mutate_inputs(self):
        d = NS(amp_reward_coef=.2, task_reward_lerp=.8)
        score = torch.tensor([[-3.], [1.]])
        task = torch.tensor([-1., 1.])
        clone = task.clone()
        result = metrics.reward_metrics(d, task, torch.tensor([-.8, .84]), score)
        self.assertAlmostEqual(float(result[2]), .1, places=6)
        self.assertAlmostEqual(float(result[3]), .02, places=6)
        self.assertEqual(float(result[6]), .5)
        torch.testing.assert_close(task, clone)

    def test_actual_runner_logs_the_contributions_without_changing_reward(self):
        cfg = amp.runner_config()
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            runner = amp.AMP_OnPolicyRunner(amp.FakeEnv(), cfg, log_dir=directory, device="cpu")
            runner.learn(1)
            runner.writer.flush()
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            data = EventAccumulator(directory)
            data.Reload()
            vals = {name: data.Scalars(f"AMPReward/{name}_per_step")[-1].value
                    for name in metrics.METRIC_NAMES}
            self.assertAlmostEqual(vals["combined"], vals["task_weighted"] + vals["style_weighted"], places=6)
            self.assertGreaterEqual(vals["style_weighted"], 0.)
            self.assertLessEqual(vals["style_weighted"], .040001)


def env_cfg():
    spec = {name: NS(weight=value) for name, value in contract.REWARD_WEIGHTS.items()}
    for name, std in (("track_lin_vel_xy", .5), ("track_ang_vel_z", .5),
                      ("end_effector_position_tracking_exp", .1)):
        spec[name].params = {"std": std}
    return NS(rewards=NS(**spec), vd17_reference_profile=contract.reference_profile(),
              scene=NS(robot=NS(spawn=NS(asset_path=str(old.mount.ASSET)))),
              vd13_mount_profile=old.mount.mount_profile(),
              vd12_geometry_profile=old.geometry.geometry_profile(old.mount.ASSET),
              commands=NS(ee_target=NS(vd5_seam_trailing_distance=.95)),
              sim=NS(dt=.005), decimation=4)


class ReferenceContract(unittest.TestCase):
    def test_motion_data_order_and_amp_observation_definition_match_reference(self):
        for relative in ["source/b2_z1/b2_z1/amp_config.py"] + [str(Path(p).relative_to(ROOT)) for p in amp.MOTION_FILES]:
            expected = subprocess.check_output(["git", "show", contract.REFERENCE_COMMIT + ":" + relative], cwd=ROOT)
            self.assertEqual((ROOT / relative).read_bytes(), expected, relative)
        relative = "source/b2_z1/b2_z1/tasks/manager_based/b2_z1/b2_z1_env_cfg.py"
        original = subprocess.check_output(["git", "show", contract.REFERENCE_COMMIT + ":" + relative], cwd=ROOT, text=True)
        def amp_block(source):
            return ast.dump(next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ClassDef) and n.name == "AMPObsCfg"))
        self.assertEqual(amp_block(original), amp_block((ROOT / relative).read_text()))

    def test_explicit_reward_set_has_no_zero_or_historical_gait_terms(self):
        cfg = env_cfg()
        contract.validate_environment_profile(cfg)
        self.assertEqual(len(contract.REWARD_WEIGHTS), 20)
        self.assertNotIn(0., contract.REWARD_WEIGHTS.values())
        for name in ("base_tilt", "vd9_foot_descent_200hz", "vd14_front_width", "vd15_swing_clearance_200hz",
                     "vd15_gait_rhythm_200hz", "vd16_gait_balance_200hz", "vd16_gun_load_lateral"):
            cfg.rewards.__dict__[name] = NS(weight=0.)
            with self.assertRaises(ValueError):
                contract.validate_environment_profile(cfg)
            del cfg.rewards.__dict__[name]

    def test_source_config_replaces_container_instead_of_muting_old_terms(self):
        path = ROOT / "source/b2_z1/b2_z1/tasks/manager_based/b2_z1/b2_z1_vd17_env_cfg.py"
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "VD17RewardsCfg")
        names = {n.targets[0].id for n in cls.body if isinstance(n, ast.Assign)}
        self.assertEqual(names, set(contract.REWARD_WEIGHTS))
        self.assertIn("cfg.rewards = VD17RewardsCfg()", path.read_text())
        self.assertIn("B2Z1VD13EnvCfg", path.read_text())
        self.assertNotIn("VD16EnvCfg", path.read_text())

    def test_different_reference_source_is_rejected(self):
        ck = dict(model_state_dict={}, discriminator_state_dict={},
                  amp_normalizer_state_dict=dict(mean=0., var=1., count=100), iter=1)
        with tempfile.NamedTemporaryFile() as file:
            with self.assertRaisesRegex(ValueError, "verified dual_cmd"):
                contract.validate_checkpoint(ck, env_cfg(), source_path=file.name,
                                             load_optimizer=False, restore_curriculum=False)

    def test_resume_requires_full_state_and_unchanged_reward_profile(self):
        cfg = env_cfg()
        ck = dict(model_state_dict={}, discriminator_state_dict={},
                  amp_normalizer_state_dict=dict(mean=0., var=1., count=100), iter=1,
                  optimizer_state_dict={"state": {}}, vd5_curriculum_state={"version": 2},
                  training_experiment_name=contract.EXPERIMENT,
                  vd17_reference_profile=contract.reference_profile(),
                  vd13_mount_profile=cfg.vd13_mount_profile, vd12_geometry_profile=cfg.vd12_geometry_profile)
        contract.validate_checkpoint(ck, cfg, source_path="unused", load_optimizer=True, restore_curriculum=True)
        for key in ("optimizer_state_dict", "vd5_curriculum_state", "vd17_reference_profile"):
            bad = deepcopy(ck)
            bad.pop(key)
            with self.assertRaises(ValueError):
                contract.validate_checkpoint(bad, cfg, source_path="unused", load_optimizer=True, restore_curriculum=True)

    def test_load_modes_are_exclusive_even_for_empty_explicit_source(self):
        runner, env = Mock(), Mock()
        old.options.load_training_checkpoint(runner, env, contract.EXPERIMENT, vd17_from="original")
        runner.load.assert_called_once_with("original", load_optimizer=False, restore_curriculum=False)
        self.assertEqual(runner.current_learning_iteration, 0)
        for kwargs in (dict(vd17_from="", resume_path="run"), dict(vd16_from=""), dict(warm_start="old")):
            with self.assertRaises(ValueError):
                old.options.load_training_checkpoint(Mock(), Mock(), contract.EXPERIMENT, **kwargs)
        with self.assertRaises(ValueError):
            old.options.load_training_checkpoint(Mock(), Mock(), "other", vd17_from="")


if __name__ == "__main__":
    unittest.main()
