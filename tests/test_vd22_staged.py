"""CPU regressions for three distinct exercises and safe checkpoint boundaries."""
import ast
import math
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import torch

import test_vd21_split_velocity as previous

old, ROOT, MDP, ASSETS = previous.old, previous.ROOT, previous.MDP, previous.ASSETS
contract = old.load('vd14_assets_cpu.vd22_contract', ASSETS / 'vd22_contract.py')
geom = old.load('vd22_geometry_cpu', MDP / 'commands/vd22_geometry.py')
curve = old.load('vd22_curve_cpu', MDP / 'commands/curve_geometry.py')


class VD22CurveCommand:
    pass


class VD22ToolCommand:
    pass


class GunClearanceTermination:
    pass


class GunClearancePenalty:
    pass


def configured(stage, **ablation):
    path = MDP.parent / 'b2_z1_vd22_env_cfg.py'
    fn = next(n for n in ast.parse(path.read_text()).body
              if isinstance(n, ast.FunctionDef) and n.name == '_configure_stage')
    ns = dict(stage_profile=contract.stage_profile, speed_profile=contract.speed_profile,
              ARM_REWARD_LITE_REMOVED=contract.ARM_REWARD_LITE_REMOVED,
              VD22CurveCommand=VD22CurveCommand, VD22ToolCommand=VD22ToolCommand,
              RewTerm=lambda **kw: NS(**kw),
              SceneEntityCfg=lambda name, **kw: NS(name=name, **kw),
              PersistentLateralDrift=previous.rewards.PersistentLateralDrift,
              track_forward_vel_x_exp=previous.rewards.track_forward_vel_x_exp)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), ns)
    cfg = previous.configure(previous.parent.config())
    cfg.commands.base_velocity = NS(path_type='turn')
    cfg.commands.ee_target.curriculum_enabled = False
    cfg.curriculum = NS()
    cfg.terminations = NS(vd12_gun_exclusion=NS(func=GunClearanceTermination, time_out=False, params={}))
    cfg.rewards.vd12_gun_clearance = NS(func=GunClearancePenalty, weight=-1., params={})
    cfg.rewards.vd12_geometry_failure = NS(weight=-100.)
    ns['_configure_stage'](cfg, stage, **ablation)
    return cfg


class StageExercise(unittest.TestCase):
    def test_arm_mix_changes_only_episode_mix_and_identity(self):
        original = configured('arm', reward_lite=True).vd22_stage_profile
        for pct in (0, 25, 50, 75):
            profile = configured('arm', reward_lite=True, move_pct=pct).vd22_stage_profile
            self.assertEqual(profile, dict(original, move_pct=pct, probabilities=[1-pct/100, pct/100, 0.]))
        with self.assertRaises(ValueError):
            configured('arm', reward_lite=True, move_pct=40)

    def test_probabilities_reserve_predecessor_exercises(self):
        draws = (torch.arange(1000) + .5) / 1000
        for stage, expected in zip(contract.STAGES, ([1000, 0, 0], [250, 750, 0], [200, 150, 650])):
            with self.subTest(stage=stage):
                modes = geom.episode_modes(draws, contract.stage_profile(stage)['probabilities'])
                self.assertEqual(modes.bincount(minlength=3).tolist(), expected)

    def test_tool_offsets_are_smooth_bounded_and_signed(self):
        mode = torch.tensor([0, 1, 1])
        amplitude = torch.tensor([.02, .06, -.06])
        period = torch.full((3,), 5.)
        coords = geom.exercise_positions_b_xy(mode, period / 4, amplitude, period, .95)
        torch.testing.assert_close(coords, torch.tensor([[-.95, 0, 0], [-.95, .06, 0], [-.95, -.06, 0]]))
        torch.testing.assert_close(geom.exercise_positions_b_xy(mode, period, amplitude, period, .95)[:, 1],
                                   torch.zeros(3), atol=1.e-7, rtol=0.)

    def test_path_generation_uses_geometric_cap_not_just_smaller_turn_angles(self):
        length = torch.tensor([7.4, 7.4], dtype=torch.double)
        theta = torch.tensor([[.75, -.75], [-.75, .75]], dtype=length.dtype)
        progress = torch.linspace(0, 1, 192, dtype=length.dtype)
        for stage in contract.STAGES:
            p = contract.stage_profile(stage)
            path, angles = curve.multi_turn_path(length, theta, p['max_curvature_per_m'],
                                                p['straight_lead_in_m'], p['turn_gap_m'], .6, progress)
            d = path[:, 1:, :2] - path[:, :-1, :2]
            a, b = d[:, :-1], d[:, 1:]
            cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
            k = 2 * cross.abs() / (a.norm(dim=-1) * b.norm(dim=-1) * (a + b).norm(dim=-1))
            self.assertLessEqual(float(k.max()), p['max_curvature_per_m'] + 1.e-8)
            if stage == 'track':
                self.assertTrue(bool((angles.abs() > math.radians(20)).all()))
                self.assertAlmostEqual(float(k.max()), .5)

    def test_actual_phase_config_and_hydra_mismatch(self):
        for stage in contract.STAGES:
            with self.subTest(stage=stage):
                cfg = configured(stage)
                contract.validate_environment(cfg)
                cfg.commands.base_velocity.max_curvature = 1.
                with self.assertRaisesRegex(ValueError, 'actual commands'):
                    contract.validate_environment(cfg)

    def test_soft_descent_changes_only_one_reward_weight(self):
        baseline = configured('arm')
        candidate = configured('arm', soft_descent=True)
        self.assertEqual(candidate.commands, baseline.commands)
        self.assertEqual(candidate.vd22_stage_profile, dict(baseline.vd22_stage_profile, foot_descent_weight=-1.))
        self.assertEqual(candidate.rewards.vd9_foot_descent_200hz.weight, -1.)
        self.assertEqual(baseline.rewards.vd9_foot_descent_200hz.weight, -2.)
        contract.validate_environment(candidate)
        candidate.rewards.vd9_foot_descent_200hz.weight = -2.
        self.assertEqual(candidate.rewards, baseline.rewards)
        with self.assertRaisesRegex(ValueError, 'vd9_foot_descent_200hz'):
            contract.validate_environment(candidate)
        with self.assertRaisesRegex(ValueError, 'arm-only'):
            configured('track', soft_descent=True)

    def test_reward_lite_removes_only_four_rewards_and_retains_guards(self):
        baseline = configured('arm')
        candidate = configured('arm', reward_lite=True)
        removed = ['vd9_foot_descent_200hz', 'vd20_swing_clearance_200hz',
                   'vd14_front_width', 'vd12_geometry_failure']
        self.assertEqual(candidate.commands, baseline.commands)
        self.assertEqual(candidate.terminations, baseline.terminations)
        self.assertEqual(candidate.vd22_stage_profile, dict(baseline.vd22_stage_profile, removed_reward_terms=removed))
        self.assertEqual(vars(candidate.rewards), vars(baseline.rewards) | dict.fromkeys(removed))
        contract.validate_environment(candidate)
        for name in removed:
            with self.subTest(name=name):
                wrong = configured('arm', reward_lite=True)
                setattr(wrong.rewards, name, NS(weight=0.))
                with self.assertRaisesRegex(ValueError, 'reward-lite'):
                    contract.validate_environment(wrong)
        for manager, term in (('terminations', 'vd12_gun_exclusion'), ('rewards', 'vd12_gun_clearance')):
            wrong = configured('arm', reward_lite=True)
            setattr(getattr(wrong, manager), term, None)
            with self.assertRaisesRegex(ValueError, 'retain geometry termination and clearance'):
                contract.validate_environment(wrong)
        candidate.rewards.vd11_foot_impact_200hz = None
        with self.assertRaisesRegex(ValueError, 'vd11_foot_impact_200hz'):
            contract.validate_environment(candidate)
        with self.assertRaisesRegex(ValueError, 'arm-only'):
            configured('track', reward_lite=True)
        with self.assertRaisesRegex(ValueError, 'cannot be combined'):
            configured('arm', soft_descent=True, reward_lite=True)


class StageLoad(unittest.TestCase):
    def test_ablation_pins_arm_750_and_separates_resume(self):
        base = configured('arm')
        soft = configured('arm', soft_descent=True)
        reduced = configured('arm', reward_lite=True)
        source = dict(previous.parent.checkpoint(), training_experiment_name=contract.EXPERIMENT, iter=750,
                      vd22_stage_profile=base.vd22_stage_profile, vd22_speed_profile=base.vd22_speed_profile,
                      vd21_speed_profile=base.vd21_speed_profile, vd22_source_checkpoint={'path': 'gait.pt'},
                      vd5_curriculum_state={'ground_blend': 1., 'ground_transition_steps': 0,
                                            'common_curriculum': {'curve_level': 0.}})
        transfer = dict(transfer=True, load_optimizer=False, restore_curriculum=False)
        resume = dict(transfer=False, load_optimizer=True, restore_curriculum=True)
        digest = contract.ARM_ABLATION_PARENT_SHA256
        ladder = [configured('arm', reward_lite=True, move_pct=p) for p in (25, 50, 75)]
        contract.validate_checkpoint(source, ladder[0], digest=digest, **transfer)
        saved_rung = dict(source, vd22_source_checkpoint=dict(experiment=contract.EXPERIMENT, stage='arm',
                                                             iteration=750, sha256=digest))
        def track_lin_vel_xy_exp():
            pass
        xy = configured('arm', reward_lite=True, move_pct=25)
        xy.rewards.vd21_forward_velocity = xy.rewards.vd21_lateral_drift = None
        for width, other_width in ((.5, .2), (.2, .5)):
            xy.vd22_speed_profile = contract.speed_profile(True, xy_std=width)
            xy.rewards.track_lin_vel_xy = NS(func=track_lin_vel_xy_exp, weight=6.,
                                             params=dict(command_name="base_velocity", std=width))
            contract.validate_checkpoint(source, xy, digest=digest, **transfer)
            saved = dict(saved_rung, vd22_stage_profile=xy.vd22_stage_profile,
                         vd22_speed_profile=xy.vd22_speed_profile)
            contract.validate_checkpoint(saved, xy, **resume)
            with self.assertRaises(ValueError):
                contract.validate_checkpoint(dict(saved, vd22_speed_profile=contract.speed_profile(True, xy_std=other_width)),
                                             xy, **resume)
        xy.vd22_stage_profile = contract.stage_profile('arm', reward_lite=True, move_pct=25, small_amp=True)
        self.assertEqual(xy.vd22_stage_profile['laterality_amplitude_m'], [.005, .010])
        hold = dict(saved, iter=500, vd22_stage_profile=contract.stage_profile('arm', reward_lite=True, move_pct=0))
        contract.validate_checkpoint(hold, xy, digest=contract.HOLD500_SHA256, **transfer)
        with self.assertRaises(ValueError):
            contract.validate_checkpoint(hold, xy, digest='wrong', **transfer)
        small = dict(hold, vd22_stage_profile=xy.vd22_stage_profile,
                     vd22_source_checkpoint=dict(iteration=500, sha256=contract.HOLD500_SHA256))
        contract.validate_checkpoint(small, xy, **resume)
        last=small
        for name,(pct,amp) in contract.AUTO_RUNGS.items():
            xy.vd22_stage_profile=contract.stage_profile('arm',reward_lite=True,move_pct=pct,auto=name)
            self.assertEqual(xy.vd22_stage_profile['laterality_amplitude_m'],amp)
            contract.validate_checkpoint(last,xy,**transfer)
            with self.assertRaises(ValueError):
                contract.validate_checkpoint(last,xy,**resume)
            last=dict(last,vd22_stage_profile=xy.vd22_stage_profile)
            contract.validate_checkpoint(last,xy,**resume)
        with self.assertRaises(ValueError):
            contract.validate_checkpoint(hold, xy, **resume)
        for i, cfg in enumerate(ladder):
            saved_rung['vd22_stage_profile'] = cfg.vd22_stage_profile
            contract.validate_checkpoint(saved_rung, cfg, **resume)
            for j, target in enumerate(ladder):
                if j == i + 1:
                    contract.validate_checkpoint(saved_rung, target, **transfer)
                else:
                    with self.assertRaises(ValueError):
                        contract.validate_checkpoint(saved_rung, target, **transfer)
                if j != i:
                    with self.assertRaises(ValueError):
                        contract.validate_checkpoint(saved_rung, target, **resume)
        for variant, other in ((soft, reduced), (reduced, soft)):
            with self.subTest(profile=variant.vd22_stage_profile):
                contract.validate_checkpoint(source, variant, digest=digest, **transfer)
                for saved, sha in ((dict(source, iter=751), digest), (source, 'other')):
                    with self.assertRaisesRegex(ValueError, 'model_750.pt'):
                        contract.validate_checkpoint(saved, variant, digest=sha, **transfer)
                with self.assertRaises(ValueError):
                    contract.validate_checkpoint(source, variant, **resume)
                saved = dict(source, vd22_stage_profile=variant.vd22_stage_profile,
                             vd22_source_checkpoint={'experiment': contract.EXPERIMENT, 'stage': 'arm',
                                                     'iteration': 750, 'sha256': digest})
                contract.validate_checkpoint(saved, variant, **resume)
                for wrong in (base, other):
                    with self.assertRaises(ValueError):
                        contract.validate_checkpoint(saved, wrong, **resume)
                with self.assertRaises(ValueError):
                    contract.validate_checkpoint(saved, configured('track'), **transfer)
                saved['vd22_source_checkpoint']['sha256'] = 'other'
                with self.assertRaisesRegex(ValueError, 'provenance'):
                    contract.validate_checkpoint(saved, variant, **resume)

    def test_no_skipping_stages_or_using_another_stage_as_resume(self):
        transfer = dict(transfer=True, load_optimizer=False, restore_curriculum=False)
        resume = dict(transfer=False, load_optimizer=True, restore_curriculum=True)
        initial = previous.parent.checkpoint()
        initial['iter'] = 1000
        gait, arm, track = (configured(stage) for stage in contract.STAGES)
        contract.validate_checkpoint(initial, gait, digest=previous.contract.PARENT_SHA256, **transfer)
        with self.assertRaisesRegex(ValueError, 'model_1000'):
            contract.validate_checkpoint(initial, gait, digest='bad', **transfer)
        for saved_stage, target in (('gait', arm), ('arm', track)):
            saved_cfg = configured(saved_stage)
            saved = dict(initial, training_experiment_name=contract.EXPERIMENT,
                         vd22_stage_profile=saved_cfg.vd22_stage_profile,
                         vd22_speed_profile=saved_cfg.vd22_speed_profile,
                         vd21_speed_profile=saved_cfg.vd21_speed_profile, vd22_source_checkpoint={'path': 'reviewed.pt'},
                         vd5_curriculum_state={'ground_blend': 1., 'ground_transition_steps': 0,
                                               'common_curriculum': {'curve_level': 0.}})
            contract.validate_checkpoint(saved, target, **transfer)
            contract.validate_checkpoint(saved, saved_cfg, **resume)
            with self.assertRaises(ValueError):
                contract.validate_checkpoint(saved, target, **resume)
            with self.assertRaises(ValueError):
                contract.validate_checkpoint(saved, gait, **transfer)

    def test_training_modes_and_stage_launch(self):
        runner, env = Mock(), Mock()
        old.options.load_training_checkpoint(runner, env, contract.EXPERIMENT, vd22_from='a.pt')
        runner.load.assert_called_once_with('a.pt', load_optimizer=False, restore_curriculum=False, migrate_vd22=True)
        runner.reset_mock()
        old.options.load_training_checkpoint(runner, env, contract.EXPERIMENT, resume_path='same.pt')
        runner.load.assert_called_once_with('same.pt', load_optimizer=True, restore_curriculum=True)
        for args in ({}, {'vd22_from': ''}, {'vd22_from': 'a', 'resume_path': 'b'}, {'vd21_from': 'a', 'resume_path': 'b'}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                old.options.load_training_checkpoint(runner, env, contract.EXPERIMENT, **args)
        with tempfile.TemporaryDirectory() as cache:
            envvars = dict(os.environ, VD22_PYTHON='/usr/bin/echo', VD22_CACHE_ROOT=cache)
            launch = ['bash', str(Path(ROOT) / 'scripts/train_vd22.sh')]
            gait = subprocess.check_output(launch + ['gait'], env=envvars, text=True)
            arm = subprocess.run(launch + ['arm'], env=envvars, capture_output=True, text=True)
            resume = subprocess.check_output(launch + ['track', '--resume'], env=envvars, text=True)
            ablation = subprocess.check_output(launch + ['arm-soft-descent', '--vd22-from', 'arm.pt'],
                                               env=envvars, text=True)
            ablation_resume = subprocess.check_output(launch + ['arm-soft-descent', '--resume'], env=envvars, text=True)
            reduced = subprocess.check_output(launch + ['arm-reward-lite', '--vd22-from', 'arm.pt'],
                                              env=envvars, text=True)
            reduced_resume = subprocess.check_output(launch + ['arm-reward-lite', '--resume'], env=envvars, text=True)
            self.assertIn('model_1000.pt', gait)
            self.assertIn('Unitree-b2z1-VD22-Gait', gait)
            self.assertEqual(arm.returncode, 2)
            self.assertIn('Unitree-b2z1-VD22-Track', resume)
            self.assertNotIn('--vd22-from', resume)
            self.assertIn('Unitree-b2z1-VD22-ArmSoftDescent', ablation)
            self.assertIn('--max_iterations 4000', ablation)
            self.assertIn('--vd22-from arm.pt', ablation)
            self.assertIn('--load_run .*_vd22_arm_soft_descent_long.*', ablation_resume)
            self.assertNotIn('--vd22-from', ablation_resume)
            self.assertIn('Unitree-b2z1-VD22-ArmRewardLite', reduced)
            self.assertIn('--max_iterations 4000', reduced)
            self.assertIn('--vd22-from arm.pt', reduced)
            self.assertIn('--load_run .*_vd22_arm_reward_lite_long.*', reduced_resume)
            self.assertNotIn('--vd22-from', reduced_resume)
