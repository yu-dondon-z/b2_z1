"""CPU regression: gun direction, body velocity, isolation and real save/load."""
import ast
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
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
import test_vd19_refinement as previous

old = previous.old
ROOT, MDP, ASSETS = old.ROOT, old.MDP, old.ASSETS
contract = old.load("vd14_assets_cpu.vd20_contract", ASSETS/"vd20_contract.py")
with patch.dict(sys.modules, {"b2_z1": previous.amp.package}):
    rewards = old.load("vd14_mdp_cpu.vd20_rewards", MDP/"vd20_rewards.py")
    from b2_z1.rsl_rl.utils.vd20_alignment_metrics import sample_totals, log_values


def track_ang_vel_z_exp():
    pass


class Term(NS):
    def replace(self, **kwargs):
        return Term(**(vars(self) | kwargs))


def configure(cfg):
    path = MDP.parent/"b2_z1_vd20_env_cfg.py"
    fn = next(n for n in ast.parse(path.read_text()).body
              if isinstance(n, ast.FunctionDef) and n.name == "_configure_vd20")
    ns = dict(alignment_profile=contract.alignment_profile,
              RewTerm=lambda **kw: NS(**kw), SceneEntityCfg=lambda name, **kw: NS(name=name, **kw),
              PhysicsRateSwingClearance=previous.gait_cpu.rewards.PhysicsRateSwingClearance,
              track_planar_velocity_exp=rewards.track_planar_velocity_exp,
              working_alignment_penalty=rewards.working_alignment_penalty)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
    ns["_configure_vd20"](cfg)


def config():
    cfg = previous.config()
    del cfg.vd19_refinement_profile
    del cfg.rewards.vd19_working_yaw
    del cfg.rewards.vd19_swing_clearance_200hz
    cfg.rewards.track_ang_vel_z = Term(
        func=track_ang_vel_z_exp, weight=2.5, params={"command_name": "base_velocity", "std": .3})
    configure(cfg)
    return cfg


def checkpoint(migration=False):
    saved = old.checkpoint()
    if not migration:
        saved.update(training_experiment_name=contract.EXPERIMENT,
                     vd20_alignment_profile=contract.alignment_profile())
    return saved


class AlignmentKernels(unittest.TestCase):
    def test_zero_error_and_nonzero_lateral_or_turn_command_are_supported(self):
        command = torch.tensor([[.2, .08, .4], [-.2, -.03, -.3], [0., 0., 0.]])
        torch.testing.assert_close(rewards.planar_velocity_kernel(command, command), torch.ones(3))

    def test_lateral_error_is_not_as_cheap_as_forward_error(self):
        command = torch.tensor([[.2, 0., 0.]])
        forward = torch.tensor([[.225, 0., 0.]])
        lateral = torch.tensor([[.2, .025, 0.]])
        self.assertLess(float(rewards.planar_velocity_kernel(lateral, command)),
                        float(rewards.planar_velocity_kernel(forward, command)))
        self.assertAlmostEqual(float(rewards.planar_velocity_kernel(forward, command)),
                               math.exp(-(.025/.2)**2), places=6)
        self.assertAlmostEqual(float(rewards.planar_velocity_kernel(lateral, command)),
                               math.exp(-(.025/.04)**2), places=6)

    def test_lateral_sign_symmetry_and_boundedness(self):
        command = torch.zeros(2, 3)
        actual = torch.tensor([[.2, .05, 0.], [.2, -.05, 0.]])
        value = rewards.planar_velocity_kernel(actual, command)
        torch.testing.assert_close(value[0], value[1])
        self.assertTrue(bool(((0 <= value) & (value <= 1)).all()))

    def test_invalid_tolerances_rejected(self):
        for x in (0., -1., math.inf, math.nan):
            for key in ("forward_std", "lateral_std"):
                with self.subTest(x=x, key=key), self.assertRaises(ValueError):
                    rewards.planar_velocity_kernel(torch.zeros(1, 3), torch.zeros(1, 3), **{key:x})

    def test_old_ten_degree_loophole_is_closed_but_small_motion_allowed(self):
        p = contract.alignment_profile()
        for degrees in (0., 2.9, 10., 20.):
            actual, desired = previous.quaternion(math.pi+math.radians(degrees), 1.12), previous.quaternion(math.pi, 1.12)
            cost, _, valid = rewards.projected_axis_yaw_cost(actual, desired, p)
            self.assertTrue(bool(valid))
            if degrees < 3.: self.assertEqual(float(cost), 0.)
            else: self.assertGreater(float(cost), 0.)
        self.assertAlmostEqual(float(rewards.projected_axis_yaw_cost(
            previous.quaternion(math.pi+math.radians(10.), 1.12), previous.quaternion(math.pi, 1.12), p)[0]), .49, places=5)

    def test_rear_axis_is_not_flipped_and_pitch_is_not_locked(self):
        p = contract.alignment_profile()
        for pitch in (.3, .7, 1.12):
            cost = rewards.projected_axis_yaw_cost(previous.quaternion(math.pi, pitch),
                                                 previous.quaternion(math.pi, 1.12), p)[0]
            self.assertEqual(float(cost), 0.)
        cost = rewards.projected_axis_yaw_cost(previous.quaternion(0., 1.12),
                                             previous.quaternion(math.pi, 1.12), p)[0]
        self.assertEqual(float(cost), p["yaw_cost_cap"])

    def test_vertical_actual_axis_cannot_escape_cost(self):
        cost, _, valid = rewards.projected_axis_yaw_cost(previous.quaternion(0., math.pi/2),
            previous.quaternion(math.pi, 1.12), contract.alignment_profile())
        self.assertFalse(bool(valid)); self.assertEqual(float(cost), 4.)


class AlignmentConfig(unittest.TestCase):
    def test_only_two_replacements_and_two_additions_no_command_model_change(self):
        cfg = config()
        original, scene, commands = cfg.rewards.arm_deviation, cfg.scene, cfg.commands
        configure(cfg)
        self.assertIs(cfg.rewards.arm_deviation, original)
        self.assertIs(cfg.scene, scene); self.assertIs(cfg.commands, commands)
        self.assertFalse(hasattr(cfg.rewards, "vd19_working_yaw"))
        self.assertEqual(cfg.rewards.vd20_swing_clearance_200hz.weight, -.15)
        self.assertEqual(cfg.rewards.vd20_swing_clearance_200hz.params["profile"]["rhythm_weight"], 0.)
        contract.validate_environment_profile(cfg)

    def test_contract_rejects_parameter_and_reward_drift(self):
        for mutation in (
            lambda c:c.rewards.track_lin_vel_xy.params.update(lateral_std=.2),
            lambda c:c.rewards.track_ang_vel_z.params.update(std=.3),
            lambda c:c.vd20_alignment_profile.update(yaw_deadzone_rad=.2),
            lambda c:setattr(c.rewards.vd20_working_yaw, "weight", -10.),
            lambda c:setattr(c, "vd19_refinement_profile", {"version":1}),
            lambda c:setattr(c.rewards.arm_deviation, "weight", -2.),
        ):
            cfg=config(); mutation(cfg)
            with self.assertRaises(ValueError): contract.validate_environment_profile(cfg)

    def test_ppo_amp_inherit_vd14(self):
        path=MDP.parent/"agents/rsl_rl_ppo_cfg.py"
        cls=next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name=="VD20PPORunnerCfg")
        self.assertEqual(cls.bases[0].id, "VD14PPORunnerCfg")
        self.assertEqual({n.targets[0].id for n in cls.body if isinstance(n,ast.Assign)},
                         {"experiment_name","max_iterations","save_interval","keep_last_checkpoints"})


class AlignmentLoad(unittest.TestCase):
    def test_vd14_transfer_and_exact_resume_only(self):
        for migration in (True,False):
            contract.validate_checkpoint(checkpoint(migration),config(),migration=migration,
                load_optimizer=not migration,restore_curriculum=True)
        for missing in ("vd20_alignment_profile","vd14_posture_profile","vd5_curriculum_state","discriminator_state_dict"):
            saved=checkpoint();saved.pop(missing)
            with self.assertRaises(ValueError): contract.validate_checkpoint(saved,config(),migration=False,
                load_optimizer=True,restore_curriculum=True)
        saved=checkpoint(True);saved["training_experiment_name"]=previous.contract.EXPERIMENT
        with self.assertRaises(ValueError):contract.validate_checkpoint(saved,config(),migration=True,
            load_optimizer=False,restore_curriculum=True)

    def test_real_save_load_preserve_identity_course_and_amp(self):
        for migration in (True,False):
            saved=checkpoint(migration); method,ns=old.runner_cpu.load_method(saved)
            runner=old.runner_cpu.fake_runner(contract.EXPERIMENT);runner.env.cfg=config()
            with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules,{"b2_z1.assets.vd20_contract":contract}):
                path=Path(directory)/"parent.pt";torch.save(saved,path)
                method(runner,str(path),load_optimizer=not migration,restore_curriculum=True,migrate_vd20=migration)
                if migration:self.assertEqual(runner.vd20_parent_checkpoint["sha256"],hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(runner.alg.optimizer.load_state_dict.call_count,int(not migration))
            runner.alg.policy.load_state_dict.assert_called_once_with(saved["model_state_dict"])
            runner.alg.discriminator.load_state_dict.assert_called_once_with(saved["discriminator_state_dict"])
            ns["restore_vd5_curriculum_state"].assert_called_once_with(runner.env,saved["vd5_curriculum_state"])
            self.assertEqual(runner.current_learning_iteration,0 if migration else saved["iter"])
        runner.vd20_parent_checkpoint={"experiment":old.contract.EXPERIMENT,"iteration":5999}
        namespace=dict(torch=torch,deepcopy=deepcopy,os=os,tempfile=tempfile,
                       capture_vd5_curriculum_state=Mock(return_value={"version":1}))
        save=old.runner_cpu.runner_method("save",namespace)
        with tempfile.TemporaryDirectory() as directory,patch.dict(sys.modules,{"b2_z1.assets.vd20_contract":contract}):
            path=Path(directory)/"model.pt";save(runner,str(path));saved=torch.load(path,weights_only=False)
        self.assertEqual(saved["training_experiment_name"],contract.EXPERIMENT)
        self.assertEqual(saved["vd20_parent_checkpoint"]["iteration"],5999)
        contract.validate_checkpoint(saved,runner.env.cfg,migration=False,load_optimizer=True,restore_curriculum=True)

    def test_invalid_resume_rejected_before_any_policy_or_course_mutation(self):
        saved=checkpoint();saved["vd20_alignment_profile"]["lateral_std_mps"]=.2
        method,ns=old.runner_cpu.load_method(saved);runner=old.runner_cpu.fake_runner(contract.EXPERIMENT);runner.env.cfg=config()
        with patch.dict(sys.modules,{"b2_z1.assets.vd20_contract":contract}),self.assertRaises(ValueError):
            method(runner,"bad.pt",restore_curriculum=True)
        runner.alg.policy.load_state_dict.assert_not_called();ns["restore_vd5_curriculum_state"].assert_not_called()

    def test_options_and_cli_exclusivity(self):
        runner,env=Mock(),Mock()
        old.options.load_training_checkpoint(runner,env,contract.EXPERIMENT,vd20_from="vd14.pt")
        runner.load.assert_called_once_with("vd14.pt",load_optimizer=False,restore_curriculum=True,migrate_vd20=True)
        runner.reset_mock();old.options.load_training_checkpoint(runner,env,contract.EXPERIMENT,resume_path="vd20.pt")
        runner.load.assert_called_once_with("vd20.pt",load_optimizer=True,restore_curriculum=True)
        for kwargs in (dict(vd19_from=""),dict(vd20_from="",resume_path="x"),dict(warm_start="x")):
            with self.assertRaises(ValueError):old.options.load_training_checkpoint(Mock(),Mock(),contract.EXPERIMENT,**kwargs)
        for extra in (["--resume"],["--vd19-from="],["--vd5-warm-start=x"]):
            with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                old.runner_cpu.parse_training_args(["--vd20-from=x",*extra])

    def test_launcher_pins_good_baseline_and_resume_drops_transfer(self):
        with tempfile.TemporaryDirectory() as directory:
            env=dict(os.environ,VD20_PYTHON="/usr/bin/echo",VD20_CACHE_ROOT=directory)
            for extra in ([],["--resume","--load_run","saved"],["--vd20-from="]):
                output=subprocess.check_output(["bash",str(ROOT/"scripts/train_vd20.sh"),*extra],env=env,text=True)
                self.assertEqual("--vd20-from " in output,not extra)
                self.assertIn("--max_iterations 10000",output)
                self.assertIn("--load_run .*vd20_alignment_long.*",output)
                if not extra:self.assertIn("vd14_posture_long_20261116/model_5999.pt",output)


class AlignmentEvidence(unittest.TestCase):
    def sample(self,time=3.,valid=True):
        return sample_totals(torch.tensor([[.2,-.025,0.]]),torch.tensor([[0.,0.,0.]]),
            torch.tensor([[.2,0.,-.08]]),torch.tensor([.02]),torch.tensor([.17]),
            torch.tensor([valid]),torch.tensor([time]),contract.alignment_profile())

    def test_actual_error_not_command_or_reset_and_no_missing_zero(self):
        values=log_values(self.sample())
        self.assertAlmostEqual(float(values["steady_lateral_error_mps"]),.025,places=6)
        self.assertAlmostEqual(float(values["steady_yaw_rate_error_radps"]),.08,places=6)
        self.assertAlmostEqual(float(values["steady_gun_yaw_error_rad"]),.17,places=6)
        self.assertNotIn("steady_tcp_error_m",log_values(self.sample(time=1.)))
        self.assertNotIn("steady_gun_yaw_error_rad",log_values(self.sample(valid=False)))

    def test_reward_does_not_rewrite_command_or_lock_lateral_tcp(self):
        cmd=torch.cat((torch.tensor([[-.95,.2,-.48]]),previous.quaternion(math.pi,1.12)),dim=-1);before=cmd.clone()
        robot=NS(data=NS(root_lin_vel_b=torch.tensor([[.2,-.025,0.]]),root_ang_vel_b=torch.zeros(1,3)))
        commands={"ee_target":cmd,"base_velocity":torch.tensor([[.2,0.,-.08]])}
        env=NS(scene={"robot":robot},command_manager=NS(get_command=commands.__getitem__),episode_length_buf=torch.tensor([150]),step_dt=.02)
        with patch.object(rewards,"tcp_pose_b",return_value=(cmd[:,:3].clone(),cmd[:,3:].clone())):
            value=rewards.working_alignment_penalty(env,NS(name="robot"),contract.alignment_profile())
        self.assertEqual(float(value),0.);torch.testing.assert_close(cmd,before)
        robot.data.root_lin_vel_b.zero_()
        self.assertAlmostEqual(float(log_values(env._vd20_alignment_sample)["steady_body_vy_mps"]),-.025,places=6)

    def test_real_runner_writes_new_actual_metrics_and_amp(self):
        sample=self.sample()
        class Env(previous.amp.FakeEnv):
            def step(self,actions):
                self._vd20_alignment_sample=sample.clone()
                return super().step(actions)
        cfg=previous.amp.runner_config();cfg["experiment_name"]=contract.EXPERIMENT
        with tempfile.TemporaryDirectory() as directory,redirect_stdout(io.StringIO()):
            runner=previous.amp.AMP_OnPolicyRunner(Env(),cfg,log_dir=directory,device="cpu")
            with patch.object(runner,"save"):runner.learn(1)
            runner.writer.flush()
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            data=EventAccumulator(directory);data.Reload()
            self.assertAlmostEqual(data.Scalars("VD20Alignment/steady_lateral_error_mps")[-1].value,.025,places=6)
            self.assertTrue(any(s.startswith("AMPReward/") for s in data.Tags()["scalars"]))


if __name__=="__main__":
    unittest.main()
