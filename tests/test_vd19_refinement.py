"""CPU checks for VD14-preserving clearance and free-zone working yaw."""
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
import test_vd15_gait as gait_cpu
import test_amp as amp

old = gait_cpu.previous
ROOT, MDP, ASSETS = old.ROOT, old.MDP, old.ASSETS
contract = old.load("vd14_assets_cpu.vd19_contract", ASSETS / "vd19_contract.py")
with patch.dict(sys.modules, {"b2_z1": amp.package}):
    rewards = old.load("vd14_mdp_cpu.vd19_rewards", MDP / "vd19_rewards.py")
    from b2_z1.rsl_rl.utils.vd19_tracking_metrics import sample_totals, log_values, NAMES


def quaternion(yaw=0., pitch=0.):
    # Rz(yaw) Ry(pitch), wxyz.
    return torch.tensor([[math.cos(yaw/2)*math.cos(pitch/2),
                          -math.sin(yaw/2)*math.sin(pitch/2),
                          math.cos(yaw/2)*math.sin(pitch/2),
                          math.sin(yaw/2)*math.cos(pitch/2)]])


def configure(cfg):
    path = MDP.parent / "b2_z1_vd19_env_cfg.py"
    fn = next(n for n in ast.parse(path.read_text()).body
              if isinstance(n, ast.FunctionDef) and n.name == "_configure_vd19")
    ns = dict(refinement_profile=contract.refinement_profile,
              swing_measurement_profile=contract.swing_measurement_profile,
              RewTerm=lambda **kw: NS(**kw), SceneEntityCfg=lambda name, **kw: NS(name=name, **kw),
              PhysicsRateSwingClearance=gait_cpu.rewards.PhysicsRateSwingClearance,
              working_yaw_penalty=rewards.working_yaw_penalty)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
    ns["_configure_vd19"](cfg)


def config():
    cfg = NS(scene=NS(robot=NS(spawn=NS(asset_path=old.mount.ASSET))),
             commands=NS(ee_target=NS(vd5_seam_trailing_distance=.95)), sim=NS(dt=.005), decimation=4,
             vd13_mount_profile=old.mount.mount_profile(),
             vd12_geometry_profile=old.geometry.geometry_profile(old.mount.ASSET),
             vd14_posture_profile=old.contract.posture_profile(),
             rewards=NS(base_tilt=NS(func=old.tilt.base_tilt_penalty, weight=-8., params=dict(deadzone=.07, scale=.15)),
                        vd14_front_width=NS(func=old.rewards.front_stance_width_penalty, weight=-2.,
                            params=dict(minimum_width=.42, scale=.10,
                                asset_cfg=NS(body_names=["FL_foot", "FR_foot"], preserve_order=True)))))
    for name, weight in {"arm_deviation": -.1, "end_effector_orientation_error": -.4,
                        "vd9_foot_descent_200hz": -2., "vd11_foot_impact_200hz": -.5,
                        "vd11_world_tcp_highpass_200hz": -.3}.items():
        setattr(cfg.rewards, name, NS(weight=weight))
    configure(cfg)
    return cfg


def checkpoint(migration=False):
    saved = old.checkpoint()
    if not migration:
        saved.update(training_experiment_name=contract.EXPERIMENT,
                     vd19_refinement_profile=contract.refinement_profile())
    return saved


class WorkingYaw(unittest.TestCase):
    def value(self, degrees, target=math.pi, pitch=1.12):
        return rewards.projected_axis_yaw_cost(
            quaternion(target+math.radians(degrees), pitch), quaternion(target, pitch),
            contract.refinement_profile())

    def test_free_zone_and_signed_wrap_are_symmetric(self):
        for a in (0., 5., 9.9):
            self.assertEqual(float(self.value(a)[0]), 0.)
        for a in (11., 20., 45.):
            torch.testing.assert_close(self.value(a)[0], self.value(-a)[0])
        self.assertAlmostEqual(float(self.value(30.)[0]), 1., places=5)
        self.assertAlmostEqual(float(self.value(2., target=math.radians(179.))[1]), math.radians(2.), places=5)

    def test_pitch_is_not_forced_horizontal_and_axial_roll_is_free(self):
        for pitch in (.3, .7, 1.12):
            value = rewards.projected_axis_yaw_cost(quaternion(math.pi, pitch),
                quaternion(math.pi, .9), contract.refinement_profile())
            self.assertEqual(float(value[0]), 0.)
        # Postmultiply a rotation around gun-local X: the gun axis is unchanged.
        frame = sys.modules["vd14_mdp_cpu.tcp_frame"]
        q = quaternion(math.pi+.4, 1.12)
        roll = torch.tensor([[math.cos(.7), math.sin(.7), 0., 0.]])
        rotated = frame.quat_mul(q, roll)
        a = rewards.projected_axis_yaw_cost(q, quaternion(math.pi, 1.12), contract.refinement_profile())
        b = rewards.projected_axis_yaw_cost(rotated, quaternion(math.pi, 1.12), contract.refinement_profile())
        torch.testing.assert_close(a[0], b[0])

    def test_quaternion_sign_does_not_flip_the_reward(self):
        p = contract.refinement_profile()
        q, goal = quaternion(2.5, 1.), quaternion(math.pi, 1.)
        for x, y in ((q, goal), (-q, goal), (q, -goal), (-q, -goal)):
            torch.testing.assert_close(rewards.projected_axis_yaw_cost(x, y, p)[0],
                                       rewards.projected_axis_yaw_cost(q, goal, p)[0])

    def test_vertical_or_invalid_axes_are_not_false_zero_measurements(self):
        for q in (quaternion(0., math.pi/2), torch.zeros(1, 4), torch.full((1, 4), float("nan"))):
            cost, yaw, valid = rewards.projected_axis_yaw_cost(q, quaternion(), contract.refinement_profile())
            self.assertFalse(bool(valid))
            self.assertEqual(float(cost), contract.refinement_profile()["yaw_cost_cap"])
            self.assertTrue(bool(torch.isfinite(yaw)))

    def test_vertical_command_does_not_invent_a_heading_target(self):
        cost, _, valid = rewards.projected_axis_yaw_cost(
            quaternion(.4, .7), quaternion(0., math.pi/2), contract.refinement_profile())
        self.assertEqual(float(cost), 0.)
        self.assertFalse(bool(valid))

    def test_cost_is_bounded_not_a_hard_joint_limit(self):
        p = contract.refinement_profile()
        for angle in range(-180, 181, 5):
            cost = self.value(angle)[0]
            self.assertGreaterEqual(float(cost), 0.)
            self.assertLessEqual(float(cost), p["yaw_cost_cap"])
        self.assertAlmostEqual(float(self.value(50.)[0]), 4., places=4)

    def test_invalid_scales_are_rejected(self):
        for name in ("yaw_deadzone_rad", "yaw_scale_rad", "yaw_cost_cap", "minimum_axis_projection"):
            p = contract.refinement_profile(); p[name] = float("nan")
            with self.subTest(name=name), self.assertRaises(ValueError):
                rewards.projected_axis_yaw_cost(quaternion(), quaternion(), p)

    def test_reward_does_not_penalize_lateral_tracking_or_change_command(self):
        command = torch.cat((torch.tensor([[-.95, .25, -.48]]), quaternion(math.pi, 1.12)), dim=-1)
        before = command.clone()
        commands = {"ee_target": command, "base_velocity": torch.tensor([[.2, 0., .04]])}
        robot = NS(data=NS(root_lin_vel_b=torch.tensor([[.2, 0., 0.]])))
        env = NS(scene={"robot": robot}, command_manager=NS(get_command=commands.__getitem__),
                 episode_length_buf=torch.tensor([150]), step_dt=.02)
        with patch.object(rewards, "tcp_pose_b", return_value=(command[:, :3].clone(), command[:, 3:].clone())):
            value = rewards.working_yaw_penalty(env, NS(name="robot"), contract.refinement_profile())
        self.assertEqual(float(value), 0.)
        torch.testing.assert_close(command, before)
        robot.data.root_lin_vel_b.zero_()  # post-reward reset must not rewrite the evidence
        self.assertAlmostEqual(float(log_values(env._vd19_tracking_sample)["steady_body_vx_mps"]), .2, places=6)


class ClearanceAndIsolation(unittest.TestCase):
    def test_clearance_is_same_measured_definition_but_small_no_rhythm_charge(self):
        p = contract.swing_measurement_profile()
        self.assertEqual(p["clearance_target_m"], .025)
        self.assertEqual(p["clearance_weight"], -.15)
        self.assertEqual(p["rhythm_weight"], 0.)
        env, cfg, command = gait_cpu.fake_env()
        cfg.params["profile"] = p
        term = gait_cpu.rewards.PhysicsRateSwingClearance(cfg, env)
        cost = 0.
        for i in range(44):
            air = 8 <= i < 28
            env.scene["robot"].data.body_link_pos_w[0, 0, 2] = .042 if air else .032
            env.scene["contact_forces"].data.net_forces_w[0, 0, 2] = 0. if air else 100.
            term._sample()
            if i % 4 == 3:
                cost += float(term(env, **cfg.params)) * env.step_dt * abs(p["clearance_weight"])
        self.assertAlmostEqual(cost, .15*.36/4, places=6)
        self.assertFalse(term.include_overdue)

    def test_only_two_additions_preserve_original_objects(self):
        cfg = config()
        cfg.rewards = NS(original=object())
        original = cfg.rewards.original
        scene, commands = cfg.scene, cfg.commands
        configure(cfg)
        self.assertEqual(set(vars(cfg.rewards)), {"original", "vd19_swing_clearance_200hz", "vd19_working_yaw"})
        self.assertIs(cfg.rewards.original, original)
        self.assertIs(cfg.scene, scene); self.assertIs(cfg.commands, commands)
        source = (MDP.parent / "b2_z1_vd19_env_cfg.py").read_text()
        self.assertIn("B2Z1VD14EnvCfg", source)
        self.assertNotIn("B2Z1VD15EnvCfg", source)

    def test_contract_rejects_reward_or_profile_drift(self):
        contract.validate_environment_profile(config())
        for mutation in (lambda c: setattr(c.rewards.arm_deviation, "weight", -2.),
                         lambda c: c.vd19_refinement_profile.update(yaw_weight=-10.),
                         lambda c: setattr(c, "vd16_balance_profile", {"version": 1}),
                         lambda c: setattr(c.rewards.vd19_swing_clearance_200hz.params["sensor_cfg"], "preserve_order", False)):
            cfg = config(); mutation(cfg)
            with self.assertRaises(ValueError): contract.validate_environment_profile(cfg)

    def test_ppo_inherits_vd14_without_other_algorithm_changes(self):
        path = MDP.parent / "agents/rsl_rl_ppo_cfg.py"
        cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "VD19PPORunnerCfg")
        self.assertEqual(cls.bases[0].id, "VD14PPORunnerCfg")
        names = {n.targets[0].id for n in cls.body if isinstance(n, ast.Assign)}
        self.assertEqual(names, {"experiment_name", "max_iterations", "save_interval", "keep_last_checkpoints"})


class StateAndLaunch(unittest.TestCase):
    def test_only_vd14_transfer_or_matching_vd19_resume(self):
        for migration in (True, False):
            contract.validate_checkpoint(checkpoint(migration), config(), migration=migration,
                load_optimizer=not migration, restore_curriculum=True)
        for experiment in ("b2_z1_vd15_swing_rhythm_amp", "b2_z1_vd17_amp_reference"):
            saved = checkpoint(True); saved["training_experiment_name"] = experiment
            with self.assertRaises(ValueError):
                contract.validate_checkpoint(saved, config(), migration=True, load_optimizer=False, restore_curriculum=True)
        for key in ("vd19_refinement_profile", "vd14_posture_profile", "vd13_mount_profile", "vd5_curriculum_state", "discriminator_state_dict"):
            saved = checkpoint(); saved.pop(key)
            with self.subTest(key=key), self.assertRaises(ValueError):
                contract.validate_checkpoint(saved, config(), migration=False, load_optimizer=True, restore_curriculum=True)

    def test_real_save_is_independent_and_keeps_parent_identity(self):
        runner = old.runner_cpu.fake_runner(contract.EXPERIMENT)
        runner.env.cfg = config()
        runner.vd19_parent_checkpoint = dict(experiment=old.contract.EXPERIMENT, iteration=5999)
        ns = dict(torch=torch, deepcopy=deepcopy, os=os, tempfile=tempfile,
                  capture_vd5_curriculum_state=Mock(return_value={"version": 1}))
        method = old.runner_cpu.runner_method("save", ns)
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {"b2_z1.assets.vd19_contract": contract}):
            path = str(Path(directory)/"model_777.pt"); method(runner, path)
            saved = torch.load(path, weights_only=False)
        self.assertEqual(saved["training_experiment_name"], contract.EXPERIMENT)
        self.assertEqual(saved["vd19_parent_checkpoint"]["iteration"], 5999)
        contract.validate_checkpoint(saved, runner.env.cfg, migration=False, load_optimizer=True, restore_curriculum=True)
        runner.env.cfg.vd19_refinement_profile["yaw_weight"] = -10.
        self.assertEqual(saved["vd19_refinement_profile"]["yaw_weight"], -.5)

    def test_real_load_keeps_amp_course_resets_adam_only_on_transfer(self):
        for migration in (True, False):
            saved = checkpoint(migration)
            method, ns = old.runner_cpu.load_method(saved)
            runner = old.runner_cpu.fake_runner(contract.EXPERIMENT); runner.env.cfg = config()
            with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {"b2_z1.assets.vd19_contract": contract}):
                path = Path(directory)/"model.pt"; torch.save(saved, path)
                method(runner, str(path), load_optimizer=not migration, restore_curriculum=True, migrate_vd19=migration)
                if migration:
                    self.assertEqual(runner.vd19_parent_checkpoint["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            ns["restore_vd5_curriculum_state"].assert_called_once_with(runner.env, saved["vd5_curriculum_state"])
            runner.alg.policy.load_state_dict.assert_called_once_with(saved["model_state_dict"])
            runner.alg.discriminator.load_state_dict.assert_called_once_with(saved["discriminator_state_dict"])
            self.assertEqual(runner.alg.optimizer.load_state_dict.call_count, int(not migration))
            self.assertEqual(runner.current_learning_iteration, 0 if migration else saved["iter"])

    def test_bad_resume_rejected_before_policy_optimizer_or_curriculum_mutation(self):
        saved = checkpoint(); saved["vd19_refinement_profile"]["yaw_weight"] = -5.
        method, ns = old.runner_cpu.load_method(saved)
        runner = old.runner_cpu.fake_runner(contract.EXPERIMENT); runner.env.cfg = config()
        with patch.dict(sys.modules, {"b2_z1.assets.vd19_contract": contract}), self.assertRaises(ValueError):
            method(runner, "bad.pt", restore_curriculum=True)
        runner.alg.policy.load_state_dict.assert_not_called()
        runner.alg.optimizer.load_state_dict.assert_not_called()
        ns["restore_vd5_curriculum_state"].assert_not_called()

    def test_options_migration_and_same_version_resume(self):
        runner, env = Mock(), Mock()
        old.options.load_training_checkpoint(runner, env, contract.EXPERIMENT, vd19_from="vd14.pt")
        runner.load.assert_called_once_with("vd14.pt", load_optimizer=False, restore_curriculum=True, migrate_vd19=True)
        runner.reset_mock()
        old.options.load_training_checkpoint(runner, env, contract.EXPERIMENT, resume_path="vd19.pt")
        runner.load.assert_called_once_with("vd19.pt", load_optimizer=True, restore_curriculum=True)
        for kwargs in (dict(vd19_from="", resume_path="x"), dict(vd17_from=""), dict(vd15_from="x"), dict(warm_start="x")):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                old.options.load_training_checkpoint(Mock(), Mock(), contract.EXPERIMENT, **kwargs)

    def test_cli_rejects_conflicts_before_isaac_launch(self):
        for extra in (["--resume"], ["--vd15-from="], ["--vd17-from=x"], ["--vd5-warm-start=x"]):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                old.runner_cpu.parse_training_args(["--vd19-from=x", *extra])

    def test_launcher_pins_5999_and_drops_transfer_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            environment = dict(os.environ, VD19_PYTHON="/usr/bin/echo", VD19_CACHE_ROOT=directory)
            for extra in ([], ["--resume", "--load_run", "saved"], ["--vd19-from="]):
                output = subprocess.check_output(["bash", str(ROOT/"scripts/train_vd19.sh"), *extra], env=environment, text=True)
                self.assertEqual("--vd19-from " in output, not extra)
                self.assertIn("Unitree-b2z1-VD19-Velocity", output)
                self.assertIn("--keep-last-checkpoints 0", output)
                self.assertIn("--max_iterations 10000", output)
                if not extra: self.assertIn("vd14_posture_long_20261116/model_5999.pt", output)


class TrackingEvidence(unittest.TestCase):
    def sample(self, time, error=.02, velocity=.2, valid=True):
        return sample_totals(torch.tensor([[velocity, 0., 0.]]), torch.tensor([[.2, 0., 0.]]),
            torch.tensor([error]), torch.tensor([.3]), torch.tensor([valid]), torch.tensor([time]), math.radians(10.))

    def test_startup_short_episodes_and_missing_yaw_are_not_hidden(self):
        values = log_values(self.sample(1., valid=False))
        self.assertEqual(float(values["all_samples_count"]), 1.)
        self.assertNotIn("steady_tcp_error_m", values)
        self.assertNotIn("all_gun_yaw_error_rad", values)
        self.assertEqual(float(values["all_yaw_valid_count"]), 0.)

    def test_actual_sample_weighted_error_and_stationary_fraction(self):
        totals = self.sample(3., error=.08, velocity=0.) + self.sample(3., error=.02)
        values = log_values(totals)
        self.assertAlmostEqual(float(values["steady_tcp_error_m"]), .05, places=6)
        self.assertAlmostEqual(float(values["steady_moving_stationary_fraction"]), .5, places=6)
        self.assertAlmostEqual(float(values["steady_body_vx_mps"]), .1, places=6)

    def test_real_runner_writes_pre_reset_tracking_without_changing_actor(self):
        sample = self.sample(3.)
        class Env(amp.FakeEnv):
            def step(self, actions):
                self._vd19_tracking_sample = sample.clone()
                return super().step(actions)
        cfg = amp.runner_config(); cfg["experiment_name"] = contract.EXPERIMENT
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            runner = amp.AMP_OnPolicyRunner(Env(), cfg, log_dir=directory, device="cpu")
            with patch.object(runner, "save"): runner.learn(1)
            runner.writer.flush()
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            data = EventAccumulator(directory); data.Reload()
            self.assertAlmostEqual(data.Scalars("VD19Tracking/steady_tcp_error_m")[-1].value, .02, places=6)
            self.assertTrue(any(name.startswith("AMPReward/") for name in data.Tags()["scalars"]))


if __name__ == "__main__":
    unittest.main()
