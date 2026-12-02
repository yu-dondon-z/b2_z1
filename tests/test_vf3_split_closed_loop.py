"""CPU unit tests for VF3 decoupled leg(66->12)/arm(74->7) closed-loop control."""
from __future__ import annotations

import io
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = ROOT / "source/b2_z1/b2_z1"
sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))


def _ensure_cpu_b2_z1_packages() -> None:
    """Register lightweight package stubs so pure-PyTorch modules import without Omniverse."""
    pkg_map = {
        "b2_z1": PKG_ROOT,
        "b2_z1.assets": PKG_ROOT / "assets",
        "b2_z1.rsl_rl": PKG_ROOT / "rsl_rl",
        "b2_z1.rsl_rl.modules": PKG_ROOT / "rsl_rl/modules",
        "b2_z1.rsl_rl.utils": PKG_ROOT / "rsl_rl/utils",
        "b2_z1.tasks": PKG_ROOT / "tasks",
        "b2_z1.tasks.manager_based": PKG_ROOT / "tasks/manager_based",
        "b2_z1.tasks.manager_based.b2_z1": PKG_ROOT / "tasks/manager_based/b2_z1",
        "b2_z1.tasks.manager_based.b2_z1.mdp": PKG_ROOT / "tasks/manager_based/b2_z1/mdp",
    }
    for name, directory in pkg_map.items():
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [str(directory)]
            sys.modules[name] = pkg


_ensure_cpu_b2_z1_packages()

from b2_z1.assets import vf1_contract, vf3_contract
from b2_z1.rsl_rl.modules.amp_actor_critic import AMP_ActorCritic
from b2_z1.rsl_rl.modules.amp_split_actor_critic import (
    AMP_SplitLegArmActorCritic,
    SplitLegArmActor,
    VF3_ARM_ACTION_INDICES,
    VF3_LEG_ACTION_INDICES,
    VF3_LEG_OBS_INDICES,
)
from b2_z1.rsl_rl.utils.vd5_curriculum_state import (
    capture_vd5_curriculum_state,
    restore_vd5_curriculum_state,
)
from b2_z1.rsl_rl.utils.vf1_transfer import (
    DEFAULT_TRANSFER_FEEDBACK_GAIN,
    remap_ve1_to_vf3_split_state_dict,
)
from b2_z1.tasks.manager_based.b2_z1.mdp.ve1_symmetry import JOINT_NAMES
from b2_z1.tasks.manager_based.b2_z1.mdp.vf1_symmetry import vf1_left_right
from b2_z1.tasks.manager_based.b2_z1.mdp.vf3_arm_curriculum import (
    VF3ArmLevelTable,
    compute_arm_level_transitions,
    vf3_arm_auto_levels,
)
from b2_z1.tasks.manager_based.b2_z1.mdp.vf3_stop_rewards import (
    low_speed_vel_blend,
    standing_blend,
    vf3_stand_four_feet_contact,
    vf3_stand_leg_joint_vel,
    vf3_stand_leg_posture,
    vf3_stand_zero_vel_exp,
)
from b2_z1.tasks.manager_based.b2_z1.mdp.vf3_stop_schedule import (
    compute_start_stop_speed_scale,
    compute_stop_speed_scale,
)
from training_options import load_training_checkpoint


def test_split_actor_strict_zero_leg_leakage():
    torch.manual_seed(7)
    policy = AMP_SplitLegArmActorCritic(
        74, 112, 19, actor_hidden_dims=[64, 32], critic_hidden_dims=[64, 32]
    ).eval()

    obs_a = torch.randn(8, 74)
    obs_b = obs_a.clone()
    obs_b[:, 3:11] = obs_a[:, 3:11] + torch.randn(8, 8) * 5.0

    act_a = policy.act_inference(obs_a)
    act_b = policy.act_inference(obs_b)
    assert act_a.shape == (8, 19)

    leg_idx = list(VF3_LEG_ACTION_INDICES)
    arm_idx = list(VF3_ARM_ACTION_INDICES)

    # Bit-for-bit identical leg actions under arbitrary ee_line_error perturbations.
    assert torch.equal(act_a[:, leg_idx], act_b[:, leg_idx])
    # Arm actions must respond to ee_line_error.
    assert (act_a[:, arm_idx] - act_b[:, arm_idx]).abs().max().item() > 1e-3

    # Exact autograd Jacobian check: d(leg_actions)/d(obs[:, 3:11]) == 0 identically.
    obs_grad = obs_a[:1].clone().detach().requires_grad_(True)
    out = policy.act_inference(obs_grad)
    for j in leg_idx:
        grad = torch.autograd.grad(out[0, j], obs_grad, retain_graph=True)[0][0]
        assert grad[3:11].abs().max().item() == 0.0
    arm_grad_norm = sum(
        torch.autograd.grad(out[0, j], obs_grad, retain_graph=True)[0][0, 3:11].abs().sum().item()
        for j in arm_idx
    )
    assert arm_grad_norm > 1e-3

    # Single unbatched 1-D vector input works cleanly too.
    act_1d = policy.act_inference(obs_a[0])
    assert act_1d.shape == (19,)
    assert torch.allclose(act_1d, act_a[0], atol=1e-6)


def test_split_actor_torchscript_trace_equivalence():
    torch.manual_seed(11)
    policy = AMP_SplitLegArmActorCritic(
        74, 112, 19, actor_hidden_dims=[64, 32], critic_hidden_dims=[64, 32]
    ).eval()

    traced = torch.jit.trace(policy.actor, torch.zeros(1, 74))
    buf = io.BytesIO()
    torch.jit.save(traced, buf)
    buf.seek(0)
    reloaded = torch.jit.load(buf)

    obs = torch.randn(12, 74)
    with torch.no_grad():
        y_eager = policy.actor(obs)
        y_jit = reloaded(obs)
    assert torch.allclose(y_eager, y_jit, atol=1e-6)

    # Traced policy preserves exact leg invariance to ee_line_error.
    obs_pert = obs.clone()
    obs_pert[:, 3:11] += 7.5
    with torch.no_grad():
        y_jit_pert = reloaded(obs_pert)
    leg_idx = list(VF3_LEG_ACTION_INDICES)
    assert torch.equal(y_jit[:, leg_idx], y_jit_pert[:, leg_idx])


def test_ve1_to_vf3_split_transfer_exact_equivalence_and_zero_leakage():
    torch.manual_seed(19)
    ve1 = AMP_ActorCritic(
        73, 105, 19, actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128]
    ).eval()
    vf3 = AMP_SplitLegArmActorCritic(
        74, 112, 19, actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128]
    ).eval()

    remapped = remap_ve1_to_vf3_split_state_dict(ve1.state_dict())
    vf3.load_state_dict(remapped, strict=True)

    batch = 10
    vel = torch.randn(batch, 3)
    rest = torch.randn(batch, 63)
    e_obs = torch.randn(batch, 3) * 0.5
    t_xy = torch.randn(batch, 2)
    i_obs = torch.randn(batch, 3) * 0.5
    priv_32 = torch.randn(batch, 32)
    priv_line_6 = torch.randn(batch, 6)

    obs_vf3 = torch.cat((vel, e_obs, t_xy, i_obs, rest), dim=-1)
    critic_vf3 = torch.cat((obs_vf3, priv_32, priv_line_6), dim=-1)

    c_nom = torch.tensor(vf1_contract.VE1_NOMINAL_POSE_COMMAND_B).unsqueeze(0).expand(batch, 7)
    obs_ve1_nom = torch.cat((vel, c_nom, rest), dim=-1)

    prop_scale = DEFAULT_TRANSFER_FEEDBACK_GAIN / vf1_contract.LINE_ERROR_OBS_SCALE
    c_shifted = c_nom.clone()
    c_shifted[:, 0:3] = c_shifted[:, 0:3] + e_obs * prop_scale
    obs_ve1_shifted = torch.cat((vel, c_shifted, rest), dim=-1)
    critic_ve1_shifted = torch.cat((obs_ve1_shifted, priv_32), dim=-1)

    leg_idx = list(VF3_LEG_ACTION_INDICES)
    arm_idx = list(VF3_ARM_ACTION_INDICES)

    with torch.no_grad():
        a_vf3 = vf3.act_inference(obs_vf3)
        a_ve1_nom = ve1.act_inference(obs_ve1_nom)
        a_ve1_shifted = ve1.act_inference(obs_ve1_shifted)
        v_vf3 = vf3.evaluate(critic_vf3)
        v_ve1 = ve1.evaluate(critic_ve1_shifted)

    # Legs match VE1 at nominal pose identically (unaffected by e_obs, t_xy, i_obs).
    assert torch.allclose(a_vf3[:, leg_idx], a_ve1_nom[:, leg_idx], atol=1e-5)
    # Arm matches VE1 at damped shifted pose (unaffected by t_xy, i_obs at iter 0).
    assert torch.allclose(a_vf3[:, arm_idx], a_ve1_shifted[:, arm_idx], atol=1e-5)
    # Critic matches VE1 critic at damped shifted pose.
    assert torch.allclose(v_vf3, v_ve1, atol=1e-5)


def test_real_ve1_release_checkpoint_remaps_cleanly_to_vf3():
    ve1_ckpt_path = ROOT / "releases/ve1_track_current/model_4500.pt"
    if not ve1_ckpt_path.is_file():
        pytest.skip("VE1 release checkpoint not present.")
    ckpt = torch.load(ve1_ckpt_path, map_location="cpu", weights_only=False)
    remapped = remap_ve1_to_vf3_split_state_dict(ckpt["model_state_dict"])

    vf3 = AMP_SplitLegArmActorCritic(
        74, 112, 19, actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128]
    ).eval()
    vf3.load_state_dict(remapped, strict=True)

    obs = torch.zeros(4, 74)
    obs[:, 0] = 0.2
    obs[:, 6] = 1.0
    obs[:, 16] = -1.0
    obs_pert = obs.clone()
    obs_pert[:, 3:11] = torch.randn(4, 8) * 2.0

    with torch.no_grad():
        a1 = vf3.act_inference(obs)
        a2 = vf3.act_inference(obs_pert)
    assert torch.isfinite(a1).all()
    assert torch.equal(a1[:, list(VF3_LEG_ACTION_INDICES)], a2[:, list(VF3_LEG_ACTION_INDICES)])
    assert (a1[:, list(VF3_ARM_ACTION_INDICES)] - a2[:, list(VF3_ARM_ACTION_INDICES)]).abs().max().item() > 1e-2


def test_vf3_joint_partition_and_contract_profiles():
    leg_names = [JOINT_NAMES[i] for i in VF3_LEG_ACTION_INDICES]
    arm_names = [JOINT_NAMES[i] for i in VF3_ARM_ACTION_INDICES]
    assert len(leg_names) == 12
    assert len(arm_names) == 7
    assert all(name.startswith(("FL_", "FR_", "RL_", "RR_")) for name in leg_names)
    assert arm_names == [f"joint{i}" for i in range(1, 8)]
    assert len(VF3_LEG_OBS_INDICES) == 66
    assert all(not (3 <= idx < 11) for idx in VF3_LEG_OBS_INDICES)

    for stage_key in vf3_contract.STAGES:
        profile = vf3_contract.stage_profile(stage_key)
        assert profile["series"] == "VF3"
        assert profile["actor_architecture"]["class_name"] == "AMP_SplitLegArmActorCritic"
        assert profile["actor_architecture"]["leg_obs_dim"] == 66
        assert profile["actor_architecture"]["arm_obs_dim"] == 74
        assert profile["actor_architecture"]["excluded_leg_obs_slice"] == [3, 11]
        assert profile["base_vertical_profile"]["weight"] == -3.0
        assert profile["base_vertical_profile"]["lin_vel_z_weight"] == -24.0
        assert profile["base_vertical_profile"]["ang_vel_xy_weight"] == -1.8
        assert profile["base_vertical_profile"]["tilt_weight"] == -4.5
        assert profile["sim2sim_contact_dr"]["terrain_restitution_combine_mode"] == "max"
        assert profile["sim2sim_contact_dr"]["foot_restitution_range"] == [0.0, 0.20]


def test_vf3_symmetry_mirror_loss_backward():
    torch.manual_seed(23)
    policy = AMP_SplitLegArmActorCritic(
        74, 112, 19, actor_hidden_dims=[64, 32], critic_hidden_dims=[64, 32]
    )
    obs = torch.randn(6, 74)
    aug_obs, _ = vf1_left_right(obs=obs, actions=None, env=None, obs_type="policy")
    pred = policy.act_inference(aug_obs)
    _, aug_target = vf1_left_right(obs=None, actions=pred[:6].detach(), env=None, obs_type="policy")
    leg_idx = list(VF3_LEG_ACTION_INDICES)
    mirror_loss = torch.nn.functional.mse_loss(pred[6:, leg_idx], aug_target[6:, leg_idx])
    mirror_loss.backward()
    # Mirror loss on leg indices backprops ONLY to leg_mlp, never to arm_mlp!
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in policy.actor.leg_mlp.parameters())
    assert all(p.grad is None or p.grad.abs().sum().item() == 0.0 for p in policy.actor.arm_mlp.parameters())


def test_vf3_training_options_checkpoint_modes():
    class FakeRunner:
        def __init__(self):
            self.calls = []
            self.current_learning_iteration = 999

        def load(self, path, **kwargs):
            self.calls.append((path, kwargs))

    class FakeEnv:
        def __init__(self):
            self.resets = 0

        def reset(self):
            self.resets += 1

    exp = vf3_contract.EXPERIMENT

    # Fresh start
    r, e = FakeRunner(), FakeEnv()
    load_training_checkpoint(r, e, exp)
    assert r.calls == [] and e.resets == 0

    # Transfer via --vf3-from
    r, e = FakeRunner(), FakeEnv()
    load_training_checkpoint(r, e, exp, vf3_from="ve1.pt")
    assert r.calls == [("ve1.pt", {"load_optimizer": False, "restore_curriculum": False})]
    assert r.current_learning_iteration == 0 and e.resets == 1

    # Resume
    r, e = FakeRunner(), FakeEnv()
    load_training_checkpoint(r, e, exp, resume_path="vf3.pt")
    assert r.calls == [("vf3.pt", {"load_optimizer": True, "restore_curriculum": True})]
    assert e.resets == 1

    # Invalid combinations rejected
    with pytest.raises(ValueError):
        load_training_checkpoint(FakeRunner(), FakeEnv(), exp, resume_path="a.pt", vf3_from="b.pt")
    with pytest.raises(ValueError):
        load_training_checkpoint(FakeRunner(), FakeEnv(), exp, vf1_from="a.pt")
    with pytest.raises(ValueError):
        load_training_checkpoint(FakeRunner(), FakeEnv(), vf1_contract.EXPERIMENT, vf3_from="a.pt")


def test_vf3_arm_auto_contract_and_level_table():
    profile = vf3_contract.stage_profile("arm_auto")
    auto_cfg = profile["arm_auto_curriculum"]
    assert auto_cfg["enabled"] is True
    assert tuple(auto_cfg["level_keys"]) == vf3_contract.ARM_AUTO_LEVEL_KEYS
    assert len(auto_cfg["levels"]) == 5

    # Every level keeps physical welding-rod clearance >= 5 mm.
    for spec in auto_cfg["levels"]:
        assert spec["hold_clearance_range_m"][0] >= 0.005
        assert spec["seam_clearance_range_m"][0] >= 0.005

    table = VF3ArmLevelTable(auto_cfg["levels"], device="cpu")
    assert table.num_levels == 5
    assert table.max_fifo_len == 3
    assert torch.allclose(table.move_prob, torch.tensor([0.25, 0.25, 0.25, 0.50, 0.75]))
    assert torch.allclose(table.lat_amp_lo, torch.tensor([0.005, 0.010, 0.020, 0.020, 0.020]))
    assert torch.allclose(table.lat_amp_hi, torch.tensor([0.015, 0.030, 0.060, 0.060, 0.060]))
    assert torch.allclose(table.bias_x_max, torch.tensor([0.015, 0.025, 0.035, 0.035, 0.035]))
    assert torch.allclose(table.bias_y_max, torch.tensor([0.015, 0.030, 0.050, 0.050, 0.050]))
    assert torch.equal(table.sensor_stride, torch.tensor([1, 1, 2, 2, 2], dtype=torch.long))
    assert torch.equal(table.lat_min, torch.tensor([0, 0, 0, 0, 0], dtype=torch.long))
    assert torch.equal(table.lat_max, torch.tensor([0, 1, 2, 2, 2], dtype=torch.long))
    assert torch.allclose(table.pos_noise_std, torch.tensor([0.001, 0.002, 0.003, 0.003, 0.003]))
    assert torch.allclose(table.tan_noise_std, torch.tensor([0.01, 0.015, 0.02, 0.02, 0.02]))
    assert torch.allclose(table.dropout_prob, torch.tensor([0.0, 0.0, 0.02, 0.02, 0.02]))


def test_vf3_arm_auto_level_transitions():
    # 10 envs covering:
    # 0: initial reset (ep_steps=0) -> unchanged
    # 1: clean timeout passing all gates at lv 0 -> 1
    # 2: clean timeout passing all gates at lv 4 -> clamped at 4
    # 3: clean timeout failing lateral gate (12.5 mm) -> unchanged (2)
    # 4: clean timeout failing Z gate (15.5 mm) -> unchanged (2)
    # 5: clean timeout failing inclination gate (0.09 rad) -> unchanged (2)
    # 6: clean timeout with tool contact -> unchanged (2)
    # 7: clean timeout with too few steady samples (49 < 50) -> unchanged (2)
    # 8: early termination at lv 3 -> demotes to 2
    # 9: early termination at lv 0 -> clamped at 0
    levels = torch.tensor([2, 0, 4, 2, 2, 2, 2, 2, 3, 0], dtype=torch.long)
    ep_steps = torch.tensor([0, 600, 600, 600, 600, 600, 600, 100, 180, 120], dtype=torch.long)
    timed_out = torch.tensor([True, True, True, True, True, True, True, True, False, False])
    terminated = torch.tensor([False, False, False, False, False, False, False, False, True, True])
    steady_count = torch.tensor([200, 400, 400, 400, 400, 400, 400, 49, 100, 50], dtype=torch.long)
    mean_lat = torch.tensor([0.003, 0.008, 0.009, 0.0125, 0.008, 0.008, 0.008, 0.005, 0.005, 0.005])
    mean_z = torch.tensor([0.004, 0.009, 0.010, 0.009, 0.0155, 0.009, 0.009, 0.005, 0.005, 0.005])
    mean_incl = torch.tensor([0.02, 0.04, 0.05, 0.04, 0.04, 0.09, 0.04, 0.04, 0.04, 0.04])
    tool_hit = torch.tensor([False, False, False, False, False, False, True, False, False, False])

    new_lv, promoted, demoted = compute_arm_level_transitions(
        levels,
        num_levels=5,
        ep_steps=ep_steps,
        timed_out=timed_out,
        terminated=terminated,
        steady_count=steady_count,
        mean_lat_m=mean_lat,
        mean_z_m=mean_z,
        mean_incl_rad=mean_incl,
        tool_contact_any=tool_hit,
    )
    assert torch.equal(new_lv, torch.tensor([2, 1, 4, 2, 2, 2, 2, 2, 2, 0], dtype=torch.long))
    assert torch.equal(promoted, torch.tensor([False, True, False, False, False, False, False, False, False, False]))
    assert torch.equal(demoted, torch.tensor([False, False, False, False, False, False, False, False, True, False]))

    # With downgrade_on_early_termination=False, early terminations stay unchanged.
    new_lv_nodown, _, demoted_nodown = compute_arm_level_transitions(
        levels,
        num_levels=5,
        ep_steps=ep_steps,
        timed_out=timed_out,
        terminated=terminated,
        steady_count=steady_count,
        mean_lat_m=mean_lat,
        mean_z_m=mean_z,
        mean_incl_rad=mean_incl,
        tool_contact_any=tool_hit,
        downgrade_on_early_termination=False,
    )
    assert int(new_lv_nodown[8].item()) == 3
    assert not demoted_nodown.any()


def test_vf3_arm_auto_curriculum_term_and_checkpoint_roundtrip():
    profile = vf3_contract.stage_profile("arm_auto")
    table = VF3ArmLevelTable(profile["arm_auto_curriculum"]["levels"], device="cpu")

    class FakeBaseCmd:
        def __init__(self, n: int):
            self.arm_level_table = table
            self.arm_curriculum_levels = torch.zeros(n, dtype=torch.long)
            self.cfg = types.SimpleNamespace(
                vd5_startup_duration_s=0.0,
                trajectory_curve_offset_scale=0.0,
                limit_trajectory_curve_offset_scale=1.0,
            )
            self._last_curve_curriculum_step = 0

    class FakeEECmd:
        def __init__(self, n: int):
            self._auto_steady_count = torch.zeros(n, dtype=torch.long)
            self._auto_lat_sum = torch.zeros(n, dtype=torch.float32)
            self._auto_z_sum = torch.zeros(n, dtype=torch.float32)
            self._auto_incl_sum = torch.zeros(n, dtype=torch.float32)
            self._auto_tool_hit = torch.zeros(n, dtype=torch.bool)
            self._vd5_ground_blend = 1.0
            self._vd5_last_ground_curriculum_step = 0
            self._last_pos_curriculum_step = 0
            axis_ranges = {k: [-1.0, 1.0] for k in ("pos_x", "pos_y", "pos_z", "roll", "pitch", "yaw")}
            self.cfg = types.SimpleNamespace(
                vd5_startup_duration_s=0.0,
                vd5_ground_transition_steps=0,
                vd5_seam_trailing_distance=0.55,
                ranges=types.SimpleNamespace(**axis_ranges),
                limit_ranges=types.SimpleNamespace(**axis_ranges),
            )

        def reset_auto_accumulators(self, ids: torch.Tensor) -> None:
            self._auto_steady_count[ids] = 0
            self._auto_lat_sum[ids] = 0.0
            self._auto_z_sum[ids] = 0.0
            self._auto_incl_sum[ids] = 0.0
            self._auto_tool_hit[ids] = False

    def _make_env(n: int):
        base_cmd = FakeBaseCmd(n)
        ee_cmd = FakeEECmd(n)
        terms = {"base_velocity": base_cmd, "ee_target": ee_cmd}

        class FakeCmdMgr:
            def get_term(self, name):
                return terms[name]

        env = types.SimpleNamespace(
            num_envs=n,
            device=torch.device("cpu"),
            common_step_counter=100,
            episode_length_buf=torch.zeros(n, dtype=torch.long),
            termination_manager=types.SimpleNamespace(
                time_outs=torch.zeros(n, dtype=torch.bool),
                terminated=torch.zeros(n, dtype=torch.bool),
            ),
            command_manager=FakeCmdMgr(),
            reward_manager=types.SimpleNamespace(_term_cfgs=[]),
            cfg=types.SimpleNamespace(),
        )
        env.unwrapped = env
        return env, base_cmd, ee_cmd

    env, base_cmd, ee_cmd = _make_env(4)
    base_cmd.arm_curriculum_levels[:] = torch.tensor([0, 3, 4, 1], dtype=torch.long)
    env.episode_length_buf[:] = torch.tensor([600, 150, 600, 200], dtype=torch.long)
    env.termination_manager.time_outs[:] = torch.tensor([True, False, True, False])
    env.termination_manager.terminated[:] = torch.tensor([False, True, False, False])

    # Env 0: clean pass (0 -> 1); Env 1: early termination (3 -> 2); Env 2: clean pass at max (4 -> 4);
    # Env 3: NOT in reset env_ids -> stays at 1 and keeps its accumulators untouched!
    ee_cmd._auto_steady_count[:] = torch.tensor([400, 100, 400, 80], dtype=torch.long)
    ee_cmd._auto_lat_sum[:] = torch.tensor([400 * 0.006, 100 * 0.005, 400 * 0.007, 80 * 0.005])
    ee_cmd._auto_z_sum[:] = torch.tensor([400 * 0.008, 100 * 0.005, 400 * 0.008, 80 * 0.005])
    ee_cmd._auto_incl_sum[:] = torch.tensor([400 * 0.03, 100 * 0.03, 400 * 0.03, 80 * 0.03])

    metrics = vf3_arm_auto_levels(env, torch.tensor([0, 1, 2], dtype=torch.long))
    assert torch.equal(base_cmd.arm_curriculum_levels, torch.tensor([1, 2, 4, 1], dtype=torch.long))
    assert metrics["mean_level"] == pytest.approx(2.0)
    assert metrics["min_level"] == pytest.approx(1.0)
    assert metrics["max_level"] == pytest.approx(4.0)
    assert metrics["max_level_frac"] == pytest.approx(0.25)
    # Reset envs cleared; untouched env 3 preserved.
    assert torch.equal(ee_cmd._auto_steady_count, torch.tensor([0, 0, 0, 80], dtype=torch.long))

    # Checkpoint capture & restore round-trip (same num_envs and resized num_envs).
    saved = capture_vd5_curriculum_state(env)
    assert saved["vf3_arm_curriculum_levels"] == [1, 2, 4, 1]

    env_same, base_same, _ = _make_env(4)
    restore_vd5_curriculum_state(env_same, saved)
    assert torch.equal(base_same.arm_curriculum_levels, torch.tensor([1, 2, 4, 1], dtype=torch.long))

    env_more, base_more, _ = _make_env(6)
    restore_vd5_curriculum_state(env_more, saved)
    assert torch.equal(base_more.arm_curriculum_levels, torch.tensor([1, 2, 4, 1, 1, 2], dtype=torch.long))

    env_less, base_less, _ = _make_env(2)
    restore_vd5_curriculum_state(env_less, saved)
    assert torch.equal(base_less.arm_curriculum_levels, torch.tensor([1, 2], dtype=torch.long))


def test_vf3_track_stop_contract_and_schedule():
    profile = vf3_contract.stage_profile("track_stop")
    assert profile["stage_key"] == "track_stop"
    assert profile["stage"] == "track"
    assert profile["standing_env_fraction"] == pytest.approx(0.15)
    assert profile["reference_state_initialization_prob"] == pytest.approx(0.25)
    assert profile["track_stop_schedule"]["start_hold_prob"] == pytest.approx(0.50)
    assert profile["track_stop_schedule"]["stop_cycle_prob"] == pytest.approx(0.50)
    assert profile["track_stop_rewards"]["stand_zero_vel_weight"] == pytest.approx(4.5)
    assert profile["track_stop_rewards"]["stand_zero_vel_zero_lin_speed"] == pytest.approx(0.16)
    assert profile["track_stop_rewards"]["stand_four_feet_weight"] == pytest.approx(4.0)
    assert profile["track_stop_rewards"]["stand_leg_vel_weight"] == pytest.approx(-1.2)

    # Full unified timeline:
    # pre-start hold [0.0, 0.5], quintic ramp [0.5, 2.5], cruise [2.5, 8.0],
    # decel [8.0, 9.0], hold [9.0, 14.0], accel [14.0, 15.0], cruise [15.0, 20.0].
    times = torch.tensor([0.0, 0.5, 1.5, 2.5, 5.0, 8.0, 8.5, 9.0, 11.5, 14.0, 14.5, 15.0, 20.0])
    s_hold = torch.full_like(times, 0.5)
    s_ramp = torch.full_like(times, 2.0)
    has_cycle = torch.ones_like(times, dtype=torch.bool)
    d_start = torch.full_like(times, 8.0)
    d_dur = torch.full_like(times, 1.0)
    h_dur = torch.full_like(times, 5.0)
    a_dur = torch.full_like(times, 1.0)

    scales = compute_start_stop_speed_scale(times, s_hold, s_ramp, has_cycle, d_start, d_dur, h_dur, a_dur)
    assert scales[0].item() == pytest.approx(0.0)
    assert scales[1].item() == pytest.approx(0.0)
    assert scales[2].item() == pytest.approx(0.5)
    assert scales[3].item() == pytest.approx(1.0)
    assert scales[4].item() == pytest.approx(1.0)
    assert scales[5].item() == pytest.approx(1.0)
    assert scales[6].item() == pytest.approx(0.5)
    assert scales[7].item() == pytest.approx(0.0)
    assert scales[8].item() == pytest.approx(0.0)
    assert scales[9].item() == pytest.approx(0.0)
    assert scales[10].item() == pytest.approx(0.5)
    assert scales[11].item() == pytest.approx(1.0)
    assert scales[12].item() == pytest.approx(1.0)

    # Disabled mid-episode cycle stays strictly 1.0 in stop envelope.
    scales_off = compute_stop_speed_scale(times, torch.zeros_like(has_cycle), d_start, d_dur, h_dur, a_dur)
    assert torch.equal(scales_off, torch.ones_like(times))


def test_vf3_track_stop_rewards_strict_moving_zero_and_standing_behavior():
    # 6 envs:
    # 0: normal cruise (vx=0.20, wz=0.0) -> ALL 4 standing/low-speed rewards MUST be 0.0
    # 1: turning fast in place (vx=0.0, wz=0.26 >= 0.25) -> ALL 4 rewards MUST be 0.0
    # 2: low-speed startup/decel transition (vx=0.105, exact midpoint of [0.05, 0.16])
    #    -> standing_blend == 0.0 (no 4-foot conflict!), low_speed_vel_blend == 0.5
    # 3: slow ramp (vx=0.035) -> standing_blend == 0.5, low_speed_vel_blend == 1.0
    # 4: full stop, perfect 4-foot symmetric still stand
    # 5: full stop, still trotting forward (vx=0.20, 2 feet up, high leg_qd, split stride)
    cmds = torch.tensor([
        [0.20, 0.0, 0.0],
        [0.00, 0.0, 0.26],
        [0.105, 0.0, 0.0],
        [0.035, 0.0, 0.0],
        [0.00, 0.0, 0.0],
        [0.00, 0.0, 0.0],
    ])
    lin_vel = torch.tensor([
        [0.20, 0.0, 0.0],
        [0.00, 0.0, 0.0],
        [0.105, 0.0, 0.0],
        [0.035, 0.0, 0.0],
        [0.00, 0.0, 0.0],
        [0.20, 0.0, 0.0],
    ])
    ang_vel = torch.zeros(6, 3)
    q_def = torch.tensor([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5]).unsqueeze(0).expand(6, 12)
    q_pos = q_def.clone()
    q_pos[5, 1] = 1.2
    q_pos[5, 4] = 0.4
    q_pos[5, 0] = 0.2
    q_pos[5, 3] = 0.2
    q_vel = torch.zeros(6, 12)
    q_vel[5] = 2.0

    forces = torch.zeros(6, 4, 3)
    forces[:5, :, 2] = 200.0
    forces[5, 0, 2] = 200.0
    forces[5, 3, 2] = 200.0

    robot = types.SimpleNamespace(
        data=types.SimpleNamespace(
            root_lin_vel_b=lin_vel,
            root_ang_vel_b=ang_vel,
            joint_pos=q_pos,
            default_joint_pos=q_def,
            joint_vel=q_vel,
        )
    )
    sensor = types.SimpleNamespace(data=types.SimpleNamespace(net_forces_w=forces))

    class FakeScene(dict):
        def __init__(self, items, sensors):
            super().__init__(items)
            self.sensors = sensors

    env = types.SimpleNamespace(
        command_manager=types.SimpleNamespace(get_command=lambda name: cmds),
        scene=FakeScene({"robot": robot}, {"contact_forces": sensor}),
    )
    asset_cfg = types.SimpleNamespace(name="robot", joint_ids=list(range(12)))
    sensor_cfg = types.SimpleNamespace(name="contact_forces", body_ids=[0, 1, 2, 3])

    blend = standing_blend(env)
    low_blend = low_speed_vel_blend(env)
    assert blend.tolist() == pytest.approx([0.0, 0.0, 0.0, 0.5, 1.0, 1.0])
    assert low_blend.tolist() == pytest.approx([0.0, 0.0, 0.5, 1.0, 1.0, 1.0])

    r_vel = vf3_stand_zero_vel_exp(env, asset_cfg, std=0.04)
    r_feet = vf3_stand_four_feet_contact(env, sensor_cfg, contact_threshold_n=20.0)
    r_qd = vf3_stand_leg_joint_vel(env, asset_cfg, cost_cap=25.0)
    r_pose = vf3_stand_leg_posture(env, asset_cfg, symmetry_weight=1.0, cost_cap=4.0)

    # Envs 0 & 1 (normal 0.20 m/s cruise / fast turn): strictly 0 across all 4 terms.
    for term in (r_vel, r_feet, r_qd, r_pose):
        assert term[0].item() == 0.0
        assert term[1].item() == 0.0

    # Env 2 (low-speed startup/decel at 0.105 m/s): 0.5 velocity precision reward, 0.0 stance penalties.
    assert r_vel[2].item() == pytest.approx(0.5)
    assert r_feet[2].item() == 0.0
    assert r_qd[2].item() == 0.0
    assert r_pose[2].item() == 0.0

    # Env 3 (slow ramp at 0.035 m/s): full velocity kernel + 0.5 four-foot blend.
    assert r_vel[3].item() == pytest.approx(1.0)
    assert r_feet[3].item() == pytest.approx(0.5)

    # Env 4 (perfect still 4-foot symmetric stand): max positive rewards, zero penalties.
    assert r_vel[4].item() == pytest.approx(1.0)
    assert r_feet[4].item() == pytest.approx(1.0)
    assert r_qd[4].item() == pytest.approx(0.0)
    assert r_pose[4].item() == pytest.approx(0.0)

    # Env 5 (still trotting at cmd=0): near-zero vel reward, negative air-foot penalty (-0.75), capped leg_qd=25, high posture/sym cost.
    assert r_vel[5].item() < 1e-6
    assert r_feet[5].item() == pytest.approx(-0.75)
    assert r_qd[5].item() == pytest.approx(25.0)
    assert r_pose[5].item() > 1.0
