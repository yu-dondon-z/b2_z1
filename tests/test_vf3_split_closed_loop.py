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
from b2_z1.rsl_rl.utils.vf1_transfer import (
    DEFAULT_TRANSFER_FEEDBACK_GAIN,
    remap_ve1_to_vf3_split_state_dict,
)
from b2_z1.tasks.manager_based.b2_z1.mdp.ve1_symmetry import JOINT_NAMES
from b2_z1.tasks.manager_based.b2_z1.mdp.vf1_symmetry import vf1_left_right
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
