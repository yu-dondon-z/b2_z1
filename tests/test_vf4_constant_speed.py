"""CPU unit tests for VF4 constant-speed seam tracking (zero Isaac Sim required)."""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = ROOT / "source/b2_z1/b2_z1"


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

from b2_z1.assets import vf4_contract
from b2_z1.rsl_rl.modules.amp_split_actor_critic import (
    AMP_SplitLegArmActorCritic,
    VF3_ARM_ACTION_INDICES,
    VF3_LEG_ACTION_INDICES,
    VF3_LEG_OBS_INDICES,
)
from b2_z1.rsl_rl.utils.vf1_transfer import remap_vf3_to_vf4_state_dict
from b2_z1.tasks.manager_based.b2_z1.mdp.vf4_symmetry import vf4_left_right
from b2_z1.tasks.manager_based.b2_z1.mdp.vf4_velocity_rewards import (
    vf4_longitudinal_center_penalty,
    vf4_tcp_tan_accel_penalty,
    vf4_tcp_tan_speed_tracking_exp,
)


def _load_training_options():
    spec = importlib.util.spec_from_file_location("training_options", ROOT / "scripts/rsl_rl/training_options.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_vf4_contract_profile_and_onboard_error_model():
    p = vf4_contract.stage_profile("speed_track")
    assert p["series"] == "VF4"
    assert p["stage_key"] == "speed_track"
    assert p["closed_loop_obs"]["policy_dim"] == 77
    assert p["closed_loop_obs"]["critic_dim"] == 117
    assert p["closed_loop_obs"]["speed_obs_slice"] == [74, 77]
    assert p["actor_architecture"]["leg_obs_dim"] == 66
    assert p["actor_architecture"]["arm_obs_dim"] == 77
    assert p["actor_architecture"]["excluded_leg_obs_slices"] == [[3, 11], [74, 77]]
    err = p["onboard_vel_error_model"]
    assert 0.0 < err["base_lpf_alpha"] < 1.0
    assert err["base_slip_scale_range"][0] < 1.0 < err["base_slip_scale_range"][1]
    assert err["camera_stride_range"] == [2, 5]
    assert err["camera_latency_range"] == [2, 6]


def test_vf4_split_actor_zero_leakage_and_lossless_vf3_transfer():
    torch.manual_seed(7)
    vf3_ac = AMP_SplitLegArmActorCritic(
        num_actor_obs=74,
        num_critic_obs=112,
        num_actions=19,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    ).eval()
    vf4_ac = AMP_SplitLegArmActorCritic(
        num_actor_obs=77,
        num_critic_obs=117,
        num_actions=19,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    ).eval()

    remapped = remap_vf3_to_vf4_state_dict(vf3_ac.state_dict())
    vf4_ac.load_state_dict(remapped, strict=True)

    obs74 = torch.randn(10, 74)
    priv38 = torch.randn(10, 38)
    critic112 = torch.cat((obs74, priv38), dim=-1)

    speed_obs = torch.randn(10, 3) * 5.0
    priv_speed = torch.randn(10, 2) * 5.0
    obs77 = torch.cat((obs74, speed_obs), dim=-1)
    critic117 = torch.cat((obs77, priv38, priv_speed), dim=-1)

    with torch.inference_mode():
        a_vf3 = vf3_ac.act_inference(obs74)
        a_vf4 = vf4_ac.act_inference(obs77)
        v_vf3 = vf3_ac.evaluate(critic112)
        v_vf4 = vf4_ac.evaluate(critic117)

    assert torch.allclose(a_vf3, a_vf4, atol=1e-6)
    assert torch.allclose(v_vf3, v_vf4, atol=1e-6)

    # After perturbing arm_mlp speed columns, leg actions must STILL have exact 0.0 leakage!
    with torch.no_grad():
        vf4_ac.actor.arm_mlp[0].weight[:, 74:77].normal_(0.0, 0.5)
    obs77_mod = obs77.clone()
    obs77_mod[:, 3:11] += 3.0
    obs77_mod[:, 74:77] -= 4.0
    with torch.inference_mode():
        y1 = vf4_ac.act_inference(obs77)
        y2 = vf4_ac.act_inference(obs77_mod)
    assert torch.equal(y1[:, list(VF3_LEG_ACTION_INDICES)], y2[:, list(VF3_LEG_ACTION_INDICES)])
    assert (y1[:, list(VF3_ARM_ACTION_INDICES)] - y2[:, list(VF3_ARM_ACTION_INDICES)]).abs().max().item() > 1e-2


def test_vf4_real_vf3_checkpoint_warm_start():
    ckpt_path = ROOT / "releases/vf3_split_track_stop_current/model_750.pt"
    if not ckpt_path.is_file():
        pytest.skip("Archived VF3 TrackStop checkpoint not present")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vf3_ac = AMP_SplitLegArmActorCritic(74, 112, 19, [512, 256, 128], [512, 256, 128], "elu").eval()
    vf3_ac.load_state_dict(ckpt["model_state_dict"], strict=True)

    vf4_ac = AMP_SplitLegArmActorCritic(77, 117, 19, [512, 256, 128], [512, 256, 128], "elu").eval()
    vf4_ac.load_state_dict(remap_vf3_to_vf4_state_dict(ckpt["model_state_dict"]), strict=True)

    obs74 = torch.randn(6, 74)
    obs77 = torch.cat((obs74, torch.randn(6, 3) * 3.0), dim=-1)
    with torch.inference_mode():
        assert torch.allclose(vf3_ac.act_inference(obs74), vf4_ac.act_inference(obs77), atol=1e-6)


def test_vf4_left_right_symmetry_involution_and_even_speed_obs():
    obs = torch.randn(8, 77)
    act = torch.randn(8, 19)
    aug_obs, aug_act = vf4_left_right(obs=obs, actions=act, env=None, obs_type="policy")
    assert aug_obs.shape == (16, 77)
    assert aug_act.shape == (16, 19)
    # All 3 longitudinal speed obs are strictly even under y -> -y.
    assert torch.equal(aug_obs[:8, 74:77], aug_obs[8:, 74:77])
    # Double mirror is exact identity.
    aug_obs2, aug_act2 = vf4_left_right(obs=aug_obs[8:], actions=aug_act[8:], env=None, obs_type="policy")
    assert torch.allclose(aug_obs2[8:], obs, atol=1e-6)
    assert torch.allclose(aug_act2[8:], act, atol=1e-6)


def test_vf4_velocity_rewards_exact_behavior():
    state = {
        "v_tcp_tan_true": torch.tensor([0.20, 0.235, 0.08, 0.0]),
        "v_target": torch.tensor([0.20, 0.20, 0.20, 0.0]),
        "a_tcp_tan_true": torch.tensor([0.0, 1.5, 10.0, 0.0]),
        "tcp_x_b": torch.tensor([-0.95, -0.99, -1.05, -0.85]),
    }
    cmd = SimpleNamespace(compute_true_speed_state=lambda: state)
    robot = SimpleNamespace(
        data=SimpleNamespace(projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * 4))
    )
    env = SimpleNamespace(
        command_manager=SimpleNamespace(get_term=lambda name: cmd),
        scene={"robot": robot},
    )

    r_spd = vf4_tcp_tan_speed_tracking_exp(env, std=0.035, use_stability_gate=True)
    assert torch.isclose(r_spd[0], torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(r_spd[1], torch.exp(torch.tensor(-1.0)), atol=1e-6)
    assert r_spd[2] < 0.01
    assert torch.isclose(r_spd[3], torch.tensor(1.0), atol=1e-6)  # v_target=0 & v=0 -> full reward!

    # Tilt gate suppresses speed credit when chassis tilts beyond deadzone.
    robot.data.projected_gravity_b = torch.tensor([[0.3, 0.0, -0.953939]] * 4)
    r_tilted = vf4_tcp_tan_speed_tracking_exp(env, std=0.035, use_stability_gate=True)
    assert (r_tilted < r_spd).all()

    r_acc = vf4_tcp_tan_accel_penalty(env, scale_mps2=1.5, cost_cap=9.0)
    assert torch.isclose(r_acc[0], torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(r_acc[1], torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(r_acc[2], torch.tensor(9.0), atol=1e-6)  # capped cleanly

    r_ctr = vf4_longitudinal_center_penalty(env, x_center_m=-0.95, deadzone_m=0.04, scale_m=0.06, cost_cap=9.0)
    assert torch.isclose(r_ctr[0], torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(r_ctr[1], torch.tensor(0.0), atol=1e-6)  # edge of +/-4 cm deadzone
    assert torch.isclose(r_ctr[2], torch.tensor(1.0), atol=1e-6)  # 6 cm beyond deadzone
    assert torch.isclose(r_ctr[3], torch.tensor(1.0), atol=1e-6)  # symmetric


def test_vf4_training_options_gating():
    opts = _load_training_options()
    assert vf4_contract.EXPERIMENT in opts.CURRICULUM_EXPERIMENTS
    calls = []

    class DummyRunner:
        current_learning_iteration = 99
        def load(self, path, **kw):
            calls.append((path, kw))

    class DummyEnv:
        def reset(self):
            calls.append(("reset", {}))

    opts.load_training_checkpoint(
        DummyRunner(), DummyEnv(), vf4_contract.EXPERIMENT, vf4_from="/tmp/vf3.pt"
    )
    assert calls[0] == ("/tmp/vf3.pt", {"load_optimizer": False, "restore_curriculum": False})
    assert calls[1][0] == "reset"

    with pytest.raises(ValueError, match="--vf4-from"):
        opts.load_training_checkpoint(
            DummyRunner(), DummyEnv(), "b2_ar5_vf3_split_closed_loop_amp", vf4_from="/tmp/vf3.pt"
        )
