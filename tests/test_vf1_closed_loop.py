"""CPU unit tests for VF1 closed-loop point-to-line geometry, rewards, symmetry, transfer, and contract."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
import types

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "source/b2_z1/b2_z1/assets"
MDP_DIR = ROOT / "source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp"
CMD_DIR = MDP_DIR / "commands"
UTILS_DIR = ROOT / "source/b2_z1/b2_z1/rsl_rl/utils"
MODULES_DIR = ROOT / "source/b2_z1/b2_z1/rsl_rl/modules"
URDF_PATH = ASSETS_DIR / "b2_z1/b2_ar5_ve1.urdf"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_vf1_geometry():
    pkg = types.ModuleType("_vf1_mdp_pkg")
    pkg.__path__ = [str(MDP_DIR)]
    sys.modules["_vf1_mdp_pkg"] = pkg
    cmd_pkg = types.ModuleType("_vf1_mdp_pkg.commands")
    cmd_pkg.__path__ = [str(CMD_DIR)]
    sys.modules["_vf1_mdp_pkg.commands"] = cmd_pkg
    _load_module("_vf1_mdp_pkg.tcp_frame", MDP_DIR / "tcp_frame.py")
    geom = _load_module("_vf1_mdp_pkg.commands.vf1_line_geometry", CMD_DIR / "vf1_line_geometry.py")
    return geom


def _load_vf1_contract():
    pkg = types.ModuleType("_vf1_assets_pkg")
    pkg.__path__ = [str(ASSETS_DIR)]
    sys.modules["_vf1_assets_pkg"] = pkg
    _load_module("_vf1_assets_pkg.vd12_contract", ASSETS_DIR / "vd12_contract.py")
    _load_module("_vf1_assets_pkg.ve1_contract", ASSETS_DIR / "ve1_contract.py")
    return _load_module("_vf1_assets_pkg.vf1_contract", ASSETS_DIR / "vf1_contract.py")


def test_vf1_point_to_line_orthogonality_sign_and_extrapolation():
    geom = _load_vf1_geometry()

    # Batch 0: straight line along +X (y=0), query to the RIGHT (y=-0.03) -> seam is LEFT (+0.03)
    # Batch 1: straight line along +X (y=0), query behind start (x=-0.95, y=+0.04) -> seam is RIGHT (-0.04)
    # Batch 2: diagonal 45 deg line, query offset perpendicular to the right by 0.05 m -> +0.05
    s = torch.linspace(0.0, 5.0, 51)
    p0 = torch.stack((s, torch.zeros_like(s), torch.zeros_like(s)), dim=-1)
    p1 = p0.clone()
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    p2 = torch.stack((s * inv_sqrt2, s * inv_sqrt2, torch.zeros_like(s)), dim=-1)
    points_w = torch.stack((p0, p1, p2), dim=0)

    base_xy = torch.tensor([[2.0, 0.0], [0.0, 0.0], [2.0 * inv_sqrt2, 2.0 * inv_sqrt2]])
    # Right normal of (inv_sqrt2, inv_sqrt2) is (+inv_sqrt2, -inv_sqrt2).
    q2_on_line = torch.tensor([1.0 * inv_sqrt2, 1.0 * inv_sqrt2])
    q2 = q2_on_line + 0.05 * torch.tensor([inv_sqrt2, -inv_sqrt2])
    query_xy = torch.stack((torch.tensor([1.05, -0.03]), torch.tensor([-0.95, 0.04]), q2), dim=0)

    closest, tangent, d_lat, perp = geom.project_point_to_local_polyline_xy(points_w, query_xy, base_xy)

    assert torch.allclose(d_lat, torch.tensor([0.03, -0.04, 0.05]), atol=1e-5)
    # Strict orthogonality: perp · tangent == 0
    dot = (perp * tangent).sum(dim=-1)
    assert torch.allclose(dot, torch.zeros(3), atol=1e-6)
    # Magnitude matches |d_lat| and closest = query + perp
    assert torch.allclose(torch.linalg.vector_norm(perp, dim=-1), d_lat.abs(), atol=1e-6)
    assert torch.allclose(closest, query_xy + perp, atol=1e-6)
    # Backward extrapolation on batch 1 lands at x=-0.95, y=0.0
    assert torch.allclose(closest[1], torch.tensor([-0.95, 0.0]), atol=1e-5)


def test_vf1_local_window_prevents_uturn_jump():
    geom = _load_vf1_geometry()

    # Build a tight hairpin/U-turn polyline that loops back within 0.01 m of the outbound leg.
    s1 = torch.linspace(0.0, 4.0, 41)
    leg1 = torch.stack((s1, torch.zeros_like(s1), torch.zeros_like(s1)), dim=-1)
    theta = torch.linspace(-math.pi / 2.0, math.pi / 2.0, 21)[1:]
    arc = torch.stack((4.0 + 0.3 * torch.cos(theta), 0.3 + 0.3 * torch.sin(theta), torch.zeros_like(theta)), dim=-1)
    s2 = torch.linspace(4.0, 0.0, 41)[1:]
    # Return leg passes y = 0.60 m, then dips to y = 0.05 m near x=1.0
    leg2 = torch.stack((s2, torch.full_like(s2, 0.05), torch.zeros_like(s2)), dim=-1)
    pts = torch.cat((leg1, arc, leg2), dim=0).unsqueeze(0)

    # Robot is on outbound leg1 at x=2.0, gun tip at x=1.05, y=0.04 (closer to return leg y=0.05 than outbound y=0.0!)
    base_xy = torch.tensor([[2.0, 0.0]])
    query_xy = torch.tensor([[1.05, 0.04]])
    _, tangent, d_lat, _ = geom.project_point_to_local_polyline_xy(pts, query_xy, base_xy)

    # Local arc-length window must stay on outbound leg1 (tangent ~ +X, d_lat = -0.04), NOT jump to return leg2!
    assert tangent[0, 0] > 0.99
    assert math.isclose(float(d_lat[0].item()), -0.04, abs_tol=1e-4)


def test_vf1_straight_exercise_and_pack_clamping():
    geom = _load_vf1_geometry()

    # Robot rotated 90 deg CCW (heading along +Y, left normal along -X).
    yaw = math.pi / 2.0
    quat = torch.tensor([[math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]])
    base_pos = torch.tensor([[1.0, 2.0, 0.53]])
    lat_offset = torch.tensor([0.05])  # target line shifted 5 cm to robot's left (x = 0.95)
    query_xy = torch.tensor([[0.98, 1.05]])  # 3 cm right of target line -> d_lat = +0.03

    closest, tangent, d_lat, perp = geom.project_point_to_straight_exercise_xy(query_xy, base_pos, quat, lat_offset)
    assert torch.allclose(tangent, torch.tensor([[0.0, 1.0]]), atol=1e-6)
    assert math.isclose(float(d_lat[0].item()), 0.03, abs_tol=1e-6)
    assert torch.allclose(closest, torch.tensor([[0.95, 1.05]]), atol=1e-6)

    # Check radial clamping preserves direction and scales by err_scale=5.0.
    huge_perp = torch.tensor([[0.30, 0.40]])  # norm = 0.50 > 0.15 clamp -> scaled to (0.09, 0.12)
    huge_ez = torch.tensor([-0.60])  # clamped to -0.25
    tan_w = torch.tensor([[0.8, -0.6]])
    identity_q = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    obs_5d, e_clamped_h, e_unclamped_h, t_xy_h = geom.pack_closed_loop_line_obs(
        huge_perp, huge_ez, tan_w, identity_q, lat_clamp_m=0.15, z_clamp_m=0.25, err_scale=5.0
    )
    assert obs_5d.shape == (1, 5)
    assert torch.allclose(e_clamped_h[0], torch.tensor([0.09, 0.12, -0.25]), atol=1e-6)
    assert torch.allclose(obs_5d[0, :3], torch.tensor([0.09 * 5.0, 0.12 * 5.0, -0.25 * 5.0]), atol=1e-5)
    assert torch.allclose(obs_5d[0, 3:5], tan_w[0], atol=1e-5)
    assert torch.allclose(e_unclamped_h[0], torch.tensor([0.30, 0.40, -0.60]), atol=1e-6)
    assert math.isclose(float(torch.linalg.vector_norm(t_xy_h[0]).item()), 1.0, abs_tol=1e-6)


def _quat_from_rpy_wxyz(roll: float, pitch: float, yaw: float) -> torch.Tensor:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return torch.tensor([[
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]])


def test_vf1_frame_h_pitch_roll_invariance():
    geom = _load_vf1_geometry()

    yaw = math.radians(40.0)
    q_pure_yaw = _quat_from_rpy_wxyz(0.0, 0.0, yaw)
    q_tilted = _quat_from_rpy_wxyz(math.radians(-12.0), math.radians(15.0), yaw)

    q_extracted = geom.yaw_only_quat_wxyz(q_tilted)
    assert torch.allclose(q_extracted[:, 1:3], torch.zeros(1, 2), atol=1e-7)
    # Quaternion sign-invariant equivalence
    dot = (q_extracted * q_pure_yaw).sum(dim=-1).abs()
    assert torch.allclose(dot, torch.ones(1), atol=1e-6)

    perp_w = torch.tensor([[0.04, -0.06]])
    ez_w = torch.tensor([-0.035])
    tan_w = torch.tensor([[math.cos(0.3), math.sin(0.3)]])

    obs_yaw, ec_yaw, eu_yaw, t_yaw = geom.pack_closed_loop_line_obs(perp_w, ez_w, tan_w, q_pure_yaw)
    obs_tilt, ec_tilt, eu_tilt, t_tilt = geom.pack_closed_loop_line_obs(perp_w, ez_w, tan_w, q_tilted)

    # Frame H must completely reject base pitch and roll cross-coupling.
    assert torch.allclose(obs_tilt, obs_yaw, atol=1e-6)
    assert torch.allclose(ec_tilt, ec_yaw, atol=1e-6)
    assert torch.allclose(eu_tilt, eu_yaw, atol=1e-6)
    assert torch.allclose(t_tilt, t_yaw, atol=1e-6)
    # Vertical clearance error stays strictly in Z without leaking into XY.
    assert math.isclose(float(eu_tilt[0, 2].item()), float(ez_w[0].item()), abs_tol=1e-6)
    assert math.isclose(
        float(torch.linalg.vector_norm(eu_tilt[0, :2]).item()),
        float(torch.linalg.vector_norm(perp_w[0]).item()),
        abs_tol=1e-6,
    )


def test_vf1_leaky_integral_decay_clamp_and_reset():
    geom = _load_vf1_geometry()

    dt = 0.02
    decay = 0.98
    clamp_ms = 0.08
    # Batch 0: moderate constant error 0.05 m -> analytic steady-state = dt*e/(1-decay) = 0.05 m*s (< clamp)
    # Batch 1: huge constant error 0.15 m -> analytic steady-state 0.15 m*s -> saturates at +0.08 m*s
    err = torch.tensor([[0.0, 0.05, 0.0], [0.0, 0.15, -0.15]])
    integ = torch.zeros(2, 3)

    integ = geom.update_leaky_integral(integ, err, dt, decay=decay, clamp_ms=clamp_ms)
    assert torch.allclose(integ[0], torch.tensor([0.0, 0.001, 0.0]), atol=1e-7)
    integ = geom.update_leaky_integral(integ, err, dt, decay=decay, clamp_ms=clamp_ms)
    assert torch.allclose(integ[0], torch.tensor([0.0, 0.00198, 0.0]), atol=1e-7)

    for _ in range(500):
        integ = geom.update_leaky_integral(integ, err, dt, decay=decay, clamp_ms=clamp_ms)
    assert math.isclose(float(integ[0, 1].item()), 0.05, abs_tol=1e-4)
    assert math.isclose(float(integ[1, 1].item()), clamp_ms, abs_tol=1e-6)
    assert math.isclose(float(integ[1, 2].item()), -clamp_ms, abs_tol=1e-6)

    # Zero error leaks away exponentially without windup memory.
    before = integ[0, 1].item()
    for _ in range(50):
        integ = geom.update_leaky_integral(integ, torch.zeros_like(err), dt, decay=decay, clamp_ms=clamp_ms)
    assert math.isclose(float(integ[0, 1].item()), before * (decay ** 50), rel_tol=1e-5)

    # Reset mask zeroes only resetting environments.
    integ = geom.update_leaky_integral(
        integ, err, dt, decay=decay, clamp_ms=clamp_ms, reset_mask=torch.tensor([True, False])
    )
    assert torch.allclose(integ[0], torch.zeros(3), atol=1e-7)
    assert integ[1, 1].item() > 0.02


def test_vf1_markerless_rear_fov_local_line_fit_under_occlusion():
    geom = _load_vf1_geometry()

    # Seam in base frame runs at angle theta = 15 deg through (-0.95, 0.03).
    theta = math.radians(15.0)
    t_true = torch.tensor([math.cos(theta), math.sin(theta)])
    l_true = torch.tensor([-math.sin(theta), math.cos(theta)])
    anchor = torch.tensor([-0.95, 0.03])
    s = torch.linspace(-0.70, 0.40, 56)
    xy = anchor[None, :] + s[:, None] * t_true[None, :]
    pts_b = torch.cat((xy, torch.full((len(s), 1), -0.53)), dim=-1).unsqueeze(0)

    # Simulate gun tube occluding the seam right under the tip (|s| < 0.12 m invisible).
    seen = (s.abs() >= 0.12).unsqueeze(0)
    # Tip offset 0.025 m to the right of the seam -> signed_lat_err should be +0.025 m.
    query_xy = (anchor - 0.025 * l_true).unsqueeze(0)

    closest, tangent, d_lat, valid = geom.fit_local_line_from_visible_points(pts_b, seen, query_xy)
    assert bool(valid[0].item())
    assert torch.allclose(tangent[0], t_true, atol=1e-4)
    assert math.isclose(float(d_lat[0].item()), 0.025, abs_tol=1e-4)
    assert torch.allclose(closest[0], anchor, atol=1e-4)

    # Degenerate (< 3 visible points) safely returns valid=False without NaN.
    seen_bad = torch.zeros_like(seen)
    seen_bad[0, 10:12] = True
    c_bad, t_bad, d_bad, v_bad = geom.fit_local_line_from_visible_points(pts_b, seen_bad, query_xy)
    assert not bool(v_bad[0].item())
    assert torch.isfinite(c_bad).all() and torch.isfinite(t_bad).all() and torch.isfinite(d_bad).all()


def test_vf1_symmetry_74d_involution_and_signs():
    pkg = types.ModuleType("_vf1_sym_pkg")
    pkg.__path__ = [str(MDP_DIR)]
    sys.modules["_vf1_sym_pkg"] = pkg
    _load_module("_vf1_sym_pkg.tcp_frame", MDP_DIR / "tcp_frame.py")
    _load_module("_vf1_sym_pkg.ve1_symmetry", MDP_DIR / "ve1_symmetry.py")
    sym = _load_module("_vf1_sym_pkg.vf1_symmetry", MDP_DIR / "vf1_symmetry.py")

    torch.manual_seed(7)
    obs = torch.randn(4, 74)
    act = torch.randn(4, 19)
    aug_obs, aug_act = sym.vf1_left_right(obs=obs, actions=act, env=None, obs_type="policy")
    assert aug_obs.shape == (8, 74)
    assert aug_act.shape == (8, 19)

    mirrored_obs = aug_obs[4:]
    # Check 8D ee_line_error reflection: [ex, -ey, ez, tx, -ty, Ix, -Iy, Iz]
    expected_line = obs[:, 3:11] * torch.tensor([1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
    assert torch.allclose(mirrored_obs[:, 3:11], expected_line, atol=1e-6)

    # Double reflection is exact identity.
    aug_obs2, aug_act2 = sym.vf1_left_right(obs=mirrored_obs, actions=aug_act[4:], env=None, obs_type="policy")
    assert torch.allclose(aug_obs2[4:], obs, atol=1e-6)
    assert torch.allclose(aug_act2[4:], act, atol=1e-6)

    # Rejects wrong observation dims (VE1 73D and legacy VF1 71D)
    with pytest.raises(ValueError):
        sym.vf1_left_right(obs=torch.randn(2, 73), actions=None, env=None, obs_type="policy")
    with pytest.raises(ValueError):
        sym.vf1_left_right(obs=torch.randn(2, 71), actions=None, env=None, obs_type="policy")


def test_vf1_rewards_decoupled_longitudinal_deadzone_and_stability_gate():
    rew = _load_module("_vf1_rewards_test", MDP_DIR / "vf1_rewards.py")

    class _FakeCmd:
        def __init__(self, lat, ez, tcp_x):
            self.metrics = {}
            self._state = {
                "signed_lat_err": lat,
                "ez_w": ez,
                "tcp_b": torch.stack((tcp_x, torch.zeros_like(tcp_x), torch.full_like(tcp_x, -0.5)), dim=-1),
            }

        def compute_true_line_error(self):
            return self._state

    class _FakeRobot:
        def __init__(self, tilts_rad: list[float]):
            t = torch.tensor(tilts_rad, dtype=torch.float32)
            # projected_gravity_b = [sin(tilt), 0, -cos(tilt)]
            proj_g = torch.stack((torch.sin(t), torch.zeros_like(t), -torch.cos(t)), dim=-1)
            self.data = type("D", (), {"projected_gravity_b": proj_g})()

    class _FakeEnv:
        def __init__(self, cmd, tilts_rad: list[float]):
            self.command_manager = type("CM", (), {"get_term": lambda _s, _n: cmd})()
            self.scene = {"robot": _FakeRobot(tilts_rad)}

    # Env 0: exact lateral, big z err, inside x deadzone (-0.95), tilt=0.00 rad -> gate=1.0
    # Env 1: 25 mm lat err, exact z, boundary x (-1.05), tilt=0.03 rad (<0.04 deadzone) -> gate=1.0
    # Env 2: exact lateral, exact z, outside x deadzone (-1.13 -> cost 1.0), tilt=0.12 rad (excess=0.08) -> gate=exp(-1)
    # Env 3: huge x excursion (-2.0 -> capped 9.0), tilt=0.28 rad (excess=0.24=3*scale) -> gate=exp(-9)
    cmd = _FakeCmd(
        lat=torch.tensor([0.0, 0.025, 0.0, 0.0]),
        ez=torch.tensor([0.10, 0.0, 0.0, 0.0]),
        tcp_x=torch.tensor([-0.95, -1.05, -1.13, -2.0]),
    )
    env = _FakeEnv(cmd, tilts_rad=[0.0, 0.03, 0.12, 0.28])
    r_lat = rew.vf1_lateral_line_tracking_exp(env, std=0.025)
    r_z = rew.vf1_vertical_clearance_tracking_exp(env, std=0.025)
    p_x = rew.vf1_longitudinal_zone_penalty(env, x_min_m=-1.05, x_max_m=-0.85, scale_m=0.08, cost_cap=9.0)

    assert math.isclose(float(r_lat[0].item()), 1.0, abs_tol=1e-6)
    assert math.isclose(float(r_lat[1].item()), math.exp(-1.0), abs_tol=1e-6)
    assert r_z[0] < 0.01 and math.isclose(float(r_z[1].item()), 1.0, abs_tol=1e-6)
    assert math.isclose(float(p_x[0].item()), 0.0, abs_tol=1e-6)
    assert math.isclose(float(p_x[1].item()), 0.0, abs_tol=1e-6)
    assert math.isclose(float(p_x[2].item()), 1.0, abs_tol=1e-5)
    assert math.isclose(float(p_x[3].item()), 9.0, abs_tol=1e-6)

    # Verify base-stability gate priority scaling on fine tracking terms.
    gate = rew.vf1_base_stability_gate(env, deadzone_rad=0.04, scale_rad=0.08)
    assert math.isclose(float(gate[0].item()), 1.0, abs_tol=1e-6)
    assert math.isclose(float(gate[1].item()), 1.0, abs_tol=1e-6)
    assert math.isclose(float(gate[2].item()), math.exp(-1.0), abs_tol=1e-5)
    assert math.isclose(float(gate[3].item()), math.exp(-9.0), abs_tol=1e-6)

    r_lat_gated = rew.vf1_lateral_line_tracking_exp(
        env, std=0.025, use_stability_gate=True, gate_deadzone_rad=0.04, gate_scale_rad=0.08
    )
    r_z_gated = rew.vf1_vertical_clearance_tracking_exp(
        env, std=0.025, use_stability_gate=True, gate_deadzone_rad=0.04, gate_scale_rad=0.08
    )
    assert torch.allclose(r_lat_gated, r_lat * gate, atol=1e-6)
    assert torch.allclose(r_z_gated, r_z * gate, atol=1e-6)
    assert torch.allclose(cmd.metrics["vf1_base_stability_gate"], gate, atol=1e-6)


def test_vf1_contract_stages_and_floor_safety():
    vf1_c = _load_vf1_contract()
    for key in vf1_c.STAGES:
        p = vf1_c.stage_profile(key)
        assert p["series"] == "VF1"
        assert p["stage_key"] == key
        assert math.isclose(sum(p["probabilities"]), 1.0, abs_tol=1e-9)
        obs = p["closed_loop_obs"]
        assert obs["frame"] == "gravity_aligned_yaw_only_H"
        assert obs["policy_dim"] == 74
        assert obs["critic_dim"] == 112
        assert obs["line_error_dim"] == 8
        assert math.isclose(obs["integral_decay"], 0.98, abs_tol=1e-9)
        assert math.isclose(obs["integral_clamp_ms"], 0.08, abs_tol=1e-9)
        assert math.isclose(obs["integral_obs_scale"], 10.0, abs_tol=1e-9)
        rew_c = p["closed_loop_rewards"]
        assert math.isclose(rew_c["base_stability_gate_deadzone_rad"], 0.04, abs_tol=1e-9)
        assert math.isclose(rew_c["base_stability_gate_scale_rad"], 0.08, abs_tol=1e-9)
        d = p["closed_loop_disturbance"]
        assert d["hold_clearance_range_m"][0] >= 0.005
        assert d["seam_clearance_range_m"][0] >= 0.005
        assert d["sensor_stride"] >= 1
        assert 0 <= d["latency_steps"][0] <= d["latency_steps"][1]
        assert p["locked_redundant_joints"] == ["joint3", "joint5"]
    gp = vf1_c.geometry_profile(URDF_PATH)
    assert gp["soft_margin_m"] == 0.02


def test_vf1_bias_folded_ve1_transfer_exact_equivalence():
    vf1_c = _load_vf1_contract()
    # Wire b2_z1.assets.vf1_contract for standalone import of vf1_transfer
    sys.modules.setdefault("b2_z1", types.ModuleType("b2_z1"))
    sys.modules.setdefault("b2_z1.assets", types.ModuleType("b2_z1.assets"))
    sys.modules["b2_z1.assets.vf1_contract"] = vf1_c
    transfer = _load_module("_vf1_transfer_test", UTILS_DIR / "vf1_transfer.py")

    torch.manual_seed(123)
    # Build identical 3-layer MLP actor & critic architectures (512-256-128)
    def _mlp(in_dim, out_dim):
        return torch.nn.Sequential(
            torch.nn.Linear(in_dim, 512), torch.nn.ELU(),
            torch.nn.Linear(512, 256), torch.nn.ELU(),
            torch.nn.Linear(256, 128), torch.nn.ELU(),
            torch.nn.Linear(128, out_dim),
        )

    ve1_actor, ve1_critic = _mlp(73, 19), _mlp(105, 1)
    vf1_actor, vf1_critic = _mlp(74, 19), _mlp(112, 1)
    ve1_sd = {f"actor.{k}": v for k, v in ve1_actor.state_dict().items()}
    ve1_sd.update({f"critic.{k}": v for k, v in ve1_critic.state_dict().items()})
    ve1_sd["std"] = torch.full((19,), 0.12)

    remapped = transfer.remap_ve1_to_vf1_state_dict(ve1_sd)
    vf1_actor.load_state_dict({k[6:]: v for k, v in remapped.items() if k.startswith("actor.")})
    vf1_critic.load_state_dict({k[7:]: v for k, v in remapped.items() if k.startswith("critic.")})

    vel = torch.randn(5, 3)
    rest = torch.randn(5, 63)
    priv = torch.randn(5, 32)
    e_perp = torch.randn(5, 3) * 0.05
    t_xy = torch.randn(5, 2)
    integ_obs = torch.randn(5, 3) * 0.5  # arbitrary non-zero integral must not perturb iter-0 warm start
    c_nom = torch.tensor(vf1_c.VE1_NOMINAL_POSE_COMMAND_B).expand(5, 7).clone()
    c_shifted = c_nom.clone()
    c_shifted[:, :3] = c_nom[:, :3] + transfer.DEFAULT_TRANSFER_FEEDBACK_GAIN * e_perp

    ve1_obs = torch.cat((vel, c_shifted, rest), dim=-1)
    vf1_line = torch.cat((e_perp * vf1_c.LINE_ERROR_OBS_SCALE, t_xy, integ_obs), dim=-1)
    vf1_obs = torch.cat((vel, vf1_line, rest), dim=-1)
    assert torch.allclose(vf1_actor(vf1_obs), ve1_actor(ve1_obs), atol=1e-5)

    ve1_cobs = torch.cat((ve1_obs, priv), dim=-1)
    vf1_cobs = torch.cat((vf1_obs, priv, torch.randn(5, 6)), dim=-1)
    assert torch.allclose(vf1_critic(vf1_cobs), ve1_critic(ve1_cobs), atol=1e-5)


def test_vf1_training_options_modes():
    opts = _load_module("_vf1_train_opts_test", ROOT / "scripts/rsl_rl/training_options.py")
    assert "b2_ar5_vf1_closed_loop_amp" in opts.CURRICULUM_EXPERIMENTS

    calls = []

    class _FakeRunner:
        current_learning_iteration = 99

        def load(self, path, **kw):
            calls.append((path, kw))

    class _FakeEnv:
        resets = 0

        def reset(self):
            self.resets += 1

    # 1. --vf1-from resets optimizer, curriculum, and iteration
    r, e = _FakeRunner(), _FakeEnv()
    opts.load_training_checkpoint(r, e, "b2_ar5_vf1_closed_loop_amp", vf1_from="/tmp/model_4500.pt")
    assert calls[-1] == ("/tmp/model_4500.pt", {"load_optimizer": False, "restore_curriculum": False})
    assert r.current_learning_iteration == 0 and e.resets == 1

    # 2. --resume restores optimizer & curriculum
    r, e = _FakeRunner(), _FakeEnv()
    opts.load_training_checkpoint(r, e, "b2_ar5_vf1_closed_loop_amp", resume_path="/tmp/model_250.pt")
    assert calls[-1] == ("/tmp/model_250.pt", {"load_optimizer": True, "restore_curriculum": True})
    assert e.resets == 1

    # 3. Rejects --vf1-from on wrong experiment or combined with --resume
    with pytest.raises(ValueError):
        opts.load_training_checkpoint(r, e, "b2_ar5_ve1_staged_amp", vf1_from="/tmp/x.pt")
    with pytest.raises(ValueError):
        opts.load_training_checkpoint(r, e, "b2_ar5_vf1_closed_loop_amp", resume_path="/tmp/a.pt", vf1_from="/tmp/b.pt")
