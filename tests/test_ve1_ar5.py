"""CPU unit tests for VE1 B2 + ROKAE AR5-5_07R-W4C4A2 asset, symmetry, and contract."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import torch

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "source/b2_z1/b2_z1/assets"
MDP_DIR = ROOT / "source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp"
URDF_PATH = ASSETS_DIR / "b2_z1/b2_ar5_ve1.urdf"
MANIFEST_PATH = ASSETS_DIR / "b2_z1/b2_ar5_ve1.manifest.json"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ve1_urdf_manifest_and_components():
    manifest = json.loads(MANIFEST_PATH.read_text())
    urdf_bytes = URDF_PATH.read_bytes()
    assert hashlib.sha256(urdf_bytes).hexdigest() == manifest["urdf_sha256"]
    root = ET.fromstring(urdf_bytes)

    # 1. Joint6 expanded to +/-90 deg
    j6 = root.find("joint[@name='joint6']/limit")
    assert j6 is not None
    assert math.isclose(float(j6.attrib["lower"]), -math.pi / 2, abs_tol=1e-3)
    assert math.isclose(float(j6.attrib["upper"]), math.pi / 2, abs_tol=1e-3)

    # 2. User interface has no top cylinders
    uif = root.find("link[@name='b2_user_interface_link']")
    assert uif is not None
    assert uif.findall(".//cylinder") == []

    # 3. Helios 16, LightCab control box, and hollow rod on ar5_link7 present
    assert root.find("link[@name='helios16_link']") is not None
    assert root.find("link[@name='ar5_control_box_link']") is not None
    link7 = root.find("link[@name='ar5_link7']")
    assert link7 is not None
    assert link7.find("collision[@name='vd10_hollow_gun_collision']") is not None

    # 4. Analytical GunRobotClearance parses cleanly
    vd12_geom = _load_module("vd12_geometry_ve1_test", ASSETS_DIR / "vd12_geometry.py")
    clearance = vd12_geom.GunRobotClearance(URDF_PATH, device="cpu", dtype=torch.float64)
    assert clearance.num_pairs > 30
    assert math.isclose(clearance.tube_length_m, 1.1, abs_tol=1e-6)


def test_ve1_symmetry_involution_and_default_pose():
    # Load tcp_frame and ve1_symmetry directly without importing isaaclab
    import sys
    import types

    pkg = types.ModuleType("_ve1_test_pkg")
    pkg.__path__ = [str(MDP_DIR)]
    sys.modules["_ve1_test_pkg"] = pkg
    tcp = _load_module("_ve1_test_pkg.tcp_frame", MDP_DIR / "tcp_frame.py")
    sys.modules["_ve1_test_pkg.tcp_frame"] = tcp
    sym = _load_module("_ve1_test_pkg.ve1_symmetry", MDP_DIR / "ve1_symmetry.py")

    torch.manual_seed(0)
    x = torch.randn(4, 19)
    assert torch.allclose(sym.mirror_joints(sym.mirror_joints(x)), x, atol=1e-6)

    # Verify VE1 default pose is mirror-symmetric
    default_map = {
        "FL_hip_joint": 0.1, "FR_hip_joint": -0.1, "RL_hip_joint": 0.1, "RR_hip_joint": -0.1,
        "FL_thigh_joint": 0.8, "FR_thigh_joint": 0.8, "RL_thigh_joint": 1.0, "RR_thigh_joint": 1.0,
        "FL_calf_joint": -1.5, "FR_calf_joint": -1.5, "RL_calf_joint": -1.5, "RR_calf_joint": -1.5,
        "joint1": 0.0, "joint2": -0.20, "joint3": 0.0, "joint4": 2.02,
        "joint5": 0.0, "joint6": 0.56, "joint7": 0.0,
    }
    default_q = torch.tensor([[default_map[n] for n in sym.JOINT_NAMES]])
    assert torch.allclose(default_q, sym.mirror_joints(default_q), atol=1e-6)

    obs = torch.randn(4, 73)
    obs[:, 6:10] = obs[:, 6:10] / obs[:, 6:10].norm(dim=-1, keepdim=True)
    aug_obs, aug_act = sym.ve1_left_right(obs=obs, actions=x, env=None, obs_type="policy")
    assert aug_obs.shape == (8, 73)
    assert aug_act.shape == (8, 19)


def test_ve1_contract_stages():
    import sys
    import types

    pkg = types.ModuleType("_ve1_assets_pkg")
    pkg.__path__ = [str(ASSETS_DIR)]
    sys.modules["_ve1_assets_pkg"] = pkg
    vd12_c = _load_module("_ve1_assets_pkg.vd12_contract", ASSETS_DIR / "vd12_contract.py")
    sys.modules["_ve1_assets_pkg.vd12_contract"] = vd12_c
    ve1_c = _load_module("_ve1_assets_pkg.ve1_contract", ASSETS_DIR / "ve1_contract.py")

    for key in ve1_c.STAGES:
        p = ve1_c.stage_profile(key)
        assert p["stage_key"] == key
        assert math.isclose(sum(p["probabilities"]), 1.0, abs_tol=1e-9)
        assert p["locked_redundant_joints"] == ["joint3", "joint5"]
        assert p["fine_ee_tracking"] == {"std": 0.030, "weight": 8.0}
        assert p["coarse_ee_tracking"] == {"std": 0.35, "weight": 5.0}
        assert p["hold_rim_clearance_m"] == 0.035
        assert p["gait_swing_profile"]["rhythm_weight"] == -1.5
        assert "balance_weight" not in p["gait_swing_profile"]
        assert p["gait_swing_profile"]["air_time_min_s"] == 0.04
        assert p["gait_swing_profile"]["diagonal_sync_weight"] == 4.0
        assert p["gun_stabilization_profile"]["tcp_highpass_scale_m"] == 0.006
        assert p["gun_stabilization_profile"]["gun_load_lateral_weight"] == -3.0
        assert p["base_vertical_profile"]["target_height_m"] == 0.527
        assert p["base_vertical_profile"]["lin_vel_z_weight"] == -18.0
        assert p["base_vertical_profile"]["tilt_deadzone_rad"] == 0.030
    assert ve1_c.TRANSFER_MAX_STD == 0.15
    assert ve1_c.LOCKED_JOINT_STD == 0.10
    assert ve1_c.TRANSFER_LR == 3.0e-5
    assert ve1_c.TRANSFER_ENTROPY_COEF == 0.002
    for track_key in ("track", "track_rear_fov"):
        tp = ve1_c.stage_profile(track_key)
        assert tp["max_curvature_per_m"] == 1.0
        assert tp["turn_curvature_per_m"] == 1.0
        assert tp["turn_count"] == 3
        assert tp["episode_length_s"] == 60.0
    gp = ve1_c.geometry_profile(URDF_PATH)
    assert gp["soft_margin_m"] == 0.02
    assert gp["whole_parent_body_excluded"] == "ar5_link7"


def test_ve1_gait_swing_rewards():
    rew = _load_module("ve1_rewards_test", MDP_DIR / "ve1_rewards.py")

    class _FakeSensor:
        def __init__(self, air_time, first_contact, fz):
            self.data = type("D", (), {"last_air_time": air_time, "net_forces_w": fz})()
            self._fc = first_contact

        def compute_first_contact(self, dt):
            return self._fc

    class _FakeAsset:
        def __init__(self, foot_z):
            pos = torch.zeros(foot_z.shape[0], foot_z.shape[1], 3)
            pos[..., 2] = foot_z
            self.data = type("D", (), {"body_link_pos_w": pos})()

    class _FakeEnv:
        def __init__(self, cmd, sensor, asset):
            self.step_dt = 0.02
            self.command_manager = type("CM", (), {"get_command": lambda _s, _n: cmd})()
            self.scene = type(
                "S",
                (),
                {
                    "sensors": {"contact_forces": sensor},
                    "env_origins": torch.zeros(cmd.shape[0], 3),
                    "__getitem__": lambda _s, k: asset,
                },
            )()

    cfg_ids = type("C", (), {"name": "contact_forces", "body_ids": [0, 1, 2, 3]})()
    asset_ids = type("C", (), {"name": "robot", "body_ids": [0, 1, 2, 3]})()

    # Env 0: chatter (30 ms air time, 5 mm lift, 1-foot limp);
    # Env 1: healthy diagonal trot (250 ms air time, 70 mm lift, FL+RR airborne);
    # Env 2: standing; Env 3: mid-length half-step (150 ms air time, all-4 stance)
    cmd = torch.tensor([[0.2, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.0, 0.0], [0.2, 0.0, 0.0]])
    air_time = torch.tensor([[0.03] * 4, [0.25] * 4, [0.25] * 4, [0.15] * 4])
    fc = torch.tensor([
        [True, False, False, True],
        [True, False, False, True],
        [True, False, False, True],
        [True, False, False, True],
    ])
    fz = torch.zeros(4, 4, 3)
    fz[0, [1, 2, 3], 2] = 200.0   # 1-foot hobble (only FL in air)
    fz[1, [1, 2], 2] = 200.0      # clean diagonal FL+RR swing
    fz[2, [1, 2], 2] = 200.0      # standing
    fz[3, [0, 1, 2, 3], 2] = 200.0  # all-4 stance
    foot_z = torch.tensor([[0.037] * 4, [0.102] * 4, [0.102] * 4, [0.032] * 4])
    env = _FakeEnv(cmd, _FakeSensor(air_time, fc, fz), _FakeAsset(foot_z))

    r_air = rew.ve1_feet_air_time(env, cfg_ids, min_air_s=0.04, target_air_s=0.24, exponent=1.0)
    r_clr = rew.ve1_foot_swing_clearance(env, asset_ids, cfg_ids, target_clearance_m=0.06)
    r_sync = rew.ve1_diagonal_trot_sync(env, cfg_ids, non_diag_penalty=0.5)
    # Strictly nonnegative: <40 ms micro-chatter gets 0; full 240 ms trot strictly beats rate-matched 140 ms half-steps
    assert r_air[0] == 0.0 and r_air[3] > 0.0 and r_air[1] > r_air[3] and r_air[2] == 0.0
    assert r_clr[1] > r_clr[0] * 5.0 and r_clr[2] == 0.0
    # Clean diagonal gets +1, both 1-foot hobble AND moving all-4 stance stall get -0.5, standing gets 0
    assert r_sync[1] > 0.0 and r_sync[0] < 0.0 and r_sync[3] < 0.0 and r_sync[2] == 0.0


def test_ve1_gate_metrics_pass_and_fail_modes():
    import numpy as np

    gm = _load_module("ve1_gate_metrics_test", ROOT / "scripts/diagnostics/ve1_gate_metrics.py")
    pdt, sdt = 0.005, 0.02
    n_phys = int(17.0 / pdt)
    n_ctrl = int(17.0 / sdt)
    t_p = np.arange(n_phys) * pdt
    t_c = np.arange(n_ctrl) * sdt

    # Build a clean 2.5 Hz (period=0.40s) 1-2-1-2 diagonal trot with 40 mm foot lift and 6 mm bounce
    phase = (t_p % 0.40) / 0.40
    diag_a_air = (phase >= 0.15) & (phase < 0.40)  # FL + RR airborne (100 ms)
    diag_b_air = (phase >= 0.65) & (phase < 0.90)  # FR + RL airborne (100 ms)
    fz = np.full((n_phys, 4), 250.0)
    fz[diag_a_air, 0] = 0.0
    fz[diag_a_air, 3] = 0.0
    fz[diag_b_air, 1] = 0.0
    fz[diag_b_air, 2] = 0.0
    foot_z = np.full((n_phys, 4), 0.032)
    foot_z[diag_a_air, 0] = 0.075
    foot_z[diag_a_air, 3] = 0.075
    foot_z[diag_b_air, 1] = 0.075
    foot_z[diag_b_air, 2] = 0.075

    bz = 0.528 + 0.003 * np.sin(2.0 * math.pi * 5.0 * t_p)
    roll = 0.2 * np.sin(2.0 * math.pi * 2.5 * t_p)
    pitch = -0.8 + 0.4 * np.sin(2.0 * math.pi * 5.0 * t_p)
    vx = np.full(n_ctrl, 0.195)
    tz = np.full(n_ctrl, 0.046)
    terr = np.full(n_ctrl, 0.008)
    arm_q = np.zeros((n_ctrl, 7))
    arm_q[:, 0] = 1.0 * np.sin(2.0 * math.pi * t_c / 6.0)

    # 1. Clean HOLD rollout passes
    y_cmd_hold = np.zeros(n_ctrl)
    y_act_hold = 0.004 * np.sin(2.0 * math.pi * 2.5 * t_c)
    m_hold = gm.compute_rollout_metrics(
        physics_dt=pdt, step_dt=sdt, resets=0, base_z_m=bz, roll_deg=roll, pitch_deg=pitch,
        foot_fz_n=fz, foot_z_m=foot_z, vx_mps=vx, tcp_z_m=tz, tcp_err_m=terr,
        y_act_m=y_act_hold, y_cmd_m=y_cmd_hold, arm_q_deg=arm_q, min_rod_clearance_m=0.025, mode="hold",
    )
    res_hold = gm.score_rollout(m_hold)
    assert res_hold["pass"], f"Expected clean HOLD pass, failed: {res_hold['failed_checks']}"

    # 2. Clean MOVE rollout with +/-30 mm, 6 s sine sweep (gain=0.95, phase=10 deg) passes
    y_cmd_move = 0.030 * np.sin(2.0 * math.pi * t_c / 6.0)
    y_act_move = 0.95 * 0.030 * np.sin(2.0 * math.pi * t_c / 6.0 - math.radians(10.0))
    m_move = gm.compute_rollout_metrics(
        physics_dt=pdt, step_dt=sdt, resets=0, base_z_m=bz, roll_deg=roll, pitch_deg=pitch,
        foot_fz_n=fz, foot_z_m=foot_z, vx_mps=vx, tcp_z_m=tz, tcp_err_m=terr,
        y_act_m=y_act_move, y_cmd_m=y_cmd_move, arm_q_deg=arm_q, min_rod_clearance_m=0.025,
        mode="move", arm_period_s=6.0,
    )
    res_move = gm.score_rollout(m_move, require_move_phasor=True)
    assert res_move["pass"], f"Expected clean MOVE pass, failed: {res_move['failed_checks']}"
    assert 0.90 <= m_move["move_amplitude_gain"] <= 1.00
    assert 8.0 <= m_move["move_phase_lag_deg"] <= 12.0

    # 3. Bouncy chassis + frozen gun during MOVE must fail both flatness and move phasor gates
    bz_bad = 0.525 + 0.015 * np.sin(2.0 * math.pi * 1.5 * t_p)
    m_bad = gm.compute_rollout_metrics(
        physics_dt=pdt, step_dt=sdt, resets=0, base_z_m=bz_bad, roll_deg=roll, pitch_deg=pitch,
        foot_fz_n=fz, foot_z_m=foot_z, vx_mps=vx, tcp_z_m=tz, tcp_err_m=terr,
        y_act_m=np.zeros_like(y_cmd_move), y_cmd_m=y_cmd_move, arm_q_deg=arm_q, min_rod_clearance_m=0.025,
        mode="move", arm_period_s=6.0,
    )
    res_bad = gm.score_rollout(m_bad, require_move_phasor=True)
    assert not res_bad["pass"]
    assert "base_z_p2p_mm" in res_bad["failed_checks"]
    assert "move_amplitude_gain" in res_bad["failed_checks"]
