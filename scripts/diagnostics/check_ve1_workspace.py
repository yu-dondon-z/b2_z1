#!/usr/bin/env python3
"""FK/IK reachability and GunRobotClearance audit for VE1 B2 + ROKAE AR5-5_07R-W4C4A2."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import torch

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "vd12_geometry", ROOT / "source/b2_z1/b2_z1/assets/vd12_geometry.py"
)
_vd12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_vd12)
GunRobotClearance = _vd12.GunRobotClearance
_origin = _vd12._origin

URDF = ROOT / "source/b2_z1/b2_z1/assets/b2_z1/b2_ar5_ve1.urdf"
TCP_POS_IN_LINK7 = (-0.10, 0.0, 0.847)
# R_y(-pi/2): maps TCP +X -> ar5_link7 +Z (rod forward axis), TCP +Z -> ar5_link7 -X (clamp outer side).
TCP_QUAT_IN_LINK7 = (math.sqrt(0.5), 0.0, -math.sqrt(0.5), 0.0)
SEAM_PITCH_RAD = math.pi / 2.0 - 0.45  # 64.2 deg downward pitch (identical to VD10/13/22).
TUBE_RADIUS_M = 0.028


def _axis_angle_quat(axis: tuple[float, float, float], angle: torch.Tensor) -> torch.Tensor:
    half = 0.5 * angle
    s = torch.sin(half)
    c = torch.cos(half)
    ax = torch.tensor(axis, dtype=angle.dtype, device=angle.device)
    return torch.stack((c, ax[0] * s, ax[1] * s, ax[2] * s), dim=-1)


def _qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def _qrot(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    xyz = q[..., 1:]
    uv = torch.linalg.cross(xyz, v, dim=-1)
    return v + 2.0 * (q[..., :1] * uv + torch.linalg.cross(xyz, uv, dim=-1))


class URDFKinematics:
    def __init__(self, urdf_path: Path):
        root = ET.fromstring(urdf_path.read_bytes())
        self.joints = {}
        self.children = {}
        for j in root.findall("joint"):
            name = j.attrib["name"]
            parent = j.find("parent").attrib["link"]
            child = j.find("child").attrib["link"]
            xyz, quat = _origin(j)
            jtype = j.attrib["type"]
            axis = tuple(float(x) for x in j.find("axis").attrib["xyz"].split()) if j.find("axis") is not None else (0.0, 0.0, 1.0)
            lim = j.find("limit")
            lo = float(lim.attrib["lower"]) if lim is not None and "lower" in lim.attrib else -math.pi
            hi = float(lim.attrib["upper"]) if lim is not None and "upper" in lim.attrib else math.pi
            self.joints[child] = dict(name=name, parent=parent, child=child, type=jtype, xyz=xyz, quat=quat, axis=axis, lo=lo, hi=hi)
            self.children.setdefault(parent, []).append(child)
        # Topological order starting from base_link
        self.order = ["base_link"]
        idx = 0
        while idx < len(self.order):
            for c in self.children.get(self.order[idx], []):
                self.order.append(c)
            idx += 1
        self.arm_names = [f"joint{i}" for i in range(1, 8)]
        self.arm_limits = torch.tensor(
            [[self.joints[f"ar5_link{i}"]["lo"], self.joints[f"ar5_link{i}"]["hi"]] for i in range(1, 8)],
            dtype=torch.float64,
        )

    def fk_all(self, q_arm: torch.Tensor, leg_q: dict[str, float] | None = None):
        """Return dict link -> (pos [3], quat_wxyz [4]) in base_link frame."""
        if leg_q is None:
            leg_q = {
                "FL_hip_joint": 0.1, "FR_hip_joint": -0.1, "RL_hip_joint": 0.1, "RR_hip_joint": -0.1,
                "FL_thigh_joint": 0.8, "FR_thigh_joint": 0.8, "RL_thigh_joint": 1.0, "RR_thigh_joint": 1.0,
                "FL_calf_joint": -1.5, "FR_calf_joint": -1.5, "RL_calf_joint": -1.5, "RR_calf_joint": -1.5,
            }
        q_map = {f"joint{i}": q_arm[i - 1] for i in range(1, 8)}
        pos = {"base_link": torch.zeros(3, dtype=torch.float64)}
        quat = {"base_link": torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)}
        for link in self.order[1:]:
            j = self.joints[link]
            p_p, q_p = pos[j["parent"]], quat[j["parent"]]
            j_xyz = torch.tensor(j["xyz"], dtype=torch.float64)
            j_quat = torch.tensor(j["quat"], dtype=torch.float64)
            p_c = p_p + _qrot(q_p, j_xyz)
            q_c = _qmul(q_p, j_quat)
            if j["type"] == "revolute":
                ang = q_map[j["name"]] if j["name"] in q_map else torch.tensor(leg_q.get(j["name"], 0.0), dtype=torch.float64)
                q_c = _qmul(q_c, _axis_angle_quat(j["axis"], ang))
            pos[link] = p_c
            quat[link] = q_c
        return pos, quat

    def tcp_pose(self, q_arm: torch.Tensor):
        pos, quat = self.fk_all(q_arm)
        p7, q7 = pos["ar5_link7"], quat["ar5_link7"]
        tcp_p = p7 + _qrot(q7, torch.tensor(TCP_POS_IN_LINK7, dtype=torch.float64))
        tcp_q = _qmul(q7, torch.tensor(TCP_QUAT_IN_LINK7, dtype=torch.float64))
        return tcp_p, tcp_q


def target_quat_b(pitch: float = SEAM_PITCH_RAD) -> torch.Tensor:
    # Matches VD10SafeSeamCommand: euler_xyz(0, pitch, pi)
    # R = Rz(pi) @ Ry(pitch): TCP +X -> (-cos(pitch), 0, -sin(pitch)) (rearward & downward).
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    # q = qz(pi) * qy(pitch) = (0,0,0,1) * (cp,0,sp,0) = (0, -sp, 0, cp)
    return torch.tensor([0.0, -sp, 0.0, cp], dtype=torch.float64)


def solve_ik(kin: URDFKinematics, target_p: torch.Tensor, target_q: torch.Tensor, q_init: torch.Tensor, iters: int = 120):
    q = q_init.clone().detach().requires_grad_(True)
    opt = torch.optim.LBFGS([q], lr=0.8, max_iter=iters, line_search_fn="strong_wolfe")
    lo, hi = kin.arm_limits[:, 0], kin.arm_limits[:, 1]

    def closure():
        opt.zero_grad()
        q_clamped = q.clamp(lo, hi)
        p, quat = kin.tcp_pose(q_clamped)
        pos_err = (p - target_p).square().sum()
        # Full orientation error via quaternion dot product (matches VD22 pose tracking).
        dot = (quat * target_q).sum().abs().clamp(max=1.0)
        ori_err = 1.0 - dot * dot
        # Mild joint-limit barrier + small nullspace pull toward nominal posture.
        lim_pen = (q - q_clamped).square().sum() * 100.0
        reg = (q_clamped - q_init).square().sum() * 1e-4
        loss = pos_err * 20.0 + ori_err * 5.0 + lim_pen + reg
        loss.backward()
        return loss

    opt.step(closure)
    q_sol = q.detach().clamp(lo, hi)
    p, quat = kin.tcp_pose(q_sol)
    pos_mm = float((p - target_p).norm().item() * 1000.0)
    dot = float((quat * target_q).sum().abs().clamp(max=1.0).item())
    ang_deg = math.degrees(2.0 * math.acos(dot))
    return q_sol, pos_mm, ang_deg


def main():
    kin = URDFKinematics(URDF)
    geom = GunRobotClearance(URDF, body_names=kin.order, device="cpu", dtype=torch.float64)
    print(f"GunRobotClearance loaded cleanly: {geom.num_pairs} pairs, tube_len={geom.tube_length_m:.2f} m")

    def eval_clearance(q_arm: torch.Tensor):
        pos, quat = kin.fk_all(q_arm)
        bp = torch.stack([pos[b] for b in kin.order], dim=0).unsqueeze(0)
        bq = torch.stack([quat[b] for b in kin.order], dim=0).unsqueeze(0)
        res = geom(bp, bq)
        min_c = float(res["minimum_clearance_lower_bound_m"][0].item())
        idx = int(res["minimum_pair_index"][0].item())
        return min_c, geom.pair_names[idx]

    # Target height at nominal B2 standing base_z = 0.50 m:
    # rim clearance 35 mm (hold) / 5 mm (seam) -> tip centre height above ground:
    # h_centre = clearance + R * cos(pitch) (since rim dips by R*cos(pitch) below tip centre).
    base_z = 0.50
    tip_z_hold = -base_z + (0.035 + TUBE_RADIUS_M * math.cos(SEAM_PITCH_RAD))
    tip_z_seam = -base_z + (0.005 + TUBE_RADIUS_M * math.cos(SEAM_PITCH_RAD))
    tq = target_quat_b(SEAM_PITCH_RAD)
    q_seed = torch.tensor([0.0, 0.35, 0.0, 0.85, 0.0, 1.30, 0.0], dtype=torch.float64)

    print(f"\n=== Nominal Target Pose (x=-0.95, y=0.0, seam pitch={math.degrees(SEAM_PITCH_RAD):.1f} deg) ===")
    for label, tz in (("hold (+35mm rim)", tip_z_hold), ("seam (+5mm rim)", tip_z_seam)):
        tp = torch.tensor([-0.95, 0.0, tz], dtype=torch.float64)
        q_sol, pos_mm, ang_deg = solve_ik(kin, tp, tq, q_seed)
        clr, pair = eval_clearance(q_sol)
        print(
            f"  {label:16s}: pos_err={pos_mm:5.2f} mm, ori_err={ang_deg:5.2f} deg, "
            f"min_clr={clr*1000:6.1f} mm ({pair})"
        )
        print("    q_sol (rad):", [round(float(v), 4) for v in q_sol])

    # Also test a clean symmetric startup pose above ground (hold_z + 0.12 m or hold itself!)
    tp_start = torch.tensor([-0.95, 0.0, tip_z_hold + 0.08], dtype=torch.float64)
    q_start, pos_mm, ang_deg = solve_ik(kin, tp_start, tq, q_seed)
    # Symmetrize odd joints (j1,j3,j5,j7 = 0) and verify!
    q_sym = q_start.clone()
    q_sym[[0, 2, 4, 6]] = 0.0
    p_sym, q_tcp_sym = kin.tcp_pose(q_sym)
    clr_sym, pair_sym = eval_clearance(q_sym)
    print(f"\n=== Suggested Symmetric Default Arm Pose (j1=j3=j5=j7=0) ===")
    print("  q_default (rad):", [round(float(v), 4) for v in q_sym])
    print(
        f"  TCP in base: ({p_sym[0]:.4f}, {p_sym[1]:.4f}, {p_sym[2]:.4f}) m "
        f"[height above ground ~{base_z + p_sym[2]:.3f} m], min_clr={clr_sym*1000:.1f} mm ({pair_sym})"
    )

    print("\n=== Full VD22 Workspace Grid Check (seam z, x in [-1.10,-0.80], y in [-0.25,+0.25]) ===")
    worst_pos, worst_ori, worst_clr = 0.0, 0.0, 1e9
    worst_pair = ""
    total, ok = 0, 0
    for x in (-1.10, -1.00, -0.95, -0.90, -0.80):
        for y in (-0.25, -0.15, -0.06, 0.0, 0.06, 0.15, 0.25):
            tp = torch.tensor([x, y, tip_z_seam], dtype=torch.float64)
            q_sol, pos_mm, ang_deg = solve_ik(kin, tp, tq, q_sym)
            clr, pair = eval_clearance(q_sol)
            total += 1
            if pos_mm < 5.0 and ang_deg < 2.0 and clr > 0.03:
                ok += 1
            worst_pos = max(worst_pos, pos_mm)
            worst_ori = max(worst_ori, ang_deg)
            if clr < worst_clr:
                worst_clr, worst_pair = clr, f"{pair} @ ({x:+.2f},{y:+.2f})"
    print(f"  Grid passed (pos<5mm, ori<2deg, clr>30mm): {ok}/{total}")
    print(f"  Worst pos_err={worst_pos:.2f} mm, worst ori_err={worst_ori:.2f} deg, worst clr={worst_clr*1000:.1f} mm ({worst_pair})")


if __name__ == "__main__":
    main()
