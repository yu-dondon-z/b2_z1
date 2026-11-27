#!/usr/bin/env python3
"""Visual inspection viewer for the VE1 B2 + ROKAE AR5-5_07R-W4C4A2 model."""
from __future__ import annotations

import argparse
import math
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Inspect the VE1 B2 + ROKAE AR5 right-arm robot in Isaac Sim.")
parser.add_argument(
    "--pose",
    choices=("standing", "zero", "sweep"),
    default="standing",
    help=(
        "Arm pose mode: 'standing' (bent rearward posture), "
        "'zero' (AR5 mechanical zero, upright), or "
        "'sweep' (sequentially oscillate joint1..joint7 to verify axes)."
    ),
)
parser.add_argument(
    "--fix-base",
    action="store_true",
    default=False,
    help="Fix the B2 base in place instead of standing on the ground under gravity.",
)
parser.add_argument(
    "--steps",
    type=int,
    default=0,
    help="Number of simulation steps to run before exiting (0 = run interactively until closed).",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation

from b2_z1.assets.unitree import B2_AR5_VE1_CFG


ARM_JOINT_NAMES = [f"joint{i}" for i in range(1, 8)]
FOOT_BODY_NAMES = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
STANDING_ARM_POSE = {
    "joint1": 0.0,
    "joint2": 0.35,
    "joint3": 0.0,
    "joint4": 0.85,
    "joint5": 0.0,
    "joint6": 1.5708,
    "joint7": 0.0,
}
ZERO_ARM_POSE = {name: 0.0 for name in ARM_JOINT_NAMES}


def main() -> int:
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, render_interval=2, device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    if not args_cli.headless:
        sim.set_camera_view(eye=[1.65, -1.65, 1.25], target=[0.0, 0.0, 0.65])

    # Ground plane and dome light.
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2200.0, color=(0.88, 0.88, 0.88)).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=2200.0, color=(0.88, 0.88, 0.88))
    )

    arm_pose = ZERO_ARM_POSE if args_cli.pose in ("zero", "sweep") else STANDING_ARM_POSE
    # Use symmetric front/rear thigh angles in the static viewer so all four feet touch level ground together.
    init_joint_pos = {
        ".*R_hip_joint": -0.05,
        ".*L_hip_joint": 0.05,
        ".*_thigh_joint": 0.80,
        ".*_calf_joint": -1.50,
    }
    init_joint_pos.update(arm_pose)

    # Use PhysX implicit PD actuators on the legs in this static viewer so the light calf links
    # never suffer explicit-Euler PD chatter (DelayedPDActuatorCfg at 200 Hz) and B2 stands firmly.
    viewer_actuators = dict(B2_AR5_VE1_CFG.actuators)
    viewer_actuators["M107-24-2"] = ImplicitActuatorCfg(
        joint_names_expr=[".*_hip_.*", ".*_thigh_.*"],
        effort_limit_sim=200.0,
        velocity_limit_sim=23.0,
        stiffness=500.0,
        damping=25.0,
        friction=0.01,
    )
    viewer_actuators["2"] = ImplicitActuatorCfg(
        joint_names_expr=[".*_calf_.*"],
        effort_limit_sim=320.0,
        velocity_limit_sim=14.0,
        stiffness=500.0,
        damping=25.0,
        friction=0.01,
    )

    spawn_cfg = B2_AR5_VE1_CFG.spawn.replace(fix_base=args_cli.fix_base)
    # Foot center is ~0.511 m below base_link and foot sphere radius is 0.032 m -> 0.543 m total height.
    init_pos = (0.0, 0.0, 0.545)
    robot_cfg = B2_AR5_VE1_CFG.replace(
        prim_path="/World/Robot",
        spawn=spawn_cfg,
        init_state=B2_AR5_VE1_CFG.init_state.replace(pos=init_pos, joint_pos=init_joint_pos),
        actuators=viewer_actuators,
    )

    robot = Articulation(robot_cfg)
    sim.reset()

    joint_names = list(robot.joint_names)
    body_names = list(robot.body_names)
    arm_indices = [joint_names.index(n) for n in ARM_JOINT_NAMES]
    foot_indices = [body_names.index(n) for n in FOOT_BODY_NAMES]
    link7_idx = body_names.index("ar5_link7")
    default_q = robot.data.default_joint_pos.clone()

    print("\n================ VE1 B2 + ROKAE AR5-5_07R-W4C4A2 ================")
    print(f"URDF        : {robot_cfg.spawn.asset_path}")
    print(f"Total DOFs  : {robot.num_joints} (12 B2 legs + 7 AR5 arm)")
    print(f"Joint names : {joint_names}")
    print(f"Body count  : {robot.num_bodies}")
    print("Head LiDAR  : RoboSense Helios 16 at xyz=(+0.342, 0.0, 0.1785) m (1.0 kg)")
    print("Control Box : ROKAE LightCab LC-0103 at xyz=(+0.135, 0.0, 0.088) m (180x228.5x88 mm, 2.4 kg)")
    print("Mount joint0: AR5 right arm at xyz=(-0.075, 0.0, 0.090) m, rpy=(0, 0, pi) | J6 limit +/-90 deg")
    print("End Rod     : 1.1 m hollow tube (2.93 kg, 750 mm tip / 350 mm rear) along ar5_link7 +Z")
    print("User IF Mod : B2 back user interface at xyz=(-0.220, 0.0, 0.088) m (90x190x29 mm clean box)")
    print(f"Pose mode   : {args_cli.pose} | fix_base={args_cli.fix_base}")
    print("=================================================================\n")

    robot.write_joint_state_to_sim(default_q, torch.zeros_like(default_q))
    robot.set_joint_position_target(default_q)
    robot.write_data_to_sim()

    step = 0
    dt = sim.get_physics_dt()
    active_sweep_joint = -1
    sweep_period_s = 3.0
    sweep_amp_rad = 0.45

    while simulation_app.is_running():
        target_q = default_q.clone()
        if args_cli.pose == "sweep":
            t = step * dt
            j_local = int(t // sweep_period_s) % len(ARM_JOINT_NAMES)
            phase = (t % sweep_period_s) / sweep_period_s
            if j_local != active_sweep_joint:
                active_sweep_joint = j_local
                print(f"[SWEEP] Oscillating {ARM_JOINT_NAMES[j_local]} (+/-{math.degrees(sweep_amp_rad):.0f} deg)")
            target_q[:, arm_indices[j_local]] = default_q[:, arm_indices[j_local]] + sweep_amp_rad * math.sin(
                2.0 * math.pi * phase
            )

        robot.set_joint_position_target(target_q)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        step += 1

        if args_cli.steps > 0 and step >= args_cli.steps:
            base_pos = robot.data.root_pos_w[0]
            link7_pos = robot.data.body_pos_w[0, link7_idx]
            foot_z = [round(float(robot.data.body_pos_w[0, i, 2]), 4) for i in foot_indices]
            max_foot_vel = float(robot.data.body_lin_vel_w[0, foot_indices].norm(dim=-1).max().item())
            arm_err = float((robot.data.joint_pos[0, arm_indices] - target_q[0, arm_indices]).abs().max().item())
            print(
                f"[VERIFY] Completed {step} steps: base_z={float(base_pos[2]):.4f} m, "
                f"foot_z(r=0.032)={foot_z}, max_foot_vel={max_foot_vel:.5f} m/s, "
                f"ar5_link7=({float(link7_pos[0]):.4f}, {float(link7_pos[1]):.4f}, {float(link7_pos[2]):.4f}) m, "
                f"max_arm_track_err={arm_err:.4f} rad"
            )
            break

    return 0


if __name__ == "__main__":
    code = main()
    if args_cli.steps > 0:
        os._exit(code)
    simulation_app.close()
    raise SystemExit(code)
