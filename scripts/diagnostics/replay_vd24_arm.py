"""Offline R4 handover diagnostic. Only the Z1 is dynamic; B2 observations are replayed."""
import argparse
from copy import copy
import ctypes
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
BOARD = ROOT / "releases/vd24_pc4_20261215_r4"
URDF = BOARD / "model/robot.urdf"
sys.path[:0] = [str(folder) for folder in (
    BOARD, BOARD / "python", BOARD / "python/vision", ROOT / "source/b2_z1/b2_z1/assets")]

from arm_preparation import ReferencePreparation
from control import ARM, JOINTS, STAND_KD, STAND_KP
from live_control import LiveControl
from live_geometry import ReferenceUnfoldGuard
from vd5_mujoco_control import normalized_lerp_quaternion, quaternion_from_euler_xyz
from vd5_visual_control import quaternion_from_matrix
from vd24_board import configure_vd24, validate_profile
from vd24_contract import combined_properties


def native_filter(folder):
    library = Path(folder) / "reference.so"
    subprocess.run(["g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-I", BOARD / "native",
                    Path(__file__).with_name("vd24_reference_replay.cpp"), "-o", library], check=True)
    return load_filter(folder)


def load_filter(folder):
    advance = ctypes.CDLL(str(Path(folder) / "reference.so")).advance
    advance.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double]
    advance.restype = None
    return advance


def arm_model(scene, load):
    source = ET.parse(scene)
    xml = ET.Element("mujoco")
    for tag in ("compiler", "option", "default"):
        xml.append(source.find(tag))
    arm = source.find(".//body[@name='link00']")
    ET.SubElement(xml, "worldbody").append(arm)
    for body in arm.iter("body"):
        for geom in body.findall("geom"):
            body.remove(geom)
    mass, center, inertia = combined_properties(*(torch.tensor([value], dtype=torch.float64)
                                                  for value in (load, .20, 1.)))
    inertial = arm.find(".//body[@name='link06']/inertial")
    inertial.set("mass", str(mass.item()))
    inertial.set("pos", " ".join(map(str, center[0].tolist())))
    tensor = inertia[0].numpy()
    inertial.set("fullinertia", " ".join(map(str, tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])))
    motors = ET.SubElement(xml, "actuator")
    for index in ARM:
        motor = source.find(f"./actuator/position[@joint='{JOINTS[index]}']")
        limit = 55 if JOINTS[index] == "joint2" else 30
        motor.set("forcerange", f"{-limit} {limit}")
        motors.append(motor)
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    assert model.nq == model.nu == 6
    assert [model.joint(idx).name for idx in range(6)] == [JOINTS[idx] for idx in ARM]
    np.testing.assert_allclose(model.site("tool_tcp").pos, [.825, 0, .1])
    return model


def pose(model, angles):
    data = mujoco.MjData(model)
    data.qpos[:] = angles
    mujoco.mj_kinematics(model, data)
    link = data.body("link06")
    rotation = link.xmat.reshape(3, 3)
    return link.xpos + rotation @ model.site("tool_tcp").pos, quaternion_from_matrix(rotation)


class Recording:
    def __init__(self, path, model):
        rows = []
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["mode"] == "tracking":
                    rows.append(row)
                elif rows:
                    break
        if not rows or not all(row["vision_valid"] and not row["chassis_priority"]
                               and not row["motion_history_enabled"] for row in rows):
            raise ValueError("Expected one continuous, valid R4 tracking interval")
        self.times = np.array([row["time"] - rows[0]["time"] for row in rows])
        if self.times[-1] < 1.3 or not np.all((np.diff(self.times) > 0) & (np.diff(self.times) < .05)):
            raise ValueError("Tracking log too short for validation or has a gap")
        self.q = np.array([row["q"] for row in rows])
        self.qd = np.array([row["qd"] for row in rows])
        self.command = np.array([row["command"] for row in rows])
        self.gravity = -np.array([row["clearance"]["plane_b"][:3] for row in rows])
        self.gyro = np.cross(np.gradient(self.gravity, self.times, axis=0), self.gravity)
        self.actual = np.array([pose(model, angles)[0] for angles in self.q[:, ARM]])
        self.initial, quat = pose(model, self.q[0, ARM])
        final = quaternion_from_euler_xyz(0., np.pi / 2 - .45, np.pi)
        if np.dot(quat, final) < 0:
            quat = -quat
        self.tools, self.base = [], []
        current = self.initial.copy()
        for index, row in enumerate(rows):
            status = row["visual_status"]
            blend = status["startup_blend"] if index else 0.
            goal = self.initial + blend * (np.array(status["tool_goal_b"]) - self.initial)
            goal[1] = np.clip(goal[1], -.08, .08)
            delta = goal - current
            current += delta * min(1., .005 / max(np.linalg.norm(delta), 1e-12))
            self.tools.append(np.r_[current, normalized_lerp_quaternion(quat, final, blend)])
            self.base.append(np.array([.2, 0., status["yaw_rate_rps"]]) * blend)
        self.tools = np.array(self.tools)
        self.last_goal = np.asarray(status["tool_goal_b"])
        self.last_base = np.array([.2, 0., status["yaw_rate_rps"]])
        self.final_quat = final


class Policy:
    def __init__(self):
        profile = json.loads((BOARD / "profile.json").read_text())
        validate_profile(profile)
        assert tuple(profile["joint_names"]) == JOINTS
        actor = BOARD / "policy.pt"
        if hashlib.sha256(actor.read_bytes()).hexdigest() != profile["actor_sha256"]:
            raise ValueError("Unexpected actor digest")
        self.actor = torch.jit.load(str(actor), map_location="cpu").eval()
        self.q0 = np.array(profile["default_q"])
        robot = ET.parse(URDF)
        self.bounds = np.array([[float(robot.find(f"joint[@name='{name}']/limit").get(key))
                                 for key in ("lower", "upper")] for name in JOINTS])

    def infer_batch(self, batch):
        return self.actor(torch.as_tensor(batch, dtype=torch.float32)).numpy()

    def infer(self, obs):
        action = self.infer_batch(obs[None])[0]
        return action, self.q0 + .25 * action

    def begin(self, record):
        self.preparation = ReferencePreparation(None)
        self.engine = LiveControl(self, self.bounds, ReferenceUnfoldGuard(URDF, JOINTS), arm_cycle=True)
        configure_vd24(self.engine)
        self.engine.acquired = True
        self.engine.last = 0.
        session = self.engine.s
        session.target = record.command[0].copy()
        session.kp, session.kd = STAND_KP.copy(), STAND_KD.copy()
        self.engine._enter_tracking(0., record.q[0], {}, dict(tool_pose_b=record.tools[0]))

    def tick(self, record, index, angles, speeds, history):
        now = record.times[index]
        joints, rates = record.q[index].copy(), record.qd[index].copy()
        joints[ARM], rates[ARM] = angles, speeds
        sensor = dict(q=joints, qd=rates, gravity_b=record.gravity[index], gyro_b=record.gyro[index],
                      z1_receipt=now, b2_receipt=now, fault=False)
        visual = dict(valid=True, capture_time=now, tool_pose_b=record.tools[index],
                      base_command_b=record.base[index])
        result = self.engine.tick(now, sensor, visual=visual)
        if self.engine.mode != "tracking" or self.engine.arm_degraded:
            raise RuntimeError(f"Simulation left tracking: {self.engine.mode} {self.engine.reason}")
        if history == "submitted":
            self.previous[ARM] = (result["q"][ARM] - self.q0[ARM]) / .25
        return result["q"][ARM]


def simulate(model, record, policy, advance, *, source="closed", servo="proxy",
             damping_ms=60, delay_ms=0, stiffness=1., history="board", rate=1., predict_ms=0):
    native = servo == "proxy"
    step = .002 if native else .005
    model.opt.timestep = step
    kp = np.array([220., 320., 370., 210., 150., 100.]) * stiffness if native else np.full(6, 160.)
    kd = kp * damping_ms / 1000 if native else np.full(6, 5.8)
    model.actuator_gainprm[:, 0] = kp
    model.actuator_biasprm[:, 1] = -kp
    model.actuator_biasprm[:, 2] = -kd
    data = mujoco.MjData(model)
    data.qpos[:] = record.q[0, ARM]
    data.qvel[:] = record.qd[0, ARM]
    mujoco.mj_forward(model, data)
    state = np.r_[record.command[0, ARM], np.zeros(6)]
    inputs = np.r_[state[:6], data.qpos, data.qfrc_bias, model.jnt_range.T.ravel()]
    bias = data.qpos + data.qfrc_bias / kp - state[:6]
    if source != "logged":
        policy.begin(record)
        policy.engine.s.arm_reference_rate_rad_s = rate
    outputs, simulated, commands = [], [], []

    def integrate(body, reference, until, lag):
        while body.time + step / 2 < until:
            delayed = max(0, np.searchsorted(record.times, body.time - lag / 1000, side="right") - 1)
            inputs[:6] = commands[min(delayed, len(commands) - 1)]
            if native:
                inputs[6:12] = body.qpos
                inputs[12:18] = body.actuator_force
                advance(reference.ctypes.data, inputs.ctypes.data, step)
                body.ctrl[:] = reference[:6] + bias + kd / kp * reference[6:]
            else:
                body.ctrl[:] = inputs[:6] + bias
            mujoco.mj_step(model, body)

    for index, now in enumerate(record.times):
        integrate(data, state, now, delay_ms)
        simulated.append(data.qpos.copy())
        outputs.append(pose(model, data.qpos)[0])
        if source == "logged":
            request = record.command[index, ARM]
        elif source == "teacher":
            request = policy.tick(record, index, record.q[index, ARM], record.qd[index, ARM], history)
        elif predict_ms and index:
            projected = copy(data)
            integrate(projected, state.copy(), now + predict_ms / 1000, predict_ms)
            request = policy.tick(record, index, projected.qpos, projected.qvel, history)
        else:
            request = policy.tick(record, index, data.qpos, data.qvel, history)
        commands.append(request.copy())
    return np.array(outputs), np.array(simulated), np.array(commands)


def metrics(positions, record):
    height = positions[:, 2] * 1000
    error = height - record.tools[:, 2] * 1000
    return dict(rebound_mm=float(np.max(height - np.minimum.accumulate(height))),
                span_mm=float(np.ptp(height)), error_rms_mm=float(np.mean(error**2)**.5),
                end_error_mm=float(error[-1]), max_error_mm=float(np.max(abs(error))))


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def fit(model, record, advance):
    train = record.times < 1.
    grid = []
    for damping, delay in product(range(40, 281, 40), range(0, 161, 10)):
        positions, angles, _ = simulate(model, record, None, advance, source="logged",
                                        damping_ms=damping, delay_ms=delay)
        error = (angles - record.q[:, ARM])[:, 1:4]
        grid.append(dict(delay_ms=delay, damping_ms=damping, fit_rad=rms(error[train]),
                         validation_rad=rms(error[~train]),
                         validation_z_mm=1000 * rms((positions - record.actual)[~train, 2])))
    return sorted(grid, key=lambda entry: entry["fit_rad"])


def experiment(args, advance):
    model = arm_model(args.scene, 1.)
    record = Recording(args.log, model)
    policy = Policy()
    grid = fit(model, record, advance)
    best = grid[0]
    print("Fit:", best, flush=True)
    proxy = dict(delay_ms=best["delay_ms"], damping_ms=best["damping_ms"])
    cases = {"command_replay": dict(source="logged"), "mujoco_pd": dict(servo="sim", delay_ms=0),
             "no_delay": dict(delay_ms=0), "board": {}, "submitted": dict(history="submitted"),
             "rate_only": dict(rate=.3), "prediction": dict(predict_ms=best["delay_ms"])}
    traces = dict(time_s=record.times, measured=record.actual[:, 2], reference=record.tools[:, 2])
    scores = dict(measured=metrics(record.actual, record))
    for name, changes in cases.items():
        positions, _, _ = simulate(model, record, policy, advance, **{**proxy, **changes})
        traces[name] = positions[:, 2]
        scores[name] = metrics(positions, record)
        print(name, scores[name], flush=True)
    _, _, replay = simulate(model, record, policy, advance, source="teacher", **proxy)
    teacher_error = rms(replay - record.command[:, ARM])
    print("Command RMS with recorded encoders (rad):", teacher_error, flush=True)
    matrix = []
    for mass in (.6, 1., 1.5):
        model = arm_model(args.scene, mass)
        for scale, delay in product((.8, 1., 1.2), (best["delay_ms"] - 20, best["delay_ms"], best["delay_ms"] + 20)):
            trial = dict(mass_kg=mass, stiffness_scale=scale, delay_ms=max(0, delay))
            for case in ("board", "rate_only", "prediction"):
                positions, _, _ = simulate(model, record, policy, advance, stiffness=scale,
                                           delay_ms=trial["delay_ms"], damping_ms=best["damping_ms"], **cases[case])
                trial[case] = metrics(positions, record)
            matrix.append(trial)
    results = dict(simulation_only=True, samples=len(record.times), last_sample_s=record.times[-1],
                   source_sha256=hashlib.sha256(args.log.read_bytes()).hexdigest(),
                   fit_first_second=best, command_rms_rad=teacher_error, metrics=scores,
                   cases=cases, sensitivity=matrix, fit_grid=grid)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    np.savetxt(args.output / "height_m.csv", np.column_stack(list(traces.values())),
               header=",".join(traces), comments="", delimiter=",")
    plot(traces, args.output / "comparison.png")


def plot(traces, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, panels = plt.subplots(2, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
    figure.suptitle("VD24  |  R4 handover replay, fixed-base Z1 + recorded B2 observations", fontsize=15)
    for panel in panels:
        panel.grid(alpha=.2)
        panel.set_ylabel("TCP Z in base frame (mm)")
        panel.set_xlim(0, traces["time_s"][-1])
        panel.set_ylim(-720, 180)
    for panel, series in zip(panels, [
        [("measured", "Encoders (FK)", "#174b80"), ("command_replay", "Recorded commands", "#00a287"),
         ("board", "VD24 closed loop", "#ca5023")],
        [("reference", "Startup reference", "#222222"), ("no_delay", "No added lag", "#5875cc"),
         ("rate_only", "Rate only", "#a74d89"), ("prediction", "Idealized prediction", "#008974")],
    ]):
        for name, label, color in series:
            panel.plot(traces["time_s"], 1000 * traces[name], label=label, color=color,
                       linestyle="--" if name == "reference" else "-", linewidth=2)
        panel.legend(loc="upper left", ncol=len(series), frameon=False, fontsize=9)
    panels[1].set_xlabel("Time after R1+Y (s)   |   No ground contact model; not a clearance measurement")
    figure.savefig(output, dpi=145)
    plt.close(figure)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--scene", type=Path, default=ROOT / "outputs/vd24_board/trace/vd13_scene.xml")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with TemporaryDirectory() as folder:
        experiment(args, native_filter(folder))


if __name__ == "__main__":
    main()
