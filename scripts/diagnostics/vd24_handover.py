"""Simulation-only VD24 assisted entry. Never imports the PC4 transport."""
import argparse
from copy import copy
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from replay_vd24_arm import (
    ARM, JOINTS, ROOT, Policy, Recording, arm_model, load_filter, metrics, native_filter, rms, simulate,
)
from control import LEGS, STAND_KD, STAND_KP
from vd5_mujoco_control import normalized_lerp_quaternion, quaternion_matrix, startup_fraction


SCENE = ROOT / "outputs/vd24_board/trace/vd13_scene.xml"
STIFFNESS = np.array([220., 320., 370., 210., 150., 100.])


def coordinated_step(previous, goal, max_step):
    delta = goal - previous
    return previous + delta * min(1., max_step / max(1e-12, np.max(abs(delta))))


class Handover(Policy):
    def __init__(self, scene, lead=.17):
        super().__init__()
        self.nominal = arm_model(scene, 1.)
        self.arm = mujoco.MjData(self.nominal)
        self.jacobian = np.zeros((6, 6))
        self.lead = lead
        self.limit = .48
        self.radius = .005
        self.rot = .025

    def begin(self, record):
        super().begin(record)
        self.arm.qpos[:] = record.q[0, ARM]
        mujoco.mj_forward(self.nominal, self.arm)
        self.gravity0 = self.arm.qfrc_bias.copy()
        self.offset = record.command[0, ARM] - self.arm.qpos
        self.sent = record.command[0, ARM].copy()
        self.last_pose = record.tools[0, :3].copy()
        self.speed = np.zeros(3)

    def guide(self, pose_ref, elapsed):
        position = pose_ref[:3]
        rotation = quaternion_matrix(pose_ref[3:])
        self.speed += (position - self.last_pose - self.speed * elapsed) / (.045 + elapsed)
        self.last_pose = position.copy()
        goal = position + self.lead * self.speed
        for _ in range(3):
            mujoco.mj_forward(self.nominal, self.arm)
            site = self.arm.site("tool_tcp")
            attitude = Rotation.from_matrix(rotation @ site.xmat.reshape(3, 3).T).as_rotvec()
            error = np.r_[goal - site.xpos, self.rot * attitude]
            mujoco.mj_jacSite(self.nominal, self.arm, self.jacobian[:3], self.jacobian[3:], site.id)
            self.jacobian[3:] *= self.rot
            normal = self.jacobian.T @ self.jacobian + .025**2 * np.eye(6)
            delta = np.linalg.solve(normal, self.jacobian.T @ error)
            self.arm.qpos[:] = np.clip(self.arm.qpos + delta, *self.nominal.jnt_range.T)
        mujoco.mj_forward(self.nominal, self.arm)
        gravity = (self.arm.qfrc_bias - self.gravity0) / STIFFNESS
        return self.arm.qpos + self.offset + gravity

    def tick(self, record, index, angles, speeds, history):
        now = record.times[index]
        elapsed = now - record.times[index - 1] if index else 0.
        guide = self.guide(record.tools[index], elapsed)
        requested = super().tick(record, index, angles, speeds, history)
        weight = startup_fraction(max(0., now - .7), .8)
        residual = requested - guide
        residual *= min(1., self.radius / max(np.linalg.norm(self.jacobian[:3] @ residual), 1e-9),
                        .025 / max(np.max(abs(residual)), 1e-9))
        goal = guide + weight * residual
        step = self.limit * min(elapsed, .02)
        goal = np.clip(goal, *self.nominal.jnt_range.T)
        self.sent = coordinated_step(self.sent, goal, step)
        candidate = self.engine.s.target.copy()
        candidate[ARM] = self.sent
        self.engine.check_target(candidate)
        sample = dict(q=record.q[index].copy(), qd=record.qd[index].copy(),
                      gravity_b=record.gravity[index], b2_receipt=now)
        sample["q"][ARM], sample["qd"][ARM] = angles, speeds
        if not self.engine.guard(candidate, sample):
            raise RuntimeError("Assisted arm reference rejected")
        self.engine.s.target[ARM] = self.sent
        self.previous[ARM] = (self.sent - self.q0[ARM]) / .25
        return self.sent.copy()


def whole_model(scene, mass, stiffness):
    source = ET.parse(scene)
    xml = ET.Element("mujoco")
    for tag in ("compiler", "option", "default", "worldbody", "actuator"):
        xml.append(source.find(tag))
    world = xml.find("worldbody")
    for parent in world.iter():
        for child in list(parent):
            if child.tag in ("camera", "light") or (child.tag == "geom" and child.get("group") != "3"):
                parent.remove(child)
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    arm = arm_model(scene, mass)
    link = model.body("link06")
    for key in ("mass", "ipos", "inertia", "iquat"):
        getattr(link, key)[:] = getattr(arm.body("link06"), key)
    model.opt.timestep = .002
    model.actuator_gainprm[-6:, 0] = STIFFNESS * stiffness
    model.actuator_biasprm[-6:, 1] = -STIFFNESS * stiffness
    model.actuator_biasprm[-6:, 2] = -.12 * STIFFNESS * stiffness
    model.actuator_forcerange[-6:] = arm.actuator_forcerange
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return model


def whole_trial(scene, record, policy, advance, mass, scale, delay_ms, stop_s, lift=False, vision=None):
    model = whole_model(scene, mass, scale)
    data = mujoco.MjData(model)
    joints = np.array([model.joint(name).id for name in JOINTS])
    motors = np.array([model.actuator(name + "_motor").id for name in JOINTS])
    np.testing.assert_array_equal(motors[ARM], np.arange(12, 18))
    qaddr = model.jnt_qposadr[joints]
    vaddr = model.jnt_dofadr[joints]
    data.qpos[qaddr] = record.q[0]
    data.qpos[2] = .52
    mujoco.mj_forward(model, data)
    feet = [model.geom(name + "_foot_collision_0").id for name in ("FL", "FR", "RL", "RR")]
    data.qpos[2] += .032 - np.min(data.geom_xpos[feet, 2])
    mujoco.mj_forward(model, data)
    replay = copy(record)
    for key in ("q", "qd", "gravity", "gyro"):
        setattr(replay, key, getattr(record, key).copy())
    previous = record.command[0]
    state = np.r_[previous[ARM], np.zeros(6)]
    inputs = np.r_[previous[ARM], data.qpos[qaddr[ARM]], data.qfrc_bias[vaddr[ARM]],
                   model.jnt_range[joints[ARM]].T.ravel()]
    bias = inputs[6:12] + inputs[12:18] / (STIFFNESS * scale) - state[:6]
    step = model.opt.timestep
    intervals = np.r_[record.times[record.times < stop_s], stop_s + np.arange(0., 9.001, .02)]
    history = [previous[ARM].copy()]
    timestamps = np.r_[-1., intervals]
    clearance = []
    tube = model.geom("link06_collision_0").id
    floor = model.geom("tape_ground_contact").id if vision is not None else None
    first_contact = None
    auto_brake = None
    radius, half = model.geom_size[tube, :2]
    request_kp, request_kd = STAND_KP, STAND_KD
    origin = None
    max_tilt = 0.
    drift = 0.
    tracking_error = []
    stopped = False
    data.time = -.5 if vision is None else -2.
    settled = None
    failure = None
    for index, now in enumerate(intervals):
        while data.time + step / 2 < now:
            past = np.searchsorted(timestamps, data.time - delay_ms / 1000, side="right") - 1
            inputs[:6] = history[max(0, past)]
            inputs[6:12] = data.qpos[qaddr[ARM]]
            inputs[12:18] = data.actuator_force[motors[ARM]]
            advance(state.ctypes.data, inputs.ctypes.data, step)
            data.ctrl[motors[ARM]] = state[:6] + bias + .12 * state[6:]
            data.ctrl[motors[LEGS]] = (request_kp[LEGS] * (previous[LEGS] - data.qpos[qaddr[LEGS]])
                                        - request_kd[LEGS] * data.qvel[vaddr[LEGS]])
            mujoco.mj_step(model, data)
            if vision is not None and data.time < -.001 and vision.due(data.time):
                vision.observe(data, data.time, -data.body("base_link").xmat[6:9], data.qpos[qaddr])
            if data.time >= 0:
                axis = data.geom_xmat[tube, 8]
                gap = data.geom_xpos[tube, 2] - half * abs(axis) - radius * np.sqrt(max(0., 1. - axis**2))
                clearance.append((data.time, gap))
                if floor is not None and first_contact is None and gap <= .001:
                    for contact in data.contact:
                        if {contact.geom1, contact.geom2} == {floor, tube}:
                            first_contact = float(data.time)
                            break
        angles = data.qpos[qaddr]
        speeds = data.qvel[vaddr]
        gravity = -data.body("base_link").xmat[6:9].copy()
        gyro = data.qvel[3:6].copy()
        if vision is not None and now < stop_s:
            if not vision.update(data, now, gravity, angles, replay, index):
                if origin is None:
                    return dict(failure="not_ready", settled=False, min_mm=None, stop_s=None)
                stop_s = now
        if origin is None:
            origin = data.qpos[:2].copy()
            replay.q[0] = angles
            policy.begin(replay)
            engine = policy.engine
        max_tilt = max(max_tilt, np.degrees(np.arccos(np.clip(-gravity[2], -1., 1.))))
        drift = max(drift, np.linalg.norm(data.qpos[:2] - origin))
        if now < stop_s:
            replay.q[index], replay.qd[index] = angles, speeds
            replay.gravity[index], replay.gyro[index] = gravity, gyro
            base = data.body("base_link")
            tcp = base.xmat.reshape(3, 3).T @ (data.site("tool_tcp").xpos - base.xpos)
            tracking_error.append(1000 * (tcp - record.tools[index, :3]))
            try:
                policy.tick(replay, index, angles[ARM], speeds[ARM], "board")
            except RuntimeError as error:
                if vision is not None and engine.mode == "braking" and not engine.arm_degraded:
                    auto_brake = stop_s = now
                    stopped = True
                else:
                    failure = str(error)
                    break
        else:
            sample = dict(q=angles, qd=speeds, gravity_b=gravity, gyro_b=gyro,
                          z1_receipt=now, b2_receipt=now, fault=False)
            if lift:
                engine.arm_obs_decoupled = True
            if lift and stopped and engine.mode == "braking":
                goal = record.command[0, ARM]
                engine.s.brake_arm_target = coordinated_step(previous[ARM], goal, .48 * .02)
            engine.tick(now, sample, key=None if stopped else "9")
            stopped = True
            if engine.mode not in ("braking", "return_stand", "stopped") or engine.arm_degraded:
                failure = engine.reason or engine.mode
                break
            if engine.mode == "stopped":
                calm = np.max(abs(speeds)) < .2 and np.linalg.norm(gyro) < .12 and gravity[2] < -.92
                if not calm:
                    settled = None
                elif settled is None:
                    settled = now
                elif now - settled >= .5:
                    break
        previous = engine.s.target.copy()
        request_kp, request_kd = engine.s.kp, engine.s.kd
        history.append(previous[ARM])
    if not clearance:
        return dict(failure=failure or "no physics samples", settled=False, min_mm=None, stop_s=None)
    stamps, heights = np.array(clearance).T
    heights *= 1000
    after = heights[stamps >= stop_s]
    diagnostics = (dict(first_contact_s=first_contact, min_time_s=float(stamps[np.argmin(heights)]),
                        auto_brake_s=auto_brake) if vision is not None else {})
    return dict(stop_s=stop_s, min_mm=float(min(heights)), before_stop_mm=float(min(heights[stamps < stop_s])),
                tracking_rms_mm=np.sqrt(np.mean(np.square(tracking_error), axis=0)).tolist(),
                after_stop_mm=float(min(after)) if len(after) else None,
                drop_after_stop_mm=float(after[0] - min(after)) if len(after) else None,
                max_tilt_deg=float(max_tilt), max_base_travel_m=float(drift), final_mode=engine.mode,
                settled=bool(settled is not None and now - settled >= .5 and not failure),
                duration_s=float(now), failure=failure, **diagnostics)


def continued(record, end_s):
    extension = copy(record)
    extra = np.arange(1.70, end_s - 1.e-6, .02)
    extension.times = np.r_[record.times, extra]
    for key in ("q", "qd", "gyro", "gravity"):
        values = getattr(record, key)
        setattr(extension, key, np.vstack((values, np.repeat(values[-1:], len(extra), axis=0))))
    extension.base = list(record.base)
    current = record.tools[-1, :3].copy()
    tools = list(record.tools)
    for stamp in extra:
        blend = startup_fraction(stamp)
        goal = record.initial + blend * (record.last_goal - record.initial)
        delta = goal - current
        current += delta * min(1., .005 / max(np.linalg.norm(delta), 1.e-12))
        extension.base.append(record.last_base * blend)
        tools.append(np.r_[current, normalized_lerp_quaternion(record.tools[0, 3:], record.final_quat, blend)])
    extension.tools = np.array(tools)
    return extension


@torch.inference_mode()
def run_case(job):
    torch.set_num_threads(1)
    record, folder, mass, scale, delay = job
    advance = load_filter(folder)
    model = arm_model(SCENE, mass)
    policy = Policy()
    assisted = Handover(SCENE)
    cases = [("board", policy, 1.), ("assisted", assisted, 1.)]
    nominal = (mass, scale, delay) == (1., 1., 120)
    if nominal:
        cases.extend([("rate_only", policy, .3), ("no_lead", Handover(SCENE, lead=0.), 1.)])
    trial = dict(mass_kg=mass, stiffness_scale=scale, delay_ms=delay)
    for key, controller, rate in cases:
        positions, angles, commands = simulate(model, record, controller, advance, stiffness=scale,
                                                delay_ms=delay, damping_ms=120, rate=rate)
        error = 1000 * (positions - record.tools[:, :3])
        trial[key] = dict(metrics(positions, record), x_rms_mm=rms(error[:, 0]), y_rms_mm=rms(error[:, 1]),
                          peak_rate=float(np.max(abs(np.diff(commands, axis=0) / np.diff(record.times)[:, None]))))
        if nominal:
            trial[key]["height_mm"] = (positions[:, 2] * 1000).tolist()
    trial["brake"] = whole_trial(SCENE, record, assisted, advance, mass, scale, delay, 1.7, lift=True)
    trial["synthetic"] = whole_trial(SCENE, continued(record, 5.), assisted, advance, mass, scale, delay, 5., lift=True)
    if nominal:
        trial["early_stops"] = [whole_trial(SCENE, record, assisted, advance, mass, scale, delay, stop, lift=True)
                                for stop in (.5, 1., 1.4)]
        trial["original_stop"] = whole_trial(SCENE, record, assisted, advance, mass, scale, delay, 1.7)
    return trial


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = arm_model(SCENE, 1.)
    record = Recording(args.log, model)
    if not 1.65 < record.times[-1] < 1.7:
        raise ValueError("Expected R4 handover log ending at the 1.7 s stop")
    grid = list(product((.6, 1., 1.5), (.8, 1., 1.2), (100, 120, 140)))
    with TemporaryDirectory() as folder:
        native_filter(folder)
        with get_context("spawn").Pool(args.jobs) as pool:
            cases = list(pool.imap(run_case, [(record, folder, *params) for params in grid]))
    result = dict(simulation_only=True, time_s=record.times.tolist(), reference_mm=(record.tools[:, 2]*1000).tolist(),
                  measured_mm=(record.actual[:, 2]*1000).tolist(), trials=cases)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "handover.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Cases:", len(cases), "settled:", sum(row["brake"]["settled"] for row in cases),
          "min clearance:", min(row["brake"]["min_mm"] for row in cases))


if __name__ == "__main__":
    main()

