"""MuJoCo plant, recorded vision commands and reproducible sensor timing."""

from collections import deque
from dataclasses import dataclass
from math import sqrt
import json
import sys

import numpy as np
import mujoco as mj

from r5k_sim import ARM, LEGS, JOINTS, INCIDENT, RELEASE, PATHS, engine_for
from supervisor import Cadence
from control import STAND_KP, STAND_KD
from arm_preparation import ReferencePreparation
from live_geometry import ReferenceUnfoldGuard
from vd5_visual_control import quaternion_from_matrix
from vd5_mujoco_control import normalized_lerp_quaternion, quaternion_from_euler_xyz
from vd12_gun_mask import NearClippedEncoderGunMask
from tool_reference import LoadedTool
import vd24_r5j_sim as baseline
from vd24_handover import whole_model, STIFFNESS, SCENE

sys.path[:0] = PATHS
if baseline.replay.BOARD != RELEASE or baseline.full.URDF != RELEASE / "model/robot.urdf":
    raise RuntimeError("wrong handover helpers")

DT = 0.002
FEET = ["FL", "FR", "RL", "RR"]
DEFAULT_STOP = 6.406


@dataclass(frozen=True)
class Case:
    timing: str = "field"
    delay_ms: int = 0
    mass: float = 1.0
    seed: int = 42
    stop_s: float = DEFAULT_STOP
    road: str = "field"
    friction: float = 1.0
    fault: str = ""
    lag_ms: int = 120


class Recorded:
    def __init__(self, pipeline):
        with (INCIDENT / "control.jsonl").open() as stream:
            rows = [json.loads(line) for line in stream]
        start = next(index for index, row in enumerate(rows) if row["mode"] == "tracking")
        self.first = rows[start]
        self.initial = np.array(self.first["q"])
        self.standing = np.array(rows[start - 1]["command"])
        self.offset = np.array(self.first["balance"]["offset_rad"])
        origin = self.first["time"]
        self.times = np.array([row["time"] - origin for row in rows[start:]])
        self.age = np.array([row["time"] - row["b2_receipt"] for row in rows[start:]])
        self.prepared = []
        position, rotation = pipeline.tool.pose(self.initial[ARM])
        first_quat = quaternion_from_matrix(rotation)
        last_quat = quaternion_from_euler_xyz(0.0, np.pi / 2 - 0.45, np.pi)
        if np.dot(first_quat, last_quat) < 0:
            first_quat *= -1.0
        self.initial_pose = np.r_[position, first_quat]
        current = position.copy()
        for index, row in enumerate(rows[start:]):
            if row["mode"] != "tracking":
                break
            status = row["visual_status"]
            fraction = status["startup_blend"] if index else 0.0
            desired = position + fraction * (np.array(status["tool_goal_b"]) - position)
            desired[1] = np.clip(desired[1], -0.08, 0.08)
            diff = desired - current
            current += diff * min(1.0, 0.005 / max(1.0e-10, np.linalg.norm(diff)))
            pose = np.r_[current, normalized_lerp_quaternion(first_quat, last_quat, fraction)]
            base = np.array([0.2, 0.0, status["yaw_rate_rps"]]) * fraction
            self.prepared.append((pose, base, row["vision_capture_age_s"]))
        assert len(self.prepared) == 306

    def visual(self, case, now):
        index = np.searchsorted(self.times, now + 0.001, side="right") - 1
        pose, base, age = self.prepared[min(max(index, 0), len(self.prepared) - 1)]
        if case.road != "field":
            base = base.copy()
            base[2] = {"straight": 0.0, "left": 0.18, "right": -0.18}[case.road] * min(1.0, now / 2.0)
            pose = pose.copy()
            pose[1] = 0.0
        return dict(valid=True, capture_time=now - age, tool_pose_b=pose, base_command_b=base)

    def schedule(self, case):
        maximum = case.stop_s + 9.0
        rng = np.random.default_rng(case.seed)
        if case.timing == "field":
            time = self.times[self.times <= maximum]
            age = self.age[: len(time)]
        elif case.timing == "ideal":
            time = np.arange(0.0, maximum, 0.02)
            age = np.zeros_like(time)
        elif case.timing in ("jitter", "scheduled"):
            timer = Cadence()
            deadlines = []
            os_release = 0.0
            while timer.deadline < maximum:
                begin = max(timer.deadline, os_release) + (rng.uniform(0.0, 0.003) if deadlines else 0.0)
                deadlines.append(begin)
                duration = rng.uniform(0.002, 0.010)
                if rng.random() < 0.08:
                    duration += rng.uniform(0.014, 0.026)
                if case.timing == "scheduled":
                    timer.finish(begin, begin + duration)
                else:
                    os_release = begin + duration
                    timer.deadline += 0.020
                    if os_release - timer.deadline > 0.020:
                        timer.deadline = os_release
            time = np.array(deadlines)
            age = np.random.default_rng(case.seed + 829).uniform(0.001, 0.008, len(time))
        else:
            raise ValueError(case.timing)
        steps = np.rint(time / DT).astype(int)
        sensor = np.rint((time - age) / DT).astype(int)
        if case.fault:
            index = np.searchsorted(steps, round(4.8 / DT))
            if case.fault == "gap":
                steps[index:] += 25
                sensor[index:] += 25
            elif case.fault == "repeat":
                sensor[index] = sensor[index - 1]
            elif case.fault == "stale":
                steps[index:] += 9
                sensor[index + 1 :] += 9
                sensor[index] = steps[index] - 16
            elif case.fault == "brake_gap":
                index = np.searchsorted(steps, round((case.stop_s + 0.12) / DT))
                steps[index:] += 25
                sensor[index:] += 25
            elif case.fault not in ("vision", "impact", "brake_impact", "burst"):
                raise ValueError(case.fault)
        if not (np.all(np.diff(steps) > 0) and np.all(sensor <= steps)):
            raise ValueError("invalid timing trace")
        sensor = np.maximum.accumulate(sensor)
        return steps, sensor


def pipeline():
    pipe = baseline.replay.Policy()
    cfg = json.loads((RELEASE / "profile.json").read_text())
    mask = NearClippedEncoderGunMask(baseline.replay.URDF, near_m=cfg["mask_clip_m"])
    pipe.tool = LoadedTool(mask.link_pose, cfg["tcp_position"], cfg["tcp_rotation"], pipe.bounds[ARM])
    pipe.preparation = ReferencePreparation(pipe.tool)
    return pipe


class Rig:
    """Queue commands by transmit instant. Sample the B2 separately from the actor."""

    def __init__(self, case, advance, model, data, state, inputs, bias):
        self.case, self.advance = case, advance
        self.model, self.data = model, data
        self.arm_state, self.inputs, self.bias = state, inputs, bias
        joints = np.array([model.joint(name).id for name in JOINTS])
        self.pos, self.vel = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.mot = np.array([model.actuator(name + "_motor").id for name in JOINTS])
        self.arm, self.legs = self.mot[ARM], self.mot[LEGS]
        self.leg_pos, self.leg_vel = self.pos[LEGS], self.vel[LEGS]
        self.max_effort = self.model.actuator_forcerange[self.legs, 1]
        self.arm_pos = self.pos[ARM]
        self.tube = model.geom("link06_collision_0").id
        self.radius, self.half = model.geom_size[self.tube, :2]
        self.floor = model.geom("tape_ground_contact").id
        self.feet = [model.geom(name + "_foot_collision_0").id for name in FEET]
        self.joint_ticks = deque()
        self.arm_ticks = deque()
        self.samples = {}
        self.tick = 0
        self.minimum_gap = np.inf
        self.touched = 0
        self.peak_qd = 0.0
        self.max_tilt = 0.0
        self.tip_low = []
        self.foot_z = []
        self.frames = []
        self.save = False
        self.contacts = []
        self.air_start = [None] * 4
        self.max_lift = np.zeros(4)
        self.peak_effort = np.zeros(3)
        self.saturation_steps = 0
        self.speed_by_tick = []
        self.stop_time = None
        self.step_after_stop = 0.0
        self.max_pitch_range = []
        self.z_min = np.inf
        self.last_send = -1
        self.max_command_delay = 0.0
        self.leg_wait = round(case.delay_ms * 0.001 / DT)
        self.arm_wait = round(case.lag_ms * 0.001 / DT)

    @classmethod
    def measured(cls, case, record, advance):
        model = whole_model(SCENE, case.mass, 1.0)
        if abs(model.opt.timestep - DT) > 1.0e-10:
            raise ValueError("unexpected time step")
        floor = model.geom("tape_ground_contact").id
        feet = [model.geom(name + "_foot_collision_0").id for name in FEET]
        model.geom_friction[[floor] + feet, 0] = case.friction
        state = mj.MjData(model)
        joints = np.array([model.joint(name).id for name in JOINTS])
        state.qpos[model.jnt_qposadr[joints]] = record.initial
        state.qpos[2] = 0.52
        normal = np.array(record.first["clearance"]["plane_b"][:3])
        state.qpos[3:7] = np.r_[1.0 + normal[2], normal[1], -normal[0], 0.0]
        state.qpos[3:7] /= np.linalg.norm(state.qpos[3:7])
        state.qvel[model.jnt_dofadr[joints]] = record.first["qd"]
        mj.mj_forward(model, state)
        state.qpos[2] += 0.032 - np.min(state.geom_xpos[feet, 2])
        mj.mj_forward(model, state)
        arm_state = np.r_[record.standing[ARM], np.zeros(6)]
        inputs = np.r_[
            arm_state[:6],
            record.initial[ARM],
            state.qfrc_bias[model.jnt_dofadr[joints[ARM]]],
            model.jnt_range[joints[ARM]].T.ravel(),
        ]
        bias = inputs[6:12] + inputs[12:18] / STIFFNESS - arm_state[:6]
        rig = cls(case, advance, model, state, arm_state, inputs, bias)
        rig.active = (record.standing[LEGS].copy(), STAND_KP[LEGS], STAND_KD[LEGS])
        return rig

    def issue(self, cmd):
        if self.tick <= self.last_send:
            raise ValueError("back-to-back transmissions")
        self.last_send = self.tick
        delay = self.leg_wait
        if self.case.fault == "burst" and 4.8 <= self.tick * DT < 5.1:
            delay += 10
        arrival = self.tick + delay
        if self.joint_ticks:
            arrival = max(arrival, self.joint_ticks[-1][0])
        self.max_command_delay = max(self.max_command_delay, (arrival - self.tick) * DT)
        self.joint_ticks.append((arrival, (cmd["q"][LEGS], cmd["leg_kp"][LEGS], cmd["leg_kd"][LEGS])))
        self.arm_ticks.append((self.tick + self.arm_wait, cmd["q"][ARM]))

    def capture(self, tick):
        state = self.data
        matrix = np.empty(9)
        mj.mju_quat2Mat(matrix, state.qpos[3:7])
        return dict(
            q=state.qpos[self.pos].copy(),
            qd=state.qvel[self.vel].copy(),
            gyro_b=state.qvel[3:6].copy(),
            gravity_b=-matrix[6:9],
            tau=state.actuator_force[self.mot].copy(),
            fault=False,
            b2_receipt=tick * DT,
            z1_receipt=tick * DT,
        )

    def sample(self, tick, sense):
        while self.tick < tick:
            self.physics()
            if self.tick in self.sample_at:
                self.samples[self.tick] = self.capture(self.tick)
        if sense <= 0:
            obs = self.capture(sense)
        else:
            obs = dict(self.samples[sense])
        obs["q"] = obs["q"].copy()
        obs["qd"] = obs["qd"].copy()
        obs["q"][ARM] = self.data.qpos[self.arm_pos]
        obs["qd"][ARM] = self.data.qvel[self.vel[ARM]]
        obs["z1_receipt"] = tick * DT
        return obs

    def physics(self):
        state, model = self.data, self.model
        while self.joint_ticks and self.joint_ticks[0][0] <= self.tick:
            _, self.active = self.joint_ticks.popleft()
        while self.arm_ticks and self.arm_ticks[0][0] <= self.tick:
            self.inputs[:6] = self.arm_ticks.popleft()[1]
        target, kp, kd = self.active
        self.inputs[6:12] = state.qpos[self.arm_pos]
        self.inputs[12:18] = state.actuator_force[self.arm]
        self.advance(self.arm_state.ctypes.data, self.inputs.ctypes.data, DT)
        state.ctrl[self.arm] = self.arm_state[:6] + self.bias + 0.12 * self.arm_state[6:]
        state.ctrl[self.legs] = kp * (target - state.qpos[self.leg_pos]) - kd * state.qvel[self.leg_vel]
        if self.save:
            self.frames.append(state.qpos.copy())
        mj.mj_step(model, state)
        torques = np.abs(state.actuator_force[self.legs])
        self.peak_effort = np.maximum(self.peak_effort, torques.reshape(3, 4).max(axis=1))
        self.saturation_steps += int(np.any(torques >= self.max_effort - 1.0e-6))
        now = self.tick * DT
        axis = state.geom_xmat[self.tube, 8]
        clearance = (
            state.geom_xpos[self.tube, 2]
            - self.half * abs(axis)
            - self.radius * sqrt(max(0.0, 1.0 - axis * axis))
        )
        self.minimum_gap = min(self.minimum_gap, clearance)
        if clearance < 0.001 and any(
            {contact.geom1, contact.geom2} == {self.floor, self.tube} for contact in state.contact
        ):
            self.touched += 1
        peak = float(np.max(abs(state.qvel[self.leg_vel])))
        self.peak_qd = max(peak, self.peak_qd)
        if self.stop_time is not None:
            self.step_after_stop = max(self.step_after_stop, peak)
            if now - self.stop_time < 1.5:
                self.max_pitch_range.append(float(state.body("base_link").xmat[6]))
        self.z_min = min(self.z_min, state.qpos[2])
        self.speed_by_tick.append(peak)
        if self.save:
            self.tip_low.append(clearance)
        heights = state.geom_xpos[self.feet, 2] - 0.032
        self.max_lift = np.maximum(self.max_lift, heights)
        if self.tick % 5 == 0:
            self.foot_z.append(heights.copy())
        for index, height in enumerate(heights):
            if height > 0.010 and self.air_start[index] is None:
                self.air_start[index] = now
            if self.air_start[index] is not None and height <= 0.001:
                self.contacts.append((now, index, now - self.air_start[index]))
                self.air_start[index] = None
        self.tick += 1


def measured_engine(pipe, record, settings):
    pipe.preparation = ReferencePreparation(pipe.tool)
    guard = ReferenceUnfoldGuard(baseline.replay.URDF, JOINTS)
    engine = engine_for(pipe, guard, settings)
    engine.acquired = True
    engine.last = -0.020
    engine.s.target = record.standing.copy()
    engine.s.kp, engine.s.kd = STAND_KP.copy(), STAND_KD.copy()
    engine.balance.offset = record.offset.copy()
    engine.balance.ready = True
    engine.balance.last = 0.0
    engine._enter_tracking(
        0.0,
        record.initial,
        dict(b2_receipt=-record.age[0], qd=np.array(record.first["qd"])),
        dict(tool_pose_b=record.initial_pose),
    )
    return engine
