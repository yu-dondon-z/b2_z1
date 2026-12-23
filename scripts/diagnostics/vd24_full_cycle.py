"""Continuous MuJoCo experiment. No hardware transport, operator events simulated."""

from collections import deque
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import numpy as np
import mujoco as mj
import torch
from vd24_balance_sim import Balanced, FINAL, OUT, entry, sim
from vd24_handover import whole_model, STIFFNESS, SCENE, JOINTS
from replay_vd24_arm import (
    LiveControl,
    ReferencePreparation,
    ReferenceUnfoldGuard,
    URDF,
    configure_vd24,
)
from control import LEGS, ARM

DEST = OUT / "video/full"
DT = 0.002
STEP = 0.02


class Plant:
    def __init__(self, record, advance):
        m = self.m = whole_model(SCENE, 1.0, 1.0)
        d = self.d = mj.MjData(m)
        ids = [m.joint(k).id for k in JOINTS]
        self.a = m.jnt_qposadr[ids]
        self.v = m.jnt_dofadr[ids]
        self.motor = np.array([m.actuator(k + "_motor").id for k in JOINTS])
        self.arm = self.motor[ARM]
        self.legs = self.motor[LEGS]
        self.tube = m.geom("link06_collision_0").id
        self.floor = m.geom("tape_ground_contact").id
        self.advance = advance
        # Same constant equilibrium calibration as the balance test.
        calibration = mj.MjData(m)
        calibration.qpos[self.a] = record.q[0]
        mj.mj_forward(m, calibration)
        self.bias = (
            record.q[0, ARM]
            + calibration.qfrc_bias[self.v[ARM]] / STIFFNESS
            - record.command[0, ARM]
        )
        # Manual simulation start with shallower calf flexion for loaded settling.
        prone = np.array(
            [
                0.294,
                -0.285,
                0.286,
                -0.289,
                1.214,
                1.212,
                1.211,
                1.212,
                0.0,
                -2.54,
                -2.54,
                -2.54,
                -2.54,
                0.3,
                -0.3,
                0.0,
                0.0,
                0.0,
            ]
        )
        d.qpos[self.a] = prone
        d.qpos[2] = 0.1174
        mj.mj_forward(m, d)
        self.state = np.r_[prone[ARM], np.zeros(6)]
        self.inputs = np.r_[
            prone[ARM],
            prone[ARM],
            np.zeros(6),
            m.jnt_range[np.array(ids)[ARM]].T.ravel(),
        ]
        self.delay = deque([prone[ARM]] * 6)
        self.prone = prone
        self.frames = []
        self.events = {}
        self.contacts = 0
        self.ticks = 0
        self.gaps = []

    @property
    def now(self):
        return round(self.ticks * DT, 4)

    def sample(self, time):
        d = self.d
        return dict(
            q=d.qpos[self.a],
            qd=d.qvel[self.v],
            gravity_b=-d.body("base_link").xmat[6:9].copy(),
            gyro_b=d.qvel[3:6].copy(),
            tau=d.actuator_force[self.motor].copy(),
            z1_receipt=time,
            b2_receipt=time,
            fault=False,
        )

    def step(self, s, phase):
        if phase not in self.events:
            self.events[phase] = self.now
            print(self.now, phase, "z", round(self.d.qpos[2], 3), flush=True)
        d, m = self.d, self.m
        self.delay.append(s.target[ARM].copy())
        self.inputs[:6] = self.delay.popleft()
        for _ in range(10):
            self.frames.append(d.qpos.copy())
            self.inputs[6:12] = d.qpos[self.a[ARM]]
            self.inputs[12:18] = d.actuator_force[self.arm]
            self.advance(self.state.ctypes.data, self.inputs.ctypes.data, DT)
            d.ctrl[self.arm] = self.state[:6] + self.bias + 0.12 * self.state[6:]
            d.ctrl[self.legs] = (
                s.kp[LEGS] * (s.target[LEGS] - d.qpos[self.a[LEGS]])
                - s.kd[LEGS] * d.qvel[self.v[LEGS]]
            )
            mj.mj_step(m, d)
            axis = d.geom_xmat[self.tube, 8]
            radius, half = m.geom_size[self.tube, :2]
            gap = (
                d.geom_xpos[self.tube, 2]
                - half * abs(axis)
                - radius * np.sqrt(max(0.0, 1 - axis * axis))
            )
            self.gaps.append(float(gap) * 1000)
            if gap < 0.001 and any(
                {c.geom1, c.geom2} == {self.floor, self.tube} for c in d.contact
            ):
                self.contacts += 1
            self.ticks += 1


def prepare(p, policy):
    tool = SimpleNamespace(limits=policy.bounds[ARM])
    policy.preparation = ReferencePreparation(tool)
    e = LiveControl(
        policy, policy.bounds, ReferenceUnfoldGuard(URDF, JOINTS), arm_cycle=True
    )
    configure_vd24(e)
    e.s.target = p.prone.copy()
    for _ in range(80):
        p.step(e.s, "prone")
    print("initial", p.sample(p.now)["q"], flush=True)
    e.start_acquired(p.now, p.sample(p.now))
    for _ in range(1100):
        sample = p.sample(p.now)
        key = "1" if e.mode == "standing" and p.now - e.s.entered >= 1.0 else None
        e.tick(p.now, sample, key=key)
        if e.mode == "held" or e.arm_degraded:
            raise RuntimeError(e.reason)
        if e.preparation.phase == "await_visual":
            return e
        p.step(e.s, e.mode)
    raise RuntimeError((e.mode, e.reason, e.s.message))


def run(folder):
    record = entry.Recording(entry.LOG, entry.arm_model(SCENE, 1.0))
    policy = Balanced("continuous", alpha=FINAL[4])
    p = Plant(record, entry.native_filter(folder))
    ready = prepare(p, policy)
    print("hover", p.sample(p.now)["q"], flush=True)
    prone = ready.s.prone.copy()
    stations, _ = sim.vd22_tape_profile(0.5, 42)
    settings = next(
        x for x in sim.scenarios() if x["group"] == "left" and x["index"] == 0
    )
    cameras = sim.Cameras(sim.detector(), Path(folder), stations, 0.0)
    vision = sim.Vision(cameras, stations, settings, None)
    N = 2300
    replay = copy(record)
    replay.times = np.arange(N) * STEP
    replay.q, replay.qd = np.zeros((N, 18)), np.zeros((N, 18))
    replay.gravity, replay.gyro = np.zeros((N, 3)), np.zeros((N, 3))
    replay.base, replay.tools = np.zeros((N, 3)), np.zeros((N, 7))
    replay.command = ready.s.target[None, :].copy()
    policy.warm = []
    nominal = entry.arm_model(SCENE, 1.0)
    try:
        for j in range(-100, 0):
            obs = p.sample(p.now)
            if vision.due(j * STEP):
                vision.observe(p.d, j * STEP, obs["gravity_b"], obs["q"])
            if j >= -25:
                pos, quat = entry.pose(nominal, obs["q"][ARM])
                if quat @ record.tools[0, 3:] < 0:
                    quat = -quat
                sample = SimpleNamespace(
                    q=obs["q"][None, :],
                    qd=obs["qd"][None, :],
                    gravity=obs["gravity_b"][None, :],
                    gyro=obs["gyro_b"][None, :],
                    command=replay.command,
                    tools=np.r_[pos, quat][None, :],
                )
                policy.warm.append(entry.preview(policy, sample, 1)[0])
            p.step(ready.s, "hover")
        for i, now in enumerate(replay.times):
            obs = p.sample(now)
            replay.q[i], replay.qd[i] = obs["q"], obs["qd"]
            replay.gyro[i], replay.gravity[i] = obs["gyro_b"], obs["gravity_b"]
            if not vision.update(p.d, now, obs["gravity_b"], obs["q"], replay, i):
                raise RuntimeError((now, vision.error))
            if i == 0:
                policy.begin(replay)
                e = policy.engine
                e.s.prone = prone
                e.preparation.tool = ready.preparation.tool
            policy.tick(replay, i, obs["q"][ARM], obs["qd"][ARM], "board")
            p.step(e.s, "tracking")
    finally:
        cameras.renderer.close()
    return finish(p, e, vision, 46.0)


def finish(p, e, vision, duration):
    stop = p.now
    hold = 0
    for j in range(1500):
        now = duration + j * STEP
        obs = p.sample(now)
        down = e.mode == "stopped" and hold >= 60
        e.tick(now, obs, key="9" if j == 0 or down else None, request_down=down)
        if e.mode == "held" or e.arm_degraded:
            raise RuntimeError((e.mode, e.reason))
        if e.mode == "stopped":
            hold = hold + 1 if e.stable(obs) and max(abs(obs["qd"][ARM])) < 0.2 else 0
        p.step(e.s, e.mode)
        if e.mode == "prone_hold":
            break
    else:
        raise RuntimeError((e.mode, e.reason, e.s.message))
    for _ in range(70):
        p.step(e.s, "prone_hold")
    trace = vision.trace
    err = [1000 * abs(r["tcp_y"] - r["line_y"]) for r in trace if r["time_s"] >= 2]
    summary = dict(
        events=p.events,
        duration=p.now,
        tracking_s=duration,
        stop_s=stop,
        min_clearance_mm=min(p.gaps),
        contact_steps=p.contacts,
        p95_mm=float(np.percentile(err, 95)) if err else None,
        end_x=trace[-1]["tcp_x"],
        pairs=vision.seen,
        final_height=float(p.d.qpos[2]),
        end_mode=e.mode,
        mass_kg=1.0,
        arm_lag_ms=120,
        seed=42,
    )
    print(summary)
    np.savez_compressed(
        DEST / "states.npz", q=p.frames, t=np.arange(p.ticks) * DT, gaps=p.gaps
    )
    (DEST / "summary.json").write_text(json.dumps(summary, indent=2))
    (DEST / "trace.json").write_text(json.dumps(trace))
    return p


if __name__ == "__main__":
    torch.set_num_threads(1)
    sim.cv2.setNumThreads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp, torch.inference_mode():
        run(tmp)
