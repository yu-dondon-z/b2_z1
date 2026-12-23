"""R5j simulation extension. This module never imports a motor transport."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from supervisor import Supervisor

ROOT = Path(__file__).resolve().parents[3]
RELEASE = ROOT / "releases/vd24_pc4_20261218_r5j"
OUT = ROOT / "outputs/vd24_board/r5k_sim_20261220"
INCIDENT = ROOT / "outputs/vd24_board/r5j/gait_20261220_140523_1dz17I"
PATHS = [
    str(RELEASE),
    str(RELEASE / "python"),
    str(RELEASE / "python/vision"),
    str(ROOT / "scripts/diagnostics"),
]
sys.path[:0] = PATHS

import live_control
import control
from control import LEGS, ARM, JOINTS, Session, blend
from live_control import LiveControl, mirror_action18, mirror_observation70
from vd24_board import configure_vd24
from vd24_balance import install

__all__ = [
    "ARM",
    "LEGS",
    "JOINTS",
    "INCIDENT",
    "ROOT",
    "OUT",
    "RELEASE",
    "PATHS",
    "verify_inputs",
    "engine_for",
    "GaitControl",
    "GaitSession",
    "PairedPolicy",
]

if Path(live_control.__file__).parent != RELEASE or Path(control.__file__).parents[1] != RELEASE:
    raise ImportError("Run the R5j simulator in its own Python process")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inputs():
    manifest = json.loads((RELEASE / "sha256.json").read_text())
    failed = [name for name, digest in manifest.items() if checksum(RELEASE / name) != digest]
    if failed:
        raise ValueError(f"R5j changed: {failed}")
    if checksum(RELEASE / "sha256.json") != "f78ab64c7c2851005888b27effa298bfce52ea0cf17ae6ea7947630325ecf8bf":
        raise ValueError("Simulator fixture manifest changed")
    return {"simulation_only": True, "verified_files": len(manifest),
            "manifest": checksum(RELEASE / "sha256.json"), "policy": manifest["policy.pt"]}


class PairedPolicy:
    """Retain paired inference in the single-inference branch used on braking."""

    def __init__(self, source):
        self.source = source

    def __getattr__(self, name):
        return getattr(self.source, name)

    @property
    def previous(self):
        return self.source.previous

    @previous.setter
    def previous(self, action):
        self.source.previous = action

    def infer(self, observation):
        original, reflected = self.source.infer_batch(
            np.stack([observation, mirror_observation70(observation)])
        )
        action = 0.5 * (np.asarray(original, dtype=float) + mirror_action18(reflected))
        return action, self.source.q0 + 0.25 * action


class GaitSession(Session):
    def __init__(self, base, monitor):
        super().__init__()
        for name in (
            "return_stand_tol",
            "return_stand_hip_tol",
            "ramp_stand_gains_on_getup",
            "return_stand_torque_equiv",
            "policy_entry_torque_equiv",
        ):
            setattr(self, name, getattr(base, name))
        self.monitor = monitor
        self.yaw_scale = 1.0
        self.unlimited = None

    def transition(self, mode, now, message):
        if mode == "braking" and self.mode == "tracking" and self.monitor.cfg.yaw_continuity:
            self.brake_velocity[2] *= self.yaw_scale
        super().transition(mode, now, message)

    def advance(self, now, q, qd, omega, gravity, dt=0.02):
        if self.mode == "braking":
            dt = min(0.05, self.monitor.elapsed)
            if now - self.entered > 1.0 and np.max(np.abs(qd[LEGS])) > 1.5:
                self.monitor.trip(now, "continued_motion")
        return super().advance(now, q, qd, omega, gravity, dt)

    def support(self, now):
        cfg = self.monitor.cfg
        if self.mode != "braking" or (self.monitor.reason is None and not cfg.support_on_stop):
            return 0.0
        onset = self.entered if cfg.support_on_stop else max(self.entered, self.monitor.tripped)
        since = now - onset
        return blend(0.0, 1.0, (since - cfg.support_delay) / cfg.support_duration)

    def policy_gains(self, now):
        super().policy_gains(now)
        factor = self.support(now) * self.monitor.cfg.support_fraction
        if factor > 0:
            self.kp[LEGS] += factor * (self.policy_entry_kp[LEGS] - self.kp[LEGS])
            self.kd[LEGS] += factor * (self.policy_entry_kd[LEGS] - self.kd[LEGS])
        return self.kp, self.kd

    def actor_target(self, target, now, *, leg_bounds=None):
        prior = self.target[LEGS].copy()
        submitted = super().actor_target(target, now, leg_bounds=leg_bounds)
        self.unlimited = submitted[LEGS].copy()
        requested = self.unlimited
        factor = self.support(now)
        if factor > 0:
            kp, _ = self.policy_gains(now)
            anchor = self.policy_entry_q[LEGS] + self.policy_entry_tau / np.maximum(kp[LEGS], 100.0)
            anchor = np.clip(anchor, self.entry_target[LEGS] - 0.45, self.entry_target[LEGS] + 0.45)
            anchor = np.clip(anchor, leg_bounds[:, 0], leg_bounds[:, 1])
            requested = (1.0 - factor) * requested + factor * anchor
        submitted[LEGS] = self.monitor.apply(now, prior, requested, self.mode == "braking")
        if self.monitor.reason is not None and self.mode == "tracking":
            self.event("stop", now, self.policy_entry_q)
        return submitted


class GaitControl(LiveControl):
    """An isolated VD24-ARM simulator retaining the original health and clearance checks."""

    def __init__(self, pipeline, bounds, guard, settings):
        source = PairedPolicy(pipeline) if settings.paired_braking else pipeline
        super().__init__(source, bounds, guard, arm_cycle=True)
        self.monitor = Supervisor(settings)
        self.s = GaitSession(self.s, self.monitor)
        self.stop_source = None

    def _enter_tracking(self, now, q, sensor, visual):
        if self.monitor.reason is not None:
            raise ValueError("latched gait fault")
        self.monitor.reset()
        self.stop_source = None
        if self.last == now:
            self.monitor.sense(now, sensor["b2_receipt"], sensor["qd"][LEGS])
        super()._enter_tracking(now, q, sensor, visual)

    def tick(self, now, sensor, *, key=None, visual=None, request_down=False):
        before = self.mode
        requested_stop = key == "9"
        if self.monitor.reason is not None and key == "2":
            key = None
        if before in ("tracking", "braking"):
            try:
                self.monitor.sense(now, sensor["b2_receipt"], sensor["qd"][LEGS])
            except ValueError as exc:
                self.hold(self.last, str(exc))
                raise
            self.s.yaw_scale = self.balance.yaw_scale
            if self.monitor.reason and before == "tracking":
                key = "9"
        command = super().tick(now, sensor, key=key, visual=visual, request_down=request_down)
        if self.mode in ("tracking", "braking"):
            applied = (self.s.target[LEGS] - self.pipe.q0[LEGS]) / 0.25
            self.pipe.previous[LEGS] += self.monitor.cfg.feedback * (applied - self.pipe.previous[LEGS])
        if self.mode == "braking" and before != "braking":
            self.brake_start = now
            self.stop_source = "X" if requested_stop else self.monitor.reason or "R5j stop"
        return command


def engine_for(pipe, guard, settings):
    if settings is None:
        engine = LiveControl(pipe, pipe.bounds.copy(), guard, arm_cycle=True)
    else:
        engine = GaitControl(pipe, pipe.bounds.copy(), guard, settings)
    configure_vd24(engine)
    install(engine)
    return engine
