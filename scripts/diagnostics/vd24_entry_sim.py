"""MuJoCo-only VD24 handoff. No actuator or network interface."""

import argparse
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from multiprocessing import get_context
import json
import numpy as np
import torch
from vd24_handover import SCENE, continued, whole_trial, coordinated_step
from replay_vd24_arm import (
    ROOT,
    ARM,
    Policy,
    Recording,
    arm_model,
    native_filter,
    simulate,
    metrics,
    pose,
)
from live_control import build_actor_observation, mirror_action18, mirror_observation70
from control import blend

LOG = ROOT / "outputs/vd24_board/m5k6buqp.YQ9BSg/window.jsonl"
OUT = ROOT / "outputs/vd24_entry_sim"


def preview(policy, record, frames=25):
    """Frozen observation probe, seeded from the last actual standing command."""
    hold = record.command[0]
    last = (hold - policy.q0) / 0.25
    obs = build_actor_observation(
        np.zeros(3),
        record.tools[0],
        record.gyro[0],
        record.gravity[0],
        record.q[0],
        record.qd[0],
        policy.q0,
        last,
    )
    rows = []
    for _ in range(frames):
        a, b = policy.infer_batch(np.stack([obs, mirror_observation70(obs)]))
        rows.append((policy.q0 + 0.125 * (a + mirror_action18(b)) - hold)[ARM])
    return np.array(rows)


class Entry(Policy):
    def __init__(self, mode="aligned", alpha=0.04, rate=0.5, fade=3.0, budget=0.08):
        super().__init__()
        self.mode, self.alpha, self.rate = mode, alpha, rate
        self.fade, self.budget = fade, budget

    def begin(self, record):
        super().begin(record)
        if self.mode == "symmetric":
            self.engine.entry_mirror_full_s = 2.0
            self.engine.entry_mirror_end_s = 3.0
        if self.mode in ("continuous", "slowback", "hold"):
            original_tick = self.engine.tick

            def keep_history(*args, **kw):
                command = original_tick(*args, **kw)
                if self.engine.mode == "braking":
                    self.previous[ARM] = (command["q"][ARM] - self.q0[ARM]) / 0.25
                return command

            self.engine.tick = keep_history
        self.origin = record.q[0, ARM].copy()
        self.hold = record.command[0, ARM].copy()
        self.rows = []
        self.session = self.engine.s
        self.original = self.session.actor_target
        self.probe = (
            np.array(self.warm) if hasattr(self, "warm") else preview(self, record, 1)
        )
        self.offset = np.median(self.probe, axis=0)
        if self.mode != "R4":
            if (
                not np.all(np.isfinite(self.probe))
                or np.max(np.abs(self.offset)) > 0.65
                or np.max(np.ptp(self.probe, axis=0)) > 0.04
            ):
                raise ValueError("unstable preview")
            self.previous = (record.command[0] - self.q0) / 0.25
            self.session.actor_target = self.submit

    def tick(self, record, index, angles, speeds, history):
        self.q = angles.copy()
        result = super().tick(
            record,
            index,
            angles,
            speeds,
            "board" if self.mode in ("R4", "history") else "submitted",
        )
        self.rows.append(
            [record.times[index], *result, *self.q, *record.tools[index, :3]]
        )
        return result

    def submit(self, target, now, **kw):
        s = self.session
        prior = s.target[ARM].copy()
        dt = np.clip(now - (s.arm_reference_time or s.policy_started), 0.0, 0.02)
        ref = self.original(target, now, **kw)
        if s.mode != "tracking":
            if (
                self.mode
                in ("retreat", "steady", "symmetric", "continuous", "slowback")
                and s.mode == "braking"
            ):
                s.brake_arm_target = coordinated_step(
                    prior, self.hold, (0.24 if self.mode == "slowback" else 0.48) * dt
                )
                ref[ARM] = s.brake_arm_target
            if self.mode in ("return", "history") and s.mode == "braking" and self.rows:
                # Retrace accepted references during brake, never accelerate the arm.
                if not hasattr(self, "back"):
                    self.back = len(self.rows) - 1
                goal = np.array(self.rows[self.back][1:7])
                s.brake_arm_target = coordinated_step(prior, goal, 0.5 * dt)
                if np.max(abs(goal - s.brake_arm_target)) < 1e-8:
                    self.back = max(0, self.back - 1)
                ref[ARM] = s.brake_arm_target
            return ref
        t = now - s.policy_started
        bias = self.offset * (1.0 - blend(0.0, 1.0, t / self.fade))
        delta = target[ARM] - bias - prior
        if self.mode == "steady":
            delta[3:] *= 0.5
        pending = (prior - self.hold) - (self.q - self.origin)
        increase = np.maximum(0.0, np.sign(delta) * pending)
        room = np.maximum(0.0, self.budget - increase)
        scale = np.min(np.minimum(dt * self.rate, room) / np.maximum(abs(delta), 1e-10))
        ref[ARM] = prior + min(self.alpha, scale) * delta
        return ref


def scan():
    model = arm_model(SCENE, 1.0)
    record = Recording(LOG, model)
    ext = continued(record, 4.0)
    results = []
    with TemporaryDirectory() as folder:
        advance = native_filter(folder)
        from itertools import product

        for alpha, rate, fade, budget in product(
            (0.02, 0.04, 0.06, 0.1), (0.3, 0.5), (1.0, 2.0, 3.0), (0.04, 0.08)
        ):
            p = Entry("aligned", alpha, rate, fade, budget)
            xyz, q, c = simulate(model, ext, p, advance, delay_ms=120, damping_ms=120)
            r = metrics(xyz[:85], record)
            z = (xyz - ext.tools[:, :3]) * 1000
            row = [
                alpha,
                rate,
                fade,
                budget,
                r["rebound_mm"],
                r["end_error_mm"],
                np.ptp(z[125:, 2]),
                np.mean(z[125:, 2]),
                np.mean(z[125:, 1]),
                np.mean(z[125:, 0]),
                np.max(abs(c[-1] - c[0])),
            ]
            results.append(row)
    np.savetxt(OUT / "scan.csv", results, delimiter=",", fmt="%.5f")
    print("offset", p.offset)
    for row in sorted(results, key=lambda x: np.linalg.norm(x[4:10]))[:10]:
        print(np.round(row, 3))


def trial(pipe, record, advance, mode, index, duration, folder, alpha=0.04, fade=3.0):
    import vd24_dynamic as sim

    params = next(
        p for p in sim.scenarios() if p["index"] == index and p["group"] == "straight"
    )
    params.update(mode=mode, duration=duration, alpha=alpha, fade=fade)
    stations, _ = sim.vd22_tape_profile(0.0, params["seed"])
    controller = Entry(mode, alpha=alpha, fade=fade)
    controller.model = arm_model(SCENE, 1.0)
    replay = copy(record)
    replay.times = np.arange(0.0, duration, 0.02)
    n = len(replay.times)
    replay.tools = np.zeros((n, 7))
    replay.base = np.zeros((n, 3))
    replay.q, replay.qd = (
        np.tile(source[0], (n, 1)) for source in (record.q, record.qd)
    )
    replay.gravity = np.zeros((n, 3))
    replay.gyro = np.zeros((n, 3))
    controller.warm = []
    if folder.parent.name in ("test", "timing"):
        params["mass"], params["arm_lag"] = [
            (1.0, 120),
            (0.6, 100),
            (1.5, 140),
            (0.8, 120),
            (1.2, 100),
            (1.0, 140),
            (0.6, 120),
            (1.5, 100),
            (0.8, 140),
            (1.2, 120),
        ][index]

    class WarmVision(sim.Vision):
        next_probe = -0.50

        def due(self, now):
            return super().due(now) or (
                -0.501 <= now < -0.001 and now + 1e-6 >= self.next_probe
            )

        def observe(self, data, now, gravity, angles):
            if -0.501 <= now < -0.001 and now + 1e-6 >= self.next_probe:
                self.next_probe += 0.02
                m = data.model
                sample = copy(record)
                sample.q = angles[None, :]
                sample.qd = np.array(
                    [[data.qvel[m.joint(name).dofadr[0]] for name in sim_joint_names]]
                )
                sample.gyro, sample.gravity = data.qvel[None, 3:6], gravity[None, :]
                pos, quat = pose(controller.model, angles[ARM])
                if quat @ record.tools[0, 3:] < 0:
                    quat = -quat
                sample.tools = np.r_[pos, quat][None, :]
                controller.warm.append(preview(controller, sample, 1)[0])
            if super().due(now):
                super().observe(data, now, gravity, angles)

    from replay_vd24_arm import JOINTS as sim_joint_names

    with TemporaryDirectory() as tmp:
        cameras = sim.Cameras(pipe, Path(tmp), stations, 0.0)
        vision = WarmVision(cameras, stations, params, None)
        try:
            result = whole_trial(
                SCENE,
                replay,
                controller,
                advance,
                params["mass"],
                1.0,
                params["arm_lag"],
                duration,
                lift=False,
                vision=vision,
            )
        except ValueError as e:
            if str(e) not in (
                "unstable preview",
                "mounted-tool clearance rejected",
                "zero-command actor did not settle in 5 s",
            ):
                raise
            result = dict(failure=str(e), settled=False, min_mm=None, stop_s=None)
        finally:
            cameras.renderer.close()
    result.update(
        params,
        issue=vision.error,
        rejected_s=vision.rejected,
        pairs=vision.seen,
        valid_pairs=vision.valid,
    )
    if controller.warm:
        assert len(controller.warm) == 25
        result.update(
            preview=np.median(controller.warm, axis=0).tolist(),
            preview_range=float(np.max(np.ptp(controller.warm, axis=0))),
            warm_n=len(controller.warm),
        )
    rows = np.asarray(getattr(controller, "rows", []))
    trace = vision.trace
    if len(rows):
        heights = (
            np.array([pose(controller.model, row[7:13])[0][2] for row in rows]) * 1000
        )
        early = heights[rows[:, 0] < 1.7]
        result["rebound_mm"] = float(np.max(early - np.minimum.accumulate(early)))
        result["drop_mm"] = float(early[0] - early[-1])
        result["error_mm"] = float(early[-1] - 1000 * rows[len(early) - 1, -1])
        result["jump_rad"] = float(np.max(abs(rows[0, 1:7] - record.command[0, ARM])))
        for step, row, z in zip(trace, rows, heights):
            step.update(
                body_z_mm=z,
                goal_z_mm=row[-1] * 1000,
                requested=row[1:7].tolist(),
                measured=row[7:13].tolist(),
            )
    work = [step for step in trace if step["time_s"] >= 2.0]
    if work:
        result.update(
            gt_p95_mm=float(
                np.percentile([1000 * abs(r["tcp_y"] - r["line_y"]) for r in work], 95)
            ),
            tcp_x=work[-1]["tcp_x"],
            work_span_mm=float(1000 * np.ptp([r["tcp_z"] for r in work])),
        )
    result["passed"] = sim.classify(result) and result.get("first_contact_s") is None
    result["stop_ok"] = bool(
        result.get("stop_s") == duration
        and result["settled"]
        and result["min_mm"] is not None
        and result["min_mm"] >= 3.0
        and result.get("first_contact_s") is None
        and not result.get("failure")
        and result.get("auto_brake_s") is None
        and vision.rejected is None
    )
    if duration == 1.7:
        result["passed"] = bool(
            result["stop_ok"]
            and result["jump_rad"] < 1.0e-6
            and result["rebound_mm"] <= 10
            and abs(result["error_mm"]) <= 50
        )
    folder.mkdir(parents=True, exist_ok=True)
    for name, items in [
        ("summary", result),
        ("trace", trace),
        ("warm", np.array(controller.warm).tolist()),
    ]:
        (folder / (name + ".json")).write_text(
            json.dumps(items, indent=1, allow_nan=False)
        )
    return result


def worker(batch):
    import vd24_dynamic as sim

    torch.set_num_threads(1)
    sim.cv2.setNumThreads(1)
    pipe = sim.detector()
    record = Recording(LOG, arm_model(SCENE, 1.0))
    with TemporaryDirectory() as tmp, torch.inference_mode():
        advance = native_filter(tmp)
        for folder, mode, i, t, a, f in batch:
            result = trial(pipe, record, advance, mode, i, t, folder, a, f)
            print(
                folder.name,
                *[
                    round(v, 2) if type(v) == float else v
                    for v in (
                        result.get(key)
                        for key in (
                            "warm_n",
                            "preview_range",
                            "rebound_mm",
                            "drop_mm",
                            "error_mm",
                            "before_stop_mm",
                            "after_stop_mm",
                            "first_contact_s",
                            "stop_s",
                            "settled",
                            "gt_p95_mm",
                            "failure",
                        )
                    )
                ],
                flush=True,
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    OUT.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=("scan", "pilot", "brake", "check", "stop", "test", "timing")
    )
    args = parser.parse_args()
    if args.stage == "scan":
        scan()
    else:
        folder = OUT / args.stage
        cases = [
            (folder / f"{mode}_{i}_{t}", mode, i, t, 0.04, 3.0)
            for mode in (
                {
                    "pilot": ("R4", "aligned"),
                    "brake": ("return", "history"),
                    "check": ("retreat", "steady", "symmetric"),
                    "stop": ("continuous", "slowback", "hold"),
                    "timing": ("continuous",),
                    "test": ("R4", "continuous"),
                }[args.stage]
            )
            for i in range(10 if args.stage == "test" else 3)
            for t in (
                (0.6, 1.0, 1.4, 2.0, 2.4, 3.0)
                if args.stage == "timing"
                else (1.7, 12.0 if args.stage == "test" else 5.0)
            )
        ]
        with get_context("spawn").Pool(4) as pool:
            pool.map(worker, [cases[j::4] for j in range(4)])
