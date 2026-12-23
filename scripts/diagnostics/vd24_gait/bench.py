"""Paired offline MuJoCo experiment. No controller process or SDK."""

from dataclasses import asdict
import itertools
import json
from multiprocessing import get_context
from tempfile import TemporaryDirectory

import numpy as np
import torch

from plant import Case, DT, Recorded, Rig, baseline, measured_engine, pipeline
from r5k_sim import OUT, ARM, LEGS, verify_inputs
from supervisor import R5K


def observe_contacts(contacts):
    previous = {}
    close = []
    run = [0] * 4
    longest = 0
    for stamp, foot, duration in contacts:
        if foot in previous:
            close.append(stamp - previous[foot])
            run[foot] = run[foot] + 1 if close[-1] < 0.25 else 0
            longest = max(longest, run[foot])
        previous[foot] = stamp
    return dict(
        touchdowns=len(contacts),
        short_returns=sum(gap < 0.25 for gap in close),
        rapid_return_chain=longest,
        min_period_s=min(close, default=None),
    )


class Trace:
    def __init__(self, initial):
        self.previous = initial.copy()
        self.rows = []
        self.stop_position = None
        self.stop_time = None
        self.stop_source = None
        self.stopped = None
        self.failure = None
        self.max_gain = np.zeros(12)
        self.max_gain_delta = 0.0
        self.previous_kp = None

    def add(self, engine, rig, now, obs, cmd, key):
        data = rig.data
        monitor = getattr(engine, "monitor", None)
        if engine.mode != "tracking" and self.stop_time is None:
            self.stop_time = now
            rig.stop_time = now
            self.stop_position = data.qpos[:2].copy()
            self.stop_source = "X" if key == "9" else getattr(engine, "stop_source", None) or "R5j stop"
        if engine.mode == "stopped" and self.stopped is None:
            self.stopped = now
        change = cmd["q"] - self.previous
        kp = cmd["leg_kp"][LEGS]
        if self.previous_kp is not None:
            self.max_gain_delta = max(self.max_gain_delta, float(np.max(abs(kp - self.previous_kp))))
        self.previous_kp = kp
        self.max_gain = np.maximum(self.max_gain, kp)
        matrix = data.body("base_link").xmat
        rig.max_tilt = max(rig.max_tilt, float(np.degrees(np.arccos(np.clip(matrix[8], -1.0, 1.0)))))
        row = dict(
            t=float(now),
            mode=engine.mode,
            xy=data.qpos[:2].tolist(),
            tcp=data.site("tool_tcp").xpos.tolist(),
            camera_age_ms=0.0,
            qd=float(np.max(abs(obs["qd"][LEGS]))),
            calf_kp=float(cmd["leg_kp"][12]),
            calf_kd=float(cmd["leg_kd"][12]),
            jump=float(np.max(abs(change[LEGS]))),
            arm_jump=float(np.max(abs(change[ARM]))),
            rr_target=float(cmd["q"][12]),
            rr_measured=float(obs["q"][12]),
            limited=bool(monitor and monitor.capped and engine.mode in ("tracking", "braking")),
            tripped=monitor.reason if monitor else None,
            innovation=float(monitor.innovation) if monitor else None,
            pitch=float(np.degrees(-np.arcsin(matrix[6]))),
            roll=float(np.degrees(np.arctan2(matrix[7], matrix[8]))),
            yaw=float(np.degrees(np.arctan2(matrix[3], matrix[0]))),
            leg_cmd=cmd["q"][LEGS].tolist(),
            leg_vel=obs["qd"][LEGS].tolist(),
        )
        self.previous = cmd["q"].copy()
        self.rows.append(row)

    def summary(self, engine, rig):
        if not self.rows:
            raise RuntimeError(self.failure or "empty trace")
        last = self.rows[-1]
        end = last["t"]
        stop = self.stop_time if self.stop_time is not None else end
        position = self.stop_position if self.stop_position is not None else np.array(last["xy"])
        elapsed = np.array([row["t"] for row in self.rows])
        xy = np.array([row["xy"] for row in self.rows])
        moving = [row for row in self.rows if row["mode"] == "tracking"]
        early = self.stop_source != "X"
        after = [row for row in self.rows if row["mode"] == "braking"]
        x_start = np.interp(2.0, elapsed, xy[:, 0])
        velocity = (position[0] - x_start) / (stop - 2.0) if stop > 2.0 else None
        brake_travel = np.max(np.linalg.norm(xy[elapsed >= stop] - position, axis=1))
        max_jump = max(row["jump"] for row in self.rows)
        max_brake = max((row["jump"] for row in after), default=0.0)
        peak = max(row["qd"] for row in self.rows)
        peak_walk = max((row["qd"] for row in moving), default=0.0)
        peak_brake = max((row["qd"] for row in after), default=0.0)
        watchdog = getattr(engine, "monitor", None)
        threshold = np.where(np.array(rig.speed_by_tick)[round(stop / DT) :] >= 0.5)[0]
        quiet = float(threshold[-1] + 1) * DT if len(threshold) else 0.0
        pitch = np.degrees(np.arcsin(np.clip(rig.max_pitch_range, -1.0, 1.0)))
        actuation = np.array([item["jump"] for item in self.rows])
        intervals = np.diff(elapsed) * 1000.0
        stop_pitch = np.array([item["pitch"] for item in self.rows if item["t"] >= stop])
        reference_step = actuation[1:] / np.minimum(1.0, intervals * 0.05)
        summary = dict(
            case=asdict(rig.case),
            end_mode=engine.mode,
            error=self.failure,
            end_s=end,
            stop_s=stop,
            stop_reason=self.stop_source,
            early=early,
            stop_completed=self.stopped is not None,
            stop_elapsed=self.stopped - stop if self.stopped is not None else None,
            settled_after_s=quiet if self.stopped is not None else None,
            stop_travel_m=float(brake_travel),
            walk_speed=velocity,
            walk_x=float(position[0]),
            max_jump=max_jump,
            peak_walk_jump=max((row["jump"] for row in moving), default=0.0),
            min_dt_ms=float(np.min(intervals)),
            max_dt_ms=float(np.max(intervals)),
            tiny_ticks=int(np.count_nonzero(intervals < 14.0 - 1.0e-6)),
            normalized_max_jump=float(np.max(reference_step)),
            leg_max_torque_nm=rig.peak_effort.tolist(),
            saturated_physics_steps=rig.saturation_steps,
            max_gain_delta=self.max_gain_delta,
            max_kp=self.max_gain.tolist(),
            max_command_delay_ms=float(rig.max_command_delay * 1000),
            peak_brake_jump=max_brake,
            large_jumps=int(np.count_nonzero(actuation >= 0.5)),
            jump_rms=float(np.mean(actuation**2) ** 0.5),
            qd_peak=peak,
            walk_qd=peak_walk,
            brake_qd=peak_brake,
            physics_qd=rig.peak_qd,
            physics_brake_qd=rig.step_after_stop,
            pitch_brake_pp=float(np.ptp(pitch)) if len(pitch) > 0 else None,
            pitch_full_pp=float(np.ptp(stop_pitch)),
            min_clearance_mm=float(rig.minimum_gap * 1000),
            contacts=int(rig.touched),
            z_min=float(rig.z_min),
            tilt_deg=rig.max_tilt,
            trip=watchdog.reason if watchdog else None,
            trip_at=watchdog.tripped if watchdog else None,
            clips=sum(row["limited"] for row in self.rows),
            lift_mm=np.round(rig.max_lift * 1000, 2).tolist(),
            **observe_contacts(rig.contacts),
        )
        summary["stable_stop"] = bool(
            self.stopped is not None
            and self.failure is None
            and rig.touched == 0
            and rig.minimum_gap > 0
            and rig.max_tilt < 12
            and rig.z_min > 0.35
        )
        return summary

    def save(self, rig, folder):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "trace.json").write_text(json.dumps(self.rows, allow_nan=False))
        (folder / "contacts.json").write_text(json.dumps(rig.contacts, allow_nan=False))
        np.savez_compressed(
            folder / "states.npz",
            q=rig.frames,
            gaps=rig.tip_low,
            foot_z=rig.foot_z,
            speed=rig.speed_by_tick,
            dt=DT,
        )


def run_case(case, settings, pipe, recorded, advance, save=None, rig_type=Rig):
    rig = rig_type.measured(case, recorded, advance)
    rig.save = bool(save)
    trace = Trace(recorded.standing)
    engine = measured_engine(pipe, recorded, settings)
    times, stamps = recorded.schedule(case)
    rig.sample_at = set(stamps)
    injected = False
    for tick, stamp in zip(times, stamps):
        now = tick * DT
        obs = rig.sample(tick, stamp)
        if case.fault in ("impact", "brake_impact") and not injected:
            when = case.stop_s + 0.12 if case.fault == "brake_impact" else 4.8
            if now >= when:
                obs["qd"][10] = 12.2
                injected = True
        key = "9" if now >= case.stop_s - 1.0e-7 and engine.mode == "tracking" else None
        visual = recorded.visual(case, now) if engine.mode == "tracking" else None
        if case.fault == "vision" and now >= 4.8:
            visual = None
        try:
            command = engine.tick(now, obs, key=key, visual=visual)
        except (ValueError, RuntimeError) as exc:
            trace.failure = str(exc)
            break
        trace.add(engine, rig, now, obs, command, key)
        if engine.mode in ("fault", "held") or engine.arm_degraded:
            trace.failure = engine.reason or engine.mode
            break
        if trace.stopped is not None and now - trace.stopped > 0.45:
            break
        rig.issue(command)
    result = trace.summary(engine, rig)
    if rig_type is not Rig:
        result["audit"] = rig.audit()
    if save:
        trace.save(rig, save)
        (save / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def process(jobs):
    torch.set_num_threads(1)
    baseline.cv2.setNumThreads(1)
    pipe = pipeline()
    recorded = Recorded(pipe)
    rows = []
    with TemporaryDirectory() as folder, torch.inference_mode():
        advance = baseline.replay.native_filter(folder)
        for label, case, settings, output in jobs:
            result = run_case(case, settings, pipe, recorded, advance, save=output)
            result["version"] = label
            result["settings"] = asdict(settings) if settings else None
            rows.append(result)
    return rows


def matrix(jobs, name, workers=8):
    inputs = verify_inputs()
    batches = min(workers, len(jobs))
    OUT.mkdir(parents=True, exist_ok=True)
    if batches == 1:
        data = process(jobs)
    else:
        with get_context("spawn").Pool(batches) as pool:
            pieces = pool.map(process, [jobs[index::batches] for index in range(batches)])
        data = [item for row in itertools.zip_longest(*pieces) for item in row if item is not None]
    if len(data) != len(jobs):
        raise RuntimeError("missing trials")
    (OUT / (name + ".json")).write_text(
        json.dumps(dict(inputs=inputs, runs=data), indent=1, allow_nan=False)
    )
    return data


def show(results):
    for result in results:
        case = result["case"]
        print(
            result["version"],
            case["timing"],
            case["delay_ms"],
            case["mass"],
            result["stop_reason"],
            result["trip"],
            *[
                round(result[key], 3) if result[key] is not None else "-"
                for key in (
                    "stop_s",
                    "walk_x",
                    "walk_speed",
                    "max_jump",
                    "walk_qd",
                    "brake_qd",
                    "physics_qd",
                    "min_clearance_mm",
                    "stop_travel_m",
                    "pitch_brake_pp",
                    "short_returns",
                )
            ],
            result["end_mode"],
            result["error"],
            flush=True,
        )


if __name__ == "__main__":
    cases = [
        Case(timing=timing, delay_ms=delay)
        for timing in ("ideal", "field")
        for delay in (0, 4, 8, 12, 16, 20, 28, 40)
    ]
    show(
        matrix(
            [
                (label, case, config, None)
                for case in cases
                for label, config in [("R5j", None), ("R5k", R5K)]
            ],
            "quick_check",
        )
    )
