"""Rendered R5j front RGB / rear RGB-D. All operator events occur in MuJoCo."""

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace

import numpy as np
import torch

from bench import Trace
from plant import Case, DT, Rig, Recorded, baseline
from r5k_sim import ARM, LEGS, JOINTS, OUT, engine_for, verify_inputs
from arm_preparation import ReferencePreparation
from live_geometry import ReferenceUnfoldGuard
from vd24_board import dual_camera_input

full, entry, sim = baseline.full, baseline.entry, baseline.sim


class GeneratedSchedule:
    schedule = Recorded.schedule


def get_ready(pipe, advance, cfg, offset, yaw):
    # The plant needs only one calibration pose, never the operator's tracking log.
    from vd25_calibration import initial_pose
    record = initial_pose()
    plant = full.Plant(record, advance)
    plant.d.qpos[1] = offset
    half = np.radians(yaw / 2.0)
    plant.d.qpos[3:7] = [np.cos(half), 0.0, 0.0, np.sin(half)]
    full.mj.mj_forward(plant.m, plant.d)
    pipe.preparation = ReferencePreparation(pipe.tool)
    engine = engine_for(pipe, ReferenceUnfoldGuard(full.URDF, JOINTS), cfg)
    engine.s.target = plant.prone.copy()
    for _ in range(80):
        plant.step(engine.s, "prone")
    engine.start_acquired(plant.now, plant.sample(plant.now))
    for _ in range(1100):
        sample = plant.sample(plant.now)
        key = "1" if engine.mode == "standing" and plant.now - engine.s.entered >= 1.0 else None
        engine.tick(plant.now, sample, key=key)
        if engine.mode == "held" or engine.arm_degraded:
            raise RuntimeError(engine.reason)
        if engine.preparation.phase == "await_visual":
            plant.step(engine.s, "hover")
            return plant, engine
        plant.step(engine.s, engine.mode)
    raise RuntimeError("preparation timeout")


def acquire(vision, engine, sensor, data, now, button, pump):
    if vision.due(now):
        vision.observe(data, now, sensor["gravity_b"], sensor["q"])
    while vision.queue and vision.queue[0][0] <= now + 1.0e-6:
        _, packet = vision.queue.popleft()
        for name in ("front", "rear"):
            packet[name]["capture_timestamp"] -= 10.0
        packet["front"]["imu_host_receive_timestamp"] -= 10.0
        vision.packet = packet
        vision.seen += 1
    packet = vision.packet
    visual = None
    if packet is not None:
        try:
            visual = baseline.visual_reference(vision.pipe, pump, packet, sensor, now)
        except ValueError as exc:
            vision.error = str(exc)
            if engine.mode != "tracking":
                vision.pipe.controller = None
    result = dual_camera_input(engine, sensor, button, packet, visual, now)
    if engine.mode == "tracking" and result[1] is None and button != "9":
        vision.error = " | ".join(
            [
                vision.error or "dual_camera_input rejected",
                (
                    str(
                        {
                            name: {key: packet[name].get(key) for key in ("valid", "reason", "sequence")}
                            for name in ("front", "rear")
                        }
                    )
                    if packet
                    else "no packet"
                ),
                str(visual.get("source_status", {}).get("reason")) if visual else "no valid visual",
            ]
        )
    return result


def trial(
    pipe,
    advance,
    cfg,
    case,
    folder,
    output,
    offset=0.0,
    yaw=0.0,
    period=0.30,
    lag=0.36,
    save=False,
    curve_start=2.0,
    curvature=0.5,
):
    if case.mass != 1.0 or case.lag_ms != 120 or case.friction != 1.0:
        raise ValueError("full cycle uses 1 kg reference scene and 120 ms arm lag")
    output.mkdir(exist_ok=True, parents=True)
    plant, engine = get_ready(pipe, advance, cfg, offset, yaw)
    stations, profile = sim.vd22_tape_profile(curvature, case.seed)
    stations[:, 0] += curve_start - 2.0
    if case.road == "right":
        stations[:, 1] *= -1.0
    if case.road == "straight":
        stations[:, 1] = 0.0
    if case.timing not in ("ideal", "jitter", "scheduled"):
        raise ValueError("This distribution only supports generated sample schedules")
    record = GeneratedSchedule()
    cameras = sim.Cameras(pipe, folder, stations, 0.0)
    vision = sim.Vision(cameras, stations, dict(period=period, lag=lag), None)
    vision.next_capture = plant.now
    pump = SimpleNamespace(allow_motion=False, lock=Lock(), motion_error=None)
    origin = plant.now + 3.0
    events = dict(plant.events)
    witness = []
    try:
        for _ in range(150):
            obs = plant.sample(plant.now)
            key, visual = acquire(vision, engine, obs, plant.d, plant.now, None, pump)
            engine.tick(plant.now, obs, key=key, visual=visual)
            plant.step(engine.s, "hover")
        if not engine.balance.ready:
            raise RuntimeError("preview blocked: " + str((engine.mode, vision.error)))
        rig = Rig(case, advance, plant.m, plant.d, plant.state, plant.inputs, plant.bias)
        rig.active = (engine.s.target[LEGS].copy(), engine.s.kp[LEGS].copy(), engine.s.kd[LEGS].copy())
        for index, target in enumerate(plant.delay):
            rig.arm_ticks.append((index * 10, target.copy()))
        rig.save = save
        trace = Trace(engine.s.target)
        times, stamps = record.schedule(case)
        rig.sample_at = set(stamps)
        for tick, stamp in zip(times, stamps):
            seconds = tick * DT
            now = origin + seconds
            obs = rig.sample(tick, stamp)
            obs["z1_receipt"] += origin
            obs["b2_receipt"] += origin
            key = (
                "2"
                if tick == 0
                else ("9" if seconds >= case.stop_s - 1.0e-7 and engine.mode == "tracking" else None)
            )
            visual = None
            if engine.mode in ("ready", "tracking"):
                key, visual = acquire(vision, engine, obs, rig.data, now, key, pump)
            command = engine.tick(now, obs, key=key, visual=visual)
            if tick == 0 and engine.mode != "tracking":
                raise RuntimeError("handover rejected: " + str((engine.mode, vision.error)))
            events.setdefault(engine.mode, now)
            trace.add(engine, rig, seconds, obs, command, key)
            row = trace.rows[-1]
            if visual:
                row["camera_age_ms"] = float(visual["capture_age_s"] * 1000.0)
                row["sequence"] = int(visual["sequence"])
            if engine.mode == "tracking":
                witness.append(
                    [
                        seconds,
                        row["tcp"][0],
                        row["tcp"][1],
                        float(np.interp(row["tcp"][0], stations[:, 0], stations[:, 1])),
                    ]
                )
            if engine.arm_degraded or engine.mode in ("held", "fault"):
                raise RuntimeError(engine.reason or engine.mode)
            rig.issue(command)
            if trace.stopped is not None and seconds - trace.stopped > 1.0:
                break
        result = trace.summary(engine, rig)
        if result["trip_at"] is not None:
            result["trip_at"] -= origin
        held = 0.0
        after = 0
        for _ in range(1150):
            tick += 10
            rig.sample_at = {tick}
            now = origin + tick * DT
            obs = rig.sample(tick, tick)
            obs["z1_receipt"] += origin
            obs["b2_receipt"] += origin
            quiet = engine.mode == "stopped" and engine.stable(obs) and max(abs(obs["qd"][ARM])) < 0.2
            held = held + 0.02 if quiet else 0.0
            down = held >= 0.52
            cmd = engine.tick(now, obs, key="9" if down else None, request_down=down)
            events.setdefault(engine.mode, now)
            if engine.mode in ("held", "fault") or engine.arm_degraded:
                raise RuntimeError(engine.reason or engine.mode)
            rig.issue(cmd)
            if engine.mode == "prone_hold":
                after += 1
                if after >= 50:
                    break
        result.update(
            events=events,
            final_mode=engine.mode,
            camera_pairs=vision.seen,
            vision_error=vision.error,
            offset=offset,
            yaw=yaw,
            period_s=period,
            lag_s=lag,
            all_minimum_gap_mm=min(min(plant.gaps), rig.minimum_gap * 1000.0),
            all_contacts=plant.contacts + rig.touched,
            settings=asdict(cfg) if cfg else None,
            stopped_pose_z=float(rig.data.qpos[2]),
            ready_at=origin,
        )
        used = [abs(tcp_y - line_y) * 1000 for seconds, _, tcp_y, line_y in witness if seconds >= 2.0]
        result["gt_p95_mm"] = float(np.percentile(used, 95)) if used else None
        result["gt_samples"] = len(used)
        result["curve_start_m"] = curve_start
        result["curve_peak"] = (
            float(profile["peak_abs_curvatures_per_m"][0]) if case.road != "straight" else 0.0
        )
        result["on_curve_s"] = sum(
            max(0.0, current[0] - last[0])
            for last, current in zip(witness, witness[1:])
            if current[1] > curve_start and case.road != "straight"
        )
        result["max_line_offset_mm"] = 1000.0 * max(abs(row[3]) for row in witness) if witness else 0.0
        if save:
            rig.frames = plant.frames + rig.frames
            rig.tip_low = [value / 1000.0 for value in plant.gaps] + rig.tip_low
            trace.save(rig, output)
            np.save(output / "stations.npy", stations)
            (output / "tracking.json").write_text(json.dumps(witness))
        (output / "summary.json").write_text(json.dumps(result, allow_nan=False, indent=2))
        return result
    finally:
        cameras.renderer.close()


def run(jobs):
    torch.set_num_threads(1)
    baseline.cv2.setNumThreads(1)
    verify_inputs()
    pipe = baseline.make_pipe()
    results = []
    with TemporaryDirectory() as build, torch.inference_mode():
        advance = baseline.replay.native_filter(build)
        for label, cfg, case, kwargs in jobs:
            output = OUT / "vision" / label
            try:
                with TemporaryDirectory() as temp:
                    result = trial(pipe, advance, cfg, case, Path(temp), output, **kwargs)
            except (RuntimeError, ValueError) as exc:
                result = dict(case=asdict(case), error=str(exc), final_mode="failed")
                (output / "summary.json").write_text(json.dumps(result, indent=2))
            results.append(result)
            print(
                "VISION",
                label,
                *[
                    result.get(name)
                    for name in (
                        "final_mode",
                        "walk_x",
                        "max_jump",
                        "qd_peak",
                        "stop_reason",
                        "trip",
                        "gt_p95_mm",
                        "all_minimum_gap_mm",
                        "error",
                    )
                ],
                flush=True,
            )
    return results


if __name__ == "__main__":
    run([("baseline_check", None, Case(stop_s=9.0, timing="ideal", road="straight"), dict(save=True))])
