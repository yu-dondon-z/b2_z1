"""R5j MuJoCo test harness. No robot I/O, only rendered RGB / depth and simulated sensors."""

import sys
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
import torch
import cv2
from types import SimpleNamespace
from threading import Lock

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/vd24_board/r5j"
R5 = ROOT / "releases/vd24_pc4_20261218_r5j"
if not R5.exists():
    R5 = OUT / "dev"
paths = [str(R5), str(R5 / "python"), str(R5 / "python/vision")]
sys.path[:0] = paths
import board
import live_control
from vd24_balance import install
from vd24_board import dual_camera_input
from run_real import visual_reference
import replay_vd24_arm as replay

replay.BOARD = R5
replay.URDF = R5 / "model/robot.urdf"
sys.path[:0] = paths
import vd24_full_cycle as full
from vd24_full_cycle import sim, entry, STEP
from front_geometry import BoardRearPerception
from vd24_lead_in import LeadIn

assert all(Path(m.__file__).parent == R5 for m in (board, live_control))
assert full.LiveControl is live_control.LiveControl


def road(start=None, grout=False):
    original = sim._add_tape_road

    def render(asset, world, curvature_max, cache, stations):
        original(asset, world, curvature_max, cache, stations)
        for name, x0, x1 in [("curve", -2.0, 26.0), ("straight", -95.0, -2.0)]:
            path = cache / ("black_tape_" + name + ".png")
            im = cv2.imread(str(path), 0)
            x = x0 + (np.arange(im.shape[1]) + 0.5) * (x1 - x0) / im.shape[1]
            if start is not None:
                im[:, x < start] = 107
            if grout and name == "curve":
                cols = abs((x + 0.74 + 0.4) % 0.8 - 0.4) < 0.0022
                im[:, cols] = np.minimum(im[:, cols], 45)
            assert cv2.imwrite(str(path), im)

    return original, render


def make_pipe():
    pipe = sim.detector()
    old = pipe.perception
    pipe.perception = BoardRearPerception(
        config=old.config,
        segmenter=old.segmenter,
        gun_mask=old.gun_mask,
        rear_centerline_mode=old.rear_centerline_mode,
        trailing_distance=board.LIVE_TRAILING_DISTANCE_M,
        near_body=True,
        max_occlusion_extension=old.max_occlusion_extension,
        rgb_flanks_without_depth=old.rgb_flanks_without_depth,
        real_max_occlusion_extension=board.LIVE_MAX_OCCLUSION_EXTENSION_M,
    )
    pipe.actor = torch.jit.load(str(R5 / "policy.pt"), map_location="cpu").eval()
    pipe.bounds = entry.Policy().bounds
    return pipe


def trial(
    pipe,
    tmp,
    name,
    offset,
    angle,
    seed,
    duration,
    lead,
    grout,
    speed_delay=0.45,
    save=False,
    failure="",
):
    target = OUT / name
    target.mkdir(parents=True, exist_ok=True)
    rec = entry.Recording(entry.LOG, entry.arm_model(full.SCENE, 1.0))
    p = full.Plant(rec, entry.native_filter(tmp))
    p.d.qpos[1] = offset
    p.d.qpos[3:7] = [np.cos(np.radians(angle) / 2), 0, 0, np.sin(np.radians(angle) / 2)]
    full.mj.mj_forward(p.m, p.d)
    e = full.prepare(p, pipe)
    install(e)
    guide = LeadIn(pipe, e) if lead else None
    start = 1.62 if lead else None
    stations, _ = sim.vd22_tape_profile(0.50, seed)
    if lead:
        stations[:, 0] += 3.0
    original, render = road(start, grout)
    sim._add_tape_road = render
    try:
        cameras = sim.Cameras(pipe, Path(tmp), stations, 0.0)
    finally:
        sim._add_tape_road = original
    cfg = dict(period=0.4, lag=speed_delay)
    vision = sim.Vision(cameras, stations, cfg, None)
    vision.next_capture = -3.0
    p.step(e.s, "hover")
    origin = p.now + 3.0
    pump = SimpleNamespace(allow_motion=False, lock=Lock(), motion_error=None)
    trace = []
    packetlog = []
    phase = "hover"
    why = ""
    max_tau = np.zeros(6)
    max_command_rate = 0.0
    previous = None
    try:
        for i in range(-150, int(round(duration / STEP))):
            t = i * STEP
            s = p.sample(p.now)
            if vision.due(t):
                vision.observe(p.d, t, s["gravity_b"], s["q"])
            while vision.queue and vision.queue[0][0] <= t + 1e-6:
                _, vision.packet = vision.queue.popleft()
                pkt = vision.packet
                vision.seen += 1
                for side in ("front", "rear"):
                    pkt[side]["capture_timestamp"] += origin - 10
                pkt["front"]["imu_host_receive_timestamp"] += origin - 10
                if failure and t >= 1.0 and failure in ("front", "rear"):
                    pkt[failure].update(valid=False, reason="injected camera loss")
                    pkt["valid"] = False
                f, b = pkt["front"], pkt["rear"]
                row = dict(
                    time=t,
                    front=f["reason"],
                    rear=b["reason"],
                    seq=f["sequence"],
                    front_x=(
                        f.get("points_b", [[None]])[0][0] if f.get("points_b") else None
                    ),
                    rear_x=b.get("rear_candidate_x_range_m"),
                    method=b.get("rear_centerline_method"),
                    support=b.get("rear_measured_support_m"),
                )
                packetlog.append(row)
            packet = vision.packet
            button = "2" if i == 0 else None
            if packet is None:
                key, v = None, None
            elif guide:
                key, v = guide.tick(packet, s, p.now, button, pump)
            else:
                v = visual_reference(pipe, pump, packet, s, p.now)
                key, v = dual_camera_input(e, s, button, packet, v, p.now)
            if packet and packetlog[-1]["time"] == t:
                packetlog[-1].update(
                    visual_reason=(
                        v.get("source_status", {}).get("reason") if v else None
                    ),
                    angle_est=guide.k if guide else None,
                    offset_est=guide.b if guide else None,
                    matched=guide.matched if guide else None,
                    issue=guide.reason if guide else None,
                    valid=bool(v),
                )
            if i >= 0 and guide and guide.release is None:
                phase = "approach"
            elif i >= 0:
                phase = "tracking"
            e.tick(p.now, s, key=key, visual=v)
            if i >= 0:
                if not e.mode == "tracking":
                    why = (guide.reason if guide else "") or e.reason or e.mode
                    break
                tcp = p.d.site("tool_tcp").xpos.copy()
                body = p.d.body("base_link")
                R = body.xmat.reshape(3, 3)
                local = (tcp - body.xpos) @ R
                max_tau = np.maximum(max_tau, abs(s["tau"][full.ARM]))
                if previous is not None:
                    max_command_rate = max(
                        max_command_rate,
                        float(max(abs(e.s.target[full.ARM] - previous))) / STEP,
                    )
                previous = e.s.target[full.ARM].copy()
                if phase == "approach":
                    np.testing.assert_allclose(
                        previous, e.s.entry_target[full.ARM], atol=1.0e-10
                    )
                trace.append(
                    dict(
                        time_s=t,
                        phase=phase,
                        base_x=float(body.xpos[0]),
                        base_y=float(body.xpos[1]),
                        yaw=float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))),
                        cmd_yaw=float(e.last_base[2]),
                        tcp_x=float(tcp[0]),
                        tcp_y=float(tcp[1]),
                        tcp_z=float(tcp[2]),
                        reach=-float(local[0]),
                        gap_mm=float(min(p.gaps[-10:])),
                        line_y=float(np.interp(tcp[0], stations[:, 0], stations[:, 1])),
                    )
                )
            p.step(e.s, phase)
    except (RuntimeError, ValueError) as exc:
        why = repr(exc)
    finally:
        cameras.renderer.close()
    (target / "captures.json").write_text(json.dumps(packetlog, indent=1))
    (target / "trace.json").write_text(json.dumps(trace))
    dual = [r for r in trace if r["phase"] == "tracking"]
    result = dict(
        name=name,
        mode=e.mode,
        seconds=round(t, 3),
        reason=why,
        offset=offset,
        yaw=angle,
        start_x=start,
        seed=seed,
        grout=grout,
        approach=lead,
        delay_s=speed_delay,
        pairs=vision.seen,
        contacts=p.contacts,
        minimum_gap_mm=round(min(p.gaps), 2),
        maximum_tau_nm=max_tau.round(3).tolist(),
        max_command_rate=round(max_command_rate, 4),
    )
    result["handover_confirmed"] = bool(dual)
    if lead and not dual and not why:
        result.update(reason="no dual-camera handover before evaluation ended")
    if trace:
        result.update(
            hover=trace[0], final=trace[-1], nearest=min(r["reach"] for r in trace)
        )
    if dual:
        used = [r for r in dual if r["time_s"] - dual[0]["time_s"] >= 2.0]
        result.update(
            release=dual[0],
            handover_min_m=min(r["reach"] for r in dual[:150]),
            reach_mean_m=float(np.mean([r["reach"] for r in dual[-50:]])),
        )
        if used:
            result["tracking_p95_mm"] = float(
                np.percentile([1000 * abs(r["tcp_y"] - r["line_y"]) for r in used], 95)
            )
            if lead:
                result["align_speed_m_s"] = guide.align_speed
                result["after_blend_x_mm"] = 1000 * (used[0]["tcp_x"] - start)
                result["after_blend_y_mm"] = 1000 * used[0]["tcp_y"]
                result["closest_mm"] = 1000 * min(
                    np.hypot(r["tcp_x"] - start, r["tcp_y"]) for r in used
                )
                result["start_crossing"] = next(
                    (r for r in trace if r["tcp_x"] >= start), None
                )
    if save and e.mode == "tracking" and trace and not why:
        full.DEST = target
        vision.trace = trace
        full.finish(p, e, vision, p.now)
        result.update(
            end_mode=e.mode,
            events=p.events,
            contacts=p.contacts,
            minimum_gap_mm=round(min(p.gaps), 2),
        )
        summary = json.loads((target / "summary.json").read_text())
        summary.update(
            tracking_s=round(
                p.events["braking"] - p.events.get("tracking", p.events["braking"]), 3
            ),
            seed=seed,
            p95_mm=result.get("tracking_p95_mm"),
        )
        (target / "summary.json").write_text(json.dumps(summary, indent=2))
    (target / "result.json").write_text(json.dumps(result, indent=2))
    print(
        "OUTCOME",
        name,
        {
            k: result.get(k)
            for k in [
                "mode",
                "seconds",
                "reason",
                "minimum_gap_mm",
                "tracking_p95_mm",
                "after_blend_x_mm",
                "after_blend_y_mm",
                "closest_mm",
            ]
        },
        flush=True,
    )
    if not dual:
        print("capture", packetlog[-1:])


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jobs", nargs="+", help="name,offset_cm,yaw_degrees,seed,seconds")
    ap.add_argument("--approach", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--grout", action="store_true")
    ap.add_argument("--failure", default="")
    ap.add_argument("--lag", type=float, default=0.45)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    pipe = make_pipe()
    for job in args.jobs:
        n, y, a, seed, seconds = job.split(",")
        with TemporaryDirectory() as tmp, torch.inference_mode():
            trial(
                pipe,
                tmp,
                n,
                float(y) * 0.01,
                float(a),
                int(seed),
                float(seconds),
                args.approach,
                args.grout,
                args.lag,
                args.save,
                args.failure,
            )
