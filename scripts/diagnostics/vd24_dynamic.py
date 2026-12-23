"""Offline dynamic RGB / RGB-D checks for the VD24 assisted handover."""
import argparse
from collections import deque
from copy import copy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import yaml

from vd24_handover import Handover, SCENE, whole_trial
from replay_vd24_arm import ARM, BOARD, ROOT, Recording, arm_model, native_filter
from board import Pipeline
from front_geometry import BoardRearPerception, metadata_with_imu
from run_dual_camera_bridge import overlay_frame
from vd5_visual_control import quaternion_from_matrix
from vision_timing import VISION_MAX_CAPTURE_AGE_S
from vd24_board import dual_camera_input
from types import SimpleNamespace

from vd1_mujoco_scene import _add_tape_road, vd22_tape_profile


def detector():
    pipe = Pipeline("cuda", load_actor=False)
    old = pipe.perception
    pipe.perception = BoardRearPerception(
        config=old.config, segmenter=old.segmenter, gun_mask=old.gun_mask,
        rear_centerline_mode=old.rear_centerline_mode, trailing_distance=old.trailing_distance,
        max_occlusion_extension=old.max_occlusion_extension,
        rgb_flanks_without_depth=old.rgb_flanks_without_depth, real_max_occlusion_extension=.28)
    return pipe


def render_scene(folder, stations, rear_error):
    scene = ET.parse(SCENE)
    asset, world = scene.find("asset"), scene.find("worldbody")
    for parent in (asset, world):
        for child in list(parent):
            if child.get("name", "").startswith("tape_"):
                parent.remove(child)
    _add_tape_road(asset, world, 0., folder, stations)
    metadata = []
    for name in ("front_rgb", "rear_d435i"):
        cfg = yaml.safe_load((BOARD / f"config/{name}.yaml").read_text())
        transform = np.array(cfg["T_base_camera"])
        rotation = transform[:3, :3]
        camera = scene.find(f".//camera[@name='{name}']")
        if name == "front_rgb":
            lens = cfg["intrinsics"]
            intrinsic = [[lens["fx"]/3, 0., (lens["cx"]+.5)/3-.5],
                         [0., lens["fy"]/3, (lens["cy"]+.5)/3-.5], [0., 0., 1.]]
            camera.set("sensorsize", "640 360")
            camera.set("resolution", "640 360")
            camera.set("focalpixel", f"{intrinsic[0][0]} {intrinsic[1][1]}")
            camera.set("principalpixel", f"{320-intrinsic[0][2]} {intrinsic[1][2]-180}")
        else:
            intrinsic = json.loads((BOARD / "fixture/rear/latest_frame.json").read_text())["intrinsic_matrix"]
            rotation = Rotation.from_euler("y", rear_error, degrees=True).as_matrix() @ rotation
        quat = quaternion_from_matrix(rotation @ np.diag([1., -1., -1.]))
        camera.set("quat", " ".join(map(str, quat)))
        metadata.append(dict(camera_name=name, capture_generation=1, intrinsic_matrix=intrinsic,
                             T_base_camera=transform.tolist(), depth_aligned_to_rgb=True, depth_unit_m=1.))
    return mujoco.MjModel.from_xml_string(ET.tostring(scene.getroot(), encoding="unicode")), metadata


class Cameras:
    def __init__(self, pipe, folder, stations, rear_error):
        self.pipe = pipe
        self.model, self.meta = render_scene(folder, stations, rear_error)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, 480, 640)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3:] = 0
        self.sequence = 0

    def capture(self, physics, stamp, gravity, joints):
        self.data.qpos[:] = physics.qpos
        mujoco.mj_forward(self.model, self.data)
        self.sequence += 1
        front, rear = [dict(item, capture_timestamp=stamp, sequence=self.sequence) for item in self.meta]
        front = metadata_with_imu(front, gravity, stamp, self.pipe.cfg["front_nominal_base_height_m"])
        rear.update(arm_joint_names=self.pipe.mask.joint_names, arm_joint_positions_rad=joints[ARM].tolist(),
                    arm_encoder_timestamp=stamp)
        render = self.renderer
        render.update_scene(self.data, camera="front_rgb", scene_option=self.options)
        image = cv2.resize(render.render(), (640, 360), interpolation=cv2.INTER_AREA)
        colour = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        render.update_scene(self.data, camera="rear_d435i", scene_option=self.options)
        back = cv2.cvtColor(render.render(), cv2.COLOR_RGB2BGR)
        render.enable_depth_rendering()
        depth = render.render()
        render.disable_depth_rendering()
        packet = self.pipe.packet(front, colour, rear, back, depth)
        return packet, colour, back


class Vision:
    def __init__(self, cameras, stations, params, output):
        self.cameras = cameras
        self.pipe = cameras.pipe
        self.pipe.controller = None
        self.params = params
        self.output = output
        self.path = stations
        self.next_capture = -1.6
        self.queue = deque()
        self.packet = None
        self.error = ""
        self.trace = []
        self.ready = 0
        self.valid = 0
        self.seen = 0
        self.interrupted = False
        self.rejected = None

    def due(self, now):
        return now + 1.e-6 >= self.next_capture

    def observe(self, data, now, gravity, angles):
        self.next_capture += self.params["period"]
        packet, front, rear = self.cameras.capture(data, now + 10., gravity, angles)
        if self.params.get("fault") and now >= 3. - 1e-6:
            self.interrupted = True
            if self.params["fault"] == "stale":
                return
            stream = self.params["fault"]
            packet[stream].update(valid=False, reason=f"injected {stream} loss")
            packet["valid"] = False
        self.queue.append((now + self.params["lag"], packet))
        if not self.output:
            return
        if now >= 0 and (not packet["valid"] or self.cameras.sequence % 4 == 0):
            panels = [overlay_frame(image, packet[name], name) for image, name in ((front, "front"), (rear, "rear"))]
            frame = np.hstack([cv2.copyMakeBorder(panels[0], 0, 120, 0, 0, cv2.BORDER_CONSTANT), panels[1]])
            cv2.putText(frame, f"{now:.2f}s", (20, 420), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
            cv2.imwrite(str(self.output / f"pair_{self.cameras.sequence:04}.jpg"), frame)

    def visual(self, packet, now, angles):
        stamp = packet["rear"]["capture_timestamp"]
        if not packet["valid"]:
            self.error = "; ".join(name + ": " + str(packet[name]["reason"]) for name in ("front","rear")
                                   if not packet[name]["valid"])
            return None
        if not 0 <= now - stamp <= VISION_MAX_CAPTURE_AGE_S:
            self.error = "capture_age_exceeded"
            return None
        try:
            result = self.pipe.visual_tick(packet, dict(q=angles), now, now, use_motion=False)
        except ValueError as error:
            self.error = str(error)
            return None
        status = result["status"]
        if not status["measurement_valid"]:
            self.error = status["reason"]
            return None
        self.error = ""
        return dict(valid=True, measurement_valid=True, capture_time=stamp, source_status=status,
                    base_command_b=result["base_command_b"], tool_pose_b=result["tool_pose_b"])

    def update(self, data, now, gravity, angles, record, index):
        if self.due(now):
            self.observe(data, now, gravity, angles)
        stamp = now + 10.
        while self.queue and self.queue[0][0] <= now + 1.e-6:
            arrival, self.packet = self.queue.popleft()
            self.seen += 1
            self.valid += int(self.packet["valid"])
            if not index:
                initial = self.visual(self.packet, arrival + 10., angles)
                if initial is None:
                    self.ready = 0
                    self.pipe.controller = None
                else:
                    self.ready += 1
        if not index:
            if self.ready < 3:
                self.error = self.error or "not enough valid pairs"
                return False
            self.pipe.reset_tracking_startup(dict(q=angles))
        visual = self.visual(self.packet, stamp, angles)
        sample = dict(fault=False, b2_receipt=stamp, z1_receipt=stamp)
        _, visual = dual_camera_input(SimpleNamespace(prepare_only=False, arm_degraded=False), sample,
                                      None, self.packet, visual, stamp)
        if visual is None:
            self.rejected = now
            return False
        record.tools[index] = visual["tool_pose_b"]
        record.base[index] = visual["base_command_b"]
        tcp = data.site("tool_tcp").xpos
        lateral = np.interp(tcp[0], self.path[:, 0], self.path[:, 1])
        base = data.body("base_link")
        observed = base.xpos + base.xmat.reshape(3, 3) @ np.asarray(visual["tool_pose_b"][:3])
        status = visual["source_status"]
        self.trace.append(dict(time_s=now, tcp_x=float(tcp[0]), tcp_y=float(tcp[1]), line_y=float(lateral),
                               base_x=float(data.qpos[0]), base_y=float(data.qpos[1]), tcp_z=float(tcp[2]),
                               goal_y=float(observed[1]), age_ms=1000 * (stamp - visual["capture_time"]),
                               seq=self.packet["rear"]["sequence"], observed=status["rear_target_directly_observed"]))
        return True


def trial(params, pipe, record, advance, directory, save_images):
    stations, _ = vd22_tape_profile(params["curve"], params["seed"])
    stations[:, 1] *= params["side"]
    ticks = np.arange(0., params["duration"], .02)
    replay = copy(record)
    replay.times = ticks
    replay.tools = np.zeros((len(ticks), 7))
    replay.base = np.zeros((len(ticks), 3))
    replay.q, replay.qd = (np.tile(source[0], (len(ticks), 1)) for source in (record.q, record.qd))
    replay.gravity = np.zeros((len(ticks), 3))
    replay.gyro = np.zeros((len(ticks), 3))
    directory.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as folder:
        cameras = Cameras(pipe, Path(folder), stations, params["pitch"])
        vision = Vision(cameras, stations, params, directory if save_images else None)
        try:
            result = whole_trial(SCENE, replay, Handover(SCENE), advance, params["mass"], 1.,
                                 params["arm_lag"], params["duration"], lift=True, vision=vision)
        finally:
            cameras.renderer.close()
    result.update(params, pairs=vision.seen, valid_pairs=vision.valid, issue=vision.error,
                  interrupted=vision.interrupted, rejected_s=vision.rejected)
    trace = vision.trace
    if trace:
        result.update(base_x=trace[-1]["base_x"], tcp_x=trace[-1]["tcp_x"],
                      age_ms=float(np.median([row["age_ms"] for row in trace])))
    work = [row for row in trace if row["time_s"] >= 2.]
    if work:
        error = [1000 * abs(row["tcp_y"] - row["line_y"]) for row in work]
        result.update(gt_p95_mm=float(np.percentile(error, 95)), gt_peak_mm=float(max(error)),
                      direct_fraction=float(np.mean([row["observed"] for row in work])))
    result["passed"] = classify(result)
    (directory / "trace.json").write_text(json.dumps(trace, allow_nan=False))
    (directory / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def scenarios(include_timing=False):
    grid = []
    for index in range(10):
        base = dict(index=index, seed=42 + index, mass=(1., .6, 1.5, .8, 1.2)[index % 5],
                    arm_lag=(120, 100, 140, 120, 100, 140, 100, 140, 120, 120)[index],
                    lag=.36, period=.32, pitch=0., fault=None, curve=0., side=1, duration=12.)
        variants = {
            "straight": {},
            "left": dict(curve=.5, duration=46.),
            "right": dict(curve=.5, duration=46., side=-1),
            "fast": dict(period=.10, lag=.06),
            "pitch": dict(pitch=6. if index % 2 else -6.),
            "front": dict(fault="front"),
            "rear": dict(fault="rear"),
            "stale": dict(fault="stale"),
        }
        if include_timing:
            variants.update(short_lag=dict(lag=.06), high_rate=dict(period=.10))
        for group, changes in variants.items():
            grid.append(dict({**base, **changes}, group=group))
    return grid


def classify(row):
    stopped = row["settled"] and row["failure"] is None and row.get("auto_brake_s") is None
    clear = row["min_mm"] is not None and row["min_mm"] >= 3.
    if row["fault"]:
        expected = "capture_age_exceeded" if row["fault"] == "stale" else "injected " + row["fault"]
        return bool(stopped and clear and row["interrupted"] and expected in row["issue"]
                    and row["rejected_s"] is not None and 3. <= row["rejected_s"] <= 3.94)
    return bool(stopped and clear and row["rejected_s"] is None and row.get("gt_p95_mm", np.inf) <= 30.
                and row.get("tcp_x", -np.inf) >= (5. if row["curve"] else .5))


def worker(batch):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    log, output, items = batch
    pipe = detector()
    record = Recording(log, arm_model(SCENE, 1.))
    with TemporaryDirectory() as folder, torch.inference_mode():
        advance = native_filter(folder)
        for params in items:
            name = f"{params['group']}_{params['index']:02}"
            directory = output / name
            result = trial(params, pipe, record, advance, directory, params["index"] == 0)
            print(name, result["passed"], result.get("stop_s"), result.get("gt_p95_mm"),
                  result["min_mm"], result["issue"], result["failure"], flush=True)


def main():
    from multiprocessing import get_context
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--include-timing", action="store_true")
    args = parser.parse_args()
    items = scenarios(args.include_timing)
    args.output.mkdir(parents=True, exist_ok=False)
    with get_context("spawn").Pool(args.jobs) as pool:
        pool.map(worker, [(args.log, args.output, items[slot::args.jobs]) for slot in range(args.jobs)])
    results = [json.loads(path.read_text()) for path in sorted(args.output.glob("*/summary.json"))]
    if len(results) != len(items):
        raise RuntimeError("Incomplete matrix")
    (args.output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
