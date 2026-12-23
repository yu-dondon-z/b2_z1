"""Passive R5S audit of an archived VD24 run. Never opens cameras, SDK or a controller."""

from collections import Counter
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import cv2

from vd24_registration import angle, extrinsic, height_at, level, plane, register, vec
from vd24_tool_audit import estimate

ROOT = Path(__file__).resolve().parent
RADIUS = 0.028


def read(p):
    return json.loads(p.read_text())


def controls(root):
    data = (root / "control.jsonl").read_bytes()
    end = data.rfind(b"\n") + 1
    if not end or data[end:].strip(b"\x00"):
        raise ValueError("incomplete control log")
    return [json.loads(row) for row in data[:end].splitlines()]


def support(sensor, t, kin):
    if (
        abs(sensor["b2_receipt"] - t) > 0.025
        or abs(sensor["z1_receipt"] - t) > 0.040
        or any(sensor.get(k, True) for k in ("leg_fault", "arm_fault", "arm_degraded"))
    ):
        raise ValueError("timing or feedback fault")
    c = sensor["clearance"]
    if c.get("plane_source") != "four_feet_kinematic_ASSUMED_level_support":
        raise ValueError("no support reference")
    joints = vec(sensor["q"], (18,))
    speed = vec(sensor["qd"], (18,))
    if np.max(abs(speed)) > 0.12:
        raise ValueError("non-stationary joints")
    reference = plane(c["plane_b"])
    feet = kin.evaluate(joints, speed)[0]
    foot, tilt = level(feet, reference[:3])
    if abs(foot[3] - reference[3]) > 0.002:
        raise ValueError("inconsistent support height")
    return foot, tilt


def sample(path, still, kin, t0, t1):
    r = read(path / "packet.json")["rear"]
    t = float(r["capture_timestamp"])
    if not t0 <= t <= t1:
        return
    if (
        r.get("ground_source") != "rear_aligned_depth_ransac"
        or not 0.0 <= float(r.get("ground_rms_m", 1.0)) <= 0.008
        or not 0.65 <= float(r.get("ground_inlier_ratio", 0.0)) <= 1.0
        or not 500 <= r.get("ground_depth_points", 0)
    ):
        raise ValueError("unusable depth plane")
    meta = read(path / "metadata.json")
    if (
        "unregistered_T_base_camera" in meta
        or meta["sequence"] != int(path.name)
        or any(r[k] != meta[k] for k in ("capture_timestamp", "capture_generation", "sequence"))
        or meta["camera_name"] != "rear_d435i"
    ):
        raise ValueError("changed identity or already corrected")
    b, tilt = support(min(still, key=lambda h: abs(t - h["b2_receipt"])), t, kin)
    a = plane(r["ground_plane_b"])
    return dict(t=t, path=path, raw=a, reference=b, tilt_deg=tilt, meta=meta)


def inspect_tool(path, meta, raw, cal, mask, radius=RADIUS):
    im = cv2.imread(str(path / "rear_raw.png"))
    z = np.load(path / "depth_m.npy", allow_pickle=False)
    fit = estimate(im, z, meta, radius)
    if (
        meta.get("arm_joint_names") != mask.joint_names
        or not abs(meta["arm_encoder_timestamp"] - meta["capture_timestamp"]) <= 0.040
    ):
        raise ValueError("missing matched arm feedback")
    pos, R = mask.link_pose(meta["arm_joint_positions_rad"])
    nominal = extrinsic(meta["T_base_camera"])
    T = cal.corrected(nominal)
    axis = R.T @ T[:3, :3] @ fit["axis_c"]
    end = R.T @ (T[:3, 3] + T[:3, :3] @ fit["end_c"] - pos)
    cam_plane = raw @ nominal
    rim = (
        cam_plane[:3] @ fit["end_c"]
        + cam_plane[3]
        - radius * np.sqrt(max(0.0, 1.0 - (cam_plane[:3] @ fit["axis_c"]) ** 2))
    )
    return dict(
        row=fit["row"],
        axis_c=fit["axis_c"],
        end_c=fit["end_c"],
        points=fit["points"],
        axis_link=axis,
        end_link_mm=end * 1000.0,
        pitch_down_deg=float(np.degrees(np.arctan2(-axis[2], axis[0]))),
        yaw_deg=float(np.degrees(np.arctan2(axis[1], axis[0]))),
        rim_model_mm=1000.0 * rim,
        residual_mm=fit["residual_mm"],
        reprojection_px=fit["reprojection_px"],
    )


def audit(root, bundle=ROOT, radius=RADIUS):
    sys.path[:0] = [str(bundle / "python"), str(bundle / "python/vision")]
    from vd14_motion_compensation import LegKinematics
    from vd5_gun_mask import EncoderGunMask

    cfg = read(bundle / "profile.json")
    urdf = bundle / "model/robot.urdf"
    kin = LegKinematics(urdf, cfg["joint_names"])
    mask = EncoderGunMask(urdf)
    still = [r for r in controls(root) if r["mode"] == "ready"]
    if len(still) < 2 or np.ptp(np.diff([r["time"] for r in still])) > 1.0:
        raise ValueError("one uninterrupted ready interval required")
    t0, t1 = still[0]["time"] + 0.50, still[-1]["time"] - 0.20
    rows = []
    rejected = Counter()
    for path in sorted((root / "vision/pairs").glob("*/packet.json")):
        try:
            sample_row = sample(path.parent, still, kin, t0, t1)
            if sample_row:
                rows.append(sample_row)
        except (ValueError, KeyError) as exc:
            rejected[str(exc)] += 1
    if len(rows) < 6:
        raise ValueError(f"fewer than six usable static frames ({len(rows)}), {rejected}")
    meta = rows[0]["meta"]
    T = extrinsic(meta["T_base_camera"])
    for row in rows:
        if row["meta"]["capture_generation"] != meta["capture_generation"] or not np.array_equal(
            T, row["meta"]["T_base_camera"]
        ):
            raise ValueError("different source or extrinsic during hover")
    training = []
    for i, r in enumerate(rows):
        if training and r["t"] - training[-1][0] > 0.8:
            training = []
        if not training or r["t"] - training[-1][0] >= 0.15:
            training.append((r["t"], r["raw"], r["reference"]))
        if len(training) == 5:
            break
    cal = register(T, training)
    if i + 1 >= len(rows) or not 0.015 <= rows[i + 1]["t"] - training[-1][0] <= 0.8:
        raise ValueError("missing held-out measurement")
    frames = []
    tubes = []
    for idx, r in enumerate(rows):
        a, b = r["raw"], r["reference"]
        corrected = cal.reproject(T, a)
        residual = angle(corrected[:3], b[:3])
        change = (height_at(corrected) - height_at(b)) * 1000.0
        frames.append(
            dict(
                sequence=r["meta"]["sequence"],
                t=r["t"],
                held_out=idx > i,
                foot_deg=r["tilt_deg"],
                angle_before=angle(a[:3], b[:3]),
                height_before_mm=(height_at(a) - height_at(b)) * 1000.0,
                angle_after=residual,
                height_after_mm=change,
                ok=residual <= 0.55 and abs(change) <= 12.0,
            )
        )
    checks = [s for s in frames if s["held_out"]]
    if not checks[0]["ok"]:
        raise ValueError("held-out floor rejected")
    tracking = [r for r in controls(root) if r["mode"] == "tracking"]
    if tracking:
        for p in sorted((root / "vision/pairs").glob("*/packet.json")):
            m = read(p.parent / "metadata.json")
            if not tracking[0]["time"] <= m["capture_timestamp"] <= tracking[-1]["time"]:
                continue
            tool = dict(sequence=m["sequence"], elapsed_s=m["capture_timestamp"] - tracking[0]["time"])
            try:
                rear = read(p)["rear"]
                if (
                    m["capture_generation"] != meta["capture_generation"]
                    or not np.array_equal(T, m["T_base_camera"])
                    or m["sequence"] != int(p.parent.name)
                    or rear["sequence"] != m["sequence"]
                    or rear["capture_timestamp"] != m["capture_timestamp"]
                ):
                    raise ValueError("metadata mismatch")
                tool.update(inspect_tool(p.parent, m, plane(rear["ground_plane_b"]), cal, mask, radius))
            except (KeyError, ValueError, OSError, np.linalg.LinAlgError) as exc:
                tool.update(error=str(exc))
            tubes.append(tool)
    good = [r for r in tubes if "error" not in r]

    def med(items, k):
        return np.median([x[k] for x in items], axis=0).tolist()

    result = dict(
        archive=root.name,
        offline=True,
        eligible_for_motion=False,
        note="Assumed level support. Historical logs omit raw gyro. White sleeve is not a verified outlet.",
        training_sequences=[
            r["meta"]["sequence"] for r in rows[: i + 1] if r["t"] in {s[0] for s in training}
        ],
        held_out=len(checks),
        within_limits=sum(bool(s["ok"]) for s in checks),
        rejected=dict(rejected),
        angle_deg=cal.angle_deg,
        effective_dz_mm=1000.0 * cal.dz,
        held_out_median_abs_mm_before=med([dict(x=abs(a["height_before_mm"])) for a in checks], "x"),
        held_out_median_abs_mm_after=med([dict(x=abs(a["height_after_mm"])) for a in checks], "x"),
        held_out_max_abs_mm=max(abs(r["height_after_mm"]) for r in checks),
        held_out_max_deg=max(r["angle_after"] for r in checks),
        frames=frames,
        tube_radius_mm=radius * 1000.0,
        tool_frames=tubes,
        tube_fit_count=len(good),
        sleeve_median=(
            {
                k: med(good, k)
                for k in ("pitch_down_deg", "yaw_deg", "end_link_mm", "rim_model_mm", "residual_mm")
            }
            if good
            else None
        ),
    )
    return result, cal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--radius-mm", type=float, default=RADIUS * 1000.0)
    args = parser.parse_args()
    if not 20 <= args.radius_mm <= 40:
        parser.error("radius outside audit range")
    cv2.setNumThreads(1)
    data, _ = audit(args.archive.resolve(), radius=args.radius_mm * 0.001)
    print(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False, default=lambda a: a.tolist()))


if __name__ == "__main__":
    main()
