"""Read-only analysis of recorded foot motion. No sensor or actuator interfaces."""

from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
BUNDLE = ROOT / "releases/vd24_pc4_20261222_r5r"
DB = ROOT / "outputs/vd24_board"
RUN = DB / "r5r/live_gemec5ff_full"
OUT = DB / "r5r/analysis_gemec5ff"
FEET = ("FL", "FR", "RL", "RR")
LABELS = ("左前", "右前", "左后", "右后")
LEGS = np.r_[0:8, 9:13]
SOURCE = "3c0de9b447fcd1d2859e75a5fcee63e6e2a2dbf3f46754970202d20d37ed695a"
FRAMES = "814827351a570c348986d8f71fa7ba9a00620d7d44b7d7d8a9cc09bf3ef98b55"
sys.path[:0] = [str(BUNDLE / "python"), str(BUNDLE / "python/vision"), str(BUNDLE)]
from vd14_motion_compensation import LegKinematics, FEET as MODEL_FEET

profile = json.loads((BUNDLE / "profile.json").read_text())
assert tuple(MODEL_FEET) == FEET
assert profile["joint_names"][:4] == [name + "_hip_joint" for name in FEET]
kin = LegKinematics(BUNDLE / "model/robot.urdf", profile["joint_names"])


def primitive(x):
    if isinstance(x, (np.ndarray, np.generic)):
        return x.tolist()
    raise TypeError(str(type(x)))


def write(path, obj):
    path.write_text(
        json.dumps(obj, default=primitive, allow_nan=False, ensure_ascii=False, indent=1) + "\n"
    )


def read_lines(path, expected=None):
    data = path.read_bytes()
    if expected:
        assert sha256(data).hexdigest() == expected
    done, tail = data[: data.rfind(b"\n") + 1], data[data.rfind(b"\n") + 1 :]
    if tail.strip(b"\x00"):
        raise ValueError("Unexpected truncation of archived samples")
    return [json.loads(x) for x in done.splitlines()], len(tail)


def intervals(mask):
    return list(
        zip(
            np.flatnonzero(mask & ~np.r_[False, mask[:-1]]),
            np.flatnonzero(mask & ~np.r_[mask[1:], False]),
        )
    )


def summary(x):
    return dict(zip(("min", "p05", "p50", "p95", "max"), np.percentile(x, [0, 5, 50, 95, 100], axis=0)))


def height(q, n):
    """Vectorized leg FK with explicit axes, checked against the package URDF."""
    hip, thigh, calf = q[:, :4], q[:, 4:8], q[:, 9:13]
    xyz = []
    for j, chain in enumerate(kin.chains):
        assert [seq[2] for seq in chain] == [j, 4 + j, 9 + j, None]
        assert np.array_equal(np.array([seq[3] for seq in chain[:3]]), np.eye(3)[[0, 1, 1]])
        assert all(np.allclose(seq[1], np.eye(3), atol=1e-15) for seq in chain)
        base, a, b, c = [seq[0] for seq in chain]
        assert a[0] == a[2] == b[0] == c[0] == 0
        u = thigh[:, j]
        v = u + calf[:, j]
        x = b[2] * np.sin(u) + c[2] * np.sin(v)
        y = a[1] + b[1] + c[1]
        z = b[2] * np.cos(u) + c[2] * np.cos(v)
        angle = hip[:, j]
        xyz.append(
            np.c_[x, y * np.cos(angle) - z * np.sin(angle), y * np.sin(angle) + z * np.cos(angle)] + base
        )
    xyz = np.stack(xyz, axis=1)
    if np.max(abs(np.linalg.norm(n, axis=1) - 1)) > 0.001:
        raise ValueError("invalid gravity vectors")
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    level = Rotation.from_euler(
        "xyz", np.c_[np.arctan2(n[:, 1], n[:, 2]), -np.arcsin(n[:, 0]), np.zeros(len(n))]
    ).as_matrix()
    leveled = xyz @ level.transpose(0, 2, 1)
    np.testing.assert_allclose(leveled[:, :, 2], np.einsum("ik,ijk->ij", n, xyz), atol=1.0e-9)
    z = leveled[:, :, 2] * 1000
    anchor = np.sort(z, axis=1)[:, :2].mean(1, keepdims=True)
    return dict(
        xyz=xyz * 1000,
        level=level,
        leveled=leveled * 1000,
        base_height=32.0 - anchor[:, 0],
        lift=z - anchor,
        relative=z - z.min(axis=1, keepdims=True),
        spread=np.ptp(z, axis=1),
    )


def measured(path=RUN):
    rows, tail = read_lines(path / "control.jsonl", SOURCE if path == RUN else None)
    idx = [k for k, r in enumerate(rows) if r["mode"] == "tracking"]
    assert idx == list(range(idx[0], idx[-1] + 1))
    i = idx[0]
    j = idx[-1] + 1
    start = rows[i]["time"]
    t = np.array([r["time"] - start for r in rows[i:j]])
    assert np.min(np.diff(t)) > 0 and np.max(np.diff(t)) < 0.05
    a = rows[i:j]
    raw = lambda k: np.array([r[k] for r in a])
    guard = lambda k: np.array([r["gait_guard"][k] for r in a])
    q, cmd = raw("q"), raw("command")
    n = np.array([r["clearance"]["plane_b"][:3] for r in a])
    stat = height(q, n)
    for k in np.arange(0, len(t), max(1, len(t) // 23)):
        expected = kin.evaluate(q[k], np.zeros(18))[0] * 1000
        np.testing.assert_allclose(stat["xyz"][k], expected, atol=1e-9, rtol=0)
    dt = np.diff(t)
    np.testing.assert_allclose(guard("dt_ms")[1:], dt * 1000, atol=1e-7)
    np.testing.assert_allclose(
        guard("applied_delta_rad")[1:], np.max(abs(np.diff(cmd[:, LEGS], axis=0)), axis=1), atol=1e-7
    )
    return dict(
        path=path,
        rows=rows,
        tail=tail,
        tracking=a,
        start=start,
        line=i + 1,
        brake=rows[j],
        stop=rows[j]["time"] - start,
        t=t,
        q=q,
        n=n,
        stamp=raw("b2_receipt") - start,
        cmd=cmd,
        qd=raw("qd"),
        counts=raw("foot_counts_sdk_order"),
        limit=guard("limit_rad"),
        requested=guard("requested_delta_rad"),
        applied=guard("applied_delta_rad"),
        cycle=guard("dt_ms"),
        speed=guard("peak_speed_rad_s"),
        seq=raw("rear_sequence"),
        visual_rate=np.array([r["visual_status"]["yaw_rate_rps"] for r in a]),
        **stat
    )


def simulation(path):
    data = dict(np.load(path, allow_pickle=False))
    data.update(height(data["q"], data["n"]))
    ground = data["leveled"][:, :, 2] + 1000 * data["base"][:, 2, None] - 32
    data["ground"] = ground
    data["requested"] = data.pop("innovation")
    return data


def stride(d, until=9.37):
    sel = (d["t"] >= 2.4) & (d["t"] <= until)
    t = d["t"][sel]

    def longest(mask):
        return max([t[j] - t[i] for i, j in intervals(mask)] + [0.0])

    lift = d["lift"][sel]
    h = d["relative"][sel]
    spread = d["spread"][sel]
    pair = np.max(h[:, [1, 2]], axis=1)
    return dict(
        leg_max=np.max(lift, axis=0),
        min_foot_max=np.max(h, axis=0),
        four_low={v: longest(spread <= v) for v in (8, 10, 12, 15, 20)},
        diagonal_low={v: longest(pair <= v) for v in (8, 10, 12, 15, 20)},
        diagonal_low_mean10=longest(np.max(lift[:, [1, 2]], axis=1) <= 10),
        max_request=d["requested"][sel].max(),
        spread_p95=np.percentile(spread, 95),
    )


def rot2(radian):
    sn, cs = np.sin(radian), np.cos(radian)
    return np.array([[cs, -sn], [sn, cs]])


def compare_support(d, start, end):
    """Local displacement in the plane, assuming FR+RL support, allowing 32 mm foot rolling.

    Fit the change in pose to these two feet, not the foot under test. The
    three-dimensional inter-foot distance needs no pose or support assumption.
    """
    k = np.arange(start, end + 1)
    p = d["leveled"][k, :, :2]
    q = d["q"][k]
    orient = (
        Rotation.from_euler("x", q[:, :4].ravel()).as_matrix()
        @ Rotation.from_euler("y", (q[:, 4:8] + q[:, 9:13]).ravel()).as_matrix()
    )
    level_rot = d["level"][k, None] @ orient.reshape(len(q), 4, 3, 3)
    a, b = 1, 2
    source = np.arctan2(*(p[:, a] - p[:, b])[:, ::-1].T)
    yaw = source[0] - source
    for _ in range(3):
        R = Rotation.from_euler("z", yaw).as_matrix()
        axes = R[:, None] @ level_rot
        motions = Rotation.from_matrix((axes[1:] @ axes[:-1].transpose(0, 1, 3, 2)).reshape(-1, 3, 3))
        turns = motions.as_rotvec().reshape(len(k) - 1, 4, 3)
        roll = np.concatenate(
            (np.zeros((1, 4, 2)), np.cumsum(32 * turns[:, :, [1, 0]] * [1, -1], axis=0))
        )
        rel = p[0] + roll
        yaw = np.arctan2(*(rel[:, a] - rel[:, b])[:, ::-1].T) - source
    xy = p @ R[:, :2, :2].transpose(0, 2, 1)
    shift = (rel - xy)[:, [a, b]].mean(1)
    result = xy + shift[:, None, :] - rel
    sep = np.linalg.norm(d["xyz"][k, 1] - d["xyz"][k, 3], axis=1)
    return dict(
        displacement=result[-1],
        body=shift[-1],
        rolling=roll[-1],
        residual=np.linalg.norm(result[:, [a, b]], axis=-1).max(),
        separation=sep[[0, -1]],
        shrink=sep[0] - sep[-1],
        yaw_deg=float(np.degrees(yaw[-1])),
    )


def windows(d, threshold=10):
    t = d["t"]
    return [
        dict(
            lo=t[i],
            hi=t[j],
            duration=t[j] - t[i],
            indices=[i, j],
            max_spread=d["spread"][i : j + 1].max(),
            rr_max=d["relative"][i : j + 1, 3].max(),
            **compare_support(d, i, j)
        )
        for i, j in intervals((d["spread"] <= threshold) & (t >= 2.4) & (t <= 9.37))
        if t[j] - t[i] >= 0.24
    ]


def summarize(d):
    tr = d["tracking"]
    b = d["brake"]
    t = d["t"]
    hard = d["applied"] >= d["limit"] - 1e-8
    assert all(r["gait_guard"]["trigger"] is None for r in tr)
    assert not np.count_nonzero([r["leg_fault"] or r["arm_fault"] or r["native_fault"] for r in tr])
    assert not np.count_nonzero([r["b2_motor_lost"] for r in tr])
    assert all(r["vision_valid"] and r["visual_status"]["measurement_valid"] for r in tr)
    assert b["mode"] == "braking" and b["gait_stop_source"] == "X" and b["buttons"] == 1024
    start = d["start"]
    events = []
    for tm in (5.05, 7.50):
        search = (t >= tm - 0.06) & (t <= tm + 0.09)
        k = int(np.argmax(d["requested"] * search))
        event = dict(
            when=t[k], line=k + d["line"], raw=d["requested"][k], sent=d["applied"][k], seq=d["seq"][k]
        )
        after = np.where((t >= tm) & (t < tm + 0.35))[0]
        event["feet"] = []
        for j in (1, 2):
            m = after[np.argmax(d["lift"][after, j])]
            event["feet"].append(
                dict(
                    foot=FEET[j],
                    t=t[m],
                    line=d["line"] + m,
                    estimated=d["lift"][m, j],
                    relative=d["relative"][m, j],
                    seq=d["seq"][m],
                )
            )
        event["speed"] = float(d["speed"][after].max())
        events.append(event)
    samples, index_tail = read_lines(d["path"] / "vision/frames.jsonl", FRAMES)
    origin = min(r.get("receipt", r.get("completed")) for r in samples)
    gaps = []
    for side in ("front", "rear"):
        prev = None
        for row in samples:
            if row["kind"] != side:
                continue
            if prev and row["number"] > prev["number"] + 1:
                gaps.append(
                    dict(
                        side=side,
                        lo=prev["receipt"] - start,
                        hi=row["receipt"] - start,
                        count=row["number"] - prev["number"] - 1,
                    )
                )
            prev = row
    return dict(
        source=SOURCE,
        frames_source=FRAMES,
        video_offset=start - origin,
        tail=d["tail"],
        start_line=d["line"],
        brake_line=d["line"] + len(t),
        n=len(t),
        stop=d["stop"],
        stop_source=b["gait_stop_source"],
        gaps=gaps,
        cycle=summary(d["cycle"]),
        dispatch=summary([r["command_dispatch_dt_ms"] for r in tr]),
        b2_age=summary([(r["time"] - r["b2_receipt"]) * 1000 for r in tr]),
        z1_age=summary([(r["time"] - r["z1_receipt"]) * 1000 for r in tr]),
        pair_count=len(set(d["seq"])),
        camera_age_ms=summary([r["vision_capture_age_s"] * 1000 for r in tr]),
        speed=summary(d["speed"]),
        raw=summary(d["requested"]),
        sent=summary(d["applied"]),
        hard=hard.sum(),
        no_trigger=all(r["gait_guard"]["trigger"] is None for r in tr),
        front_pause=sum(bool(r["front_pause"]) for r in tr),
        rear_pause=sum(bool(r["rear_pause"]) for r in tr),
        peak_events=events,
        field=stride(d),
        windows={limit: windows(d, limit) for limit in (8, 10, 12, 15)},
    )


def main():
    d = measured()
    result = summarize(d)
    result["simulation"] = {}
    for path in sorted((OUT / "sim").glob("long_*.npz")):
        ref = simulation(path)
        result["simulation"][path.stem] = dict(
            **stride(ref),
            ranges=windows(ref),
            reference_error=summary(np.abs(ref["ground"] - ref["lift"])[:, 0])
        )
    assert len(result["simulation"]) == 10
    write(OUT / "gait_metrics.json", result)
    for name in ["peak_events", "gaps", "field", "cycle", "dispatch", "z1_age", "hard"]:
        print(name, result[name])
    for w in result["windows"][10]:
        print(
            np.round([w["lo"], w["hi"], w["max_spread"], w["shrink"], w["residual"], w["yaw_deg"]], 3),
            "xy, roll, body",
            w["displacement"].round(1),
            w["rolling"].round(1),
            w["body"].round(1),
        )
    print("sim")
    for k, r in result["simulation"].items():
        print(
            k,
            r["leg_max"].round(),
            round(r["four_low"][10], 3),
            round(r["diagonal_low"][10], 3),
            round(r["max_request"], 3),
            [(round(w["shrink"], 1), round(w["displacement"][3, 0], 1)) for w in r["ranges"]],
        )


if __name__ == "__main__":
    main()
