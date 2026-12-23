"""Compile the archived field case, paired MuJoCo replays, and unmodified closed-loop scenes."""

from hashlib import sha256
import csv
import json
import numpy as np
from gait_field import (
    OUT,
    BUNDLE,
    DB,
    FEET,
    profile,
    measured,
    intervals,
    simulation,
    height,
    windows,
    summary,
    write,
    summarize,
)
from vd5_gun_mask import EncoderGunMask

OLD = DB / "r5r_20261222/sim"
MASK = EncoderGunMask(BUNDLE / "model/robot.urdf")
JOINTS = [profile["joint_names"].index(k) for k in MASK.joint_names]


def load(path):
    return json.loads(path.read_text())


def csv_write(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def peak_low(d, pair=(1, 2), threshold=10, until=9.37):
    t = d["t"]
    low = (d["relative"][:, list(pair)].max(axis=1) <= threshold) & (t >= 2.4) & (t <= until)
    return max([(t[b] - t[a], t[a], t[b]) for a, b in intervals(low)] + [(0.0, None, None)])


def measures(d, until=9.37):
    stay = peak_low(d, until=until)
    left = peak_low(d, pair=(0, 3), until=until)
    good = (d["t"] >= 2.4) & (d["t"] <= until)
    if not np.any(good):
        return {}
    shifts = windows(d)
    return dict(
        low_s=stay[0],
        opposite_low_s=left[0],
        low_from=stay[1],
        low_to=stay[2],
        shrink_mm=max((w["shrink"] for w in shifts), default=None),
        low_windows=len(shifts),
        peak_lift_mm=np.max(d["lift"][good]),
        peak_request_rad=np.max(d["requested"][good]),
    )


def review_replay():
    all_rows = []
    for src in ("replay", "contrast"):
        for f in sorted((OUT / src).glob("*.npz")):
            meta = load(f.with_suffix(".json"))
            d = simulation(f)
            rows = meta["count"]
            assert rows == len(d["t"]) and meta["peak_yaw_difference"] < 1.0e-12
            variant = meta.get("variant", "full")
            if variant in ("split_full", "split_center"):
                ref = simulation(
                    OUT
                    / (
                        "replay/packets_00_100_1.npz"
                        if variant == "split_full"
                        else "contrast/center_packets_00_100_1.npz"
                    )
                )
                for key in ("q", "base", "command", "n", "stamp", "requested"):
                    np.testing.assert_array_equal(ref[key], d[key])
                continue
            ref = simulation(
                OUT
                / "replay"
                / (
                    "packets_%02d_%03d_%d.npz"
                    % (meta["delay_ms"], round(meta["mu"] * 100), meta["dispatch"])
                )
            )
            l = min(rows, len(ref["t"]))
            for key in ("t", "seq", "stamp"):
                np.testing.assert_array_equal(d[key][:l], ref[key][:l])
            if variant in ("leg_center", "arm_center"):
                # These are the actual full, original arm and base reference inputs.
                for key in ("tcp", "base_command"):
                    np.testing.assert_allclose(d[key][:l], ref[key][:l], atol=1e-9, rtol=0)
            if variant == "no_turn":
                np.testing.assert_array_equal(d["tcp"][:l], ref["tcp"][:l])
                assert not d["base_command"][:, 2].any()
            if variant == "center":
                np.testing.assert_array_equal(d["base_command"][:l], ref["base_command"][:l])
                assert not d["tcp"][d["t"] > 1.0, 1].any()
            if rows == 468:
                assert meta["reason"] == "tracking"
            else:
                assert meta["reason"] == "target_jump"
            sel = (d["t"] >= 2.4) & (d["t"] <= 9.37)
            arm = np.array(
                [
                    pos + rot @ profile["tcp_position"]
                    for pos, rot in (MASK.link_pose(q[JOINTS]) for q in d["q"][sel])
                ]
            )
            p95 = np.percentile(1000 * abs(arm - d["tcp"][sel, :3]), 95, axis=0)
            all_rows.append(
                dict(
                    variant=variant,
                    delay=meta["delay_ms"],
                    mu=meta["mu"],
                    dispatch=int(meta["dispatch"]),
                    n=rows,
                    finish=rows == 468,
                    reason=meta["reason"],
                    **measures(d),
                    proxy_y_p95_mm=p95[1],
                    proxy_z_p95_mm=p95[2],
                    file=str(f.relative_to(OUT)),
                )
            )
    csv_write("replay_trials.csv", all_rows)
    return all_rows


def read_scene(base, index):
    file = base / ("long_%02d" % index)
    if (file / "error.txt").exists():
        return dict(done=False, error=(file / "error.txt").read_text().splitlines()[-1][:160])
    info = load(file / "summary.json")
    if base == OLD:
        d = simulation(OUT / "sim" / (file.name + ".npz"))
    else:
        d = dict(np.load(file / "feet.npz"))
        d.update(height(d["q"], d["n"]))
    done = (
        info["stop_reason"] == "X"
        and not info["early"]
        and not info["trip"]
        and info["final_mode"] == "prone_hold"
        and info["stop_completed"]
        and not info["all_contacts"]
    )
    return dict(
        done=done,
        road=info["case"]["road"],
        offset_m=info["offset"],
        yaw_deg=info["yaw"],
        lag_ms=info["case"]["delay_ms"],
        stop=info["stop_reason"],
        trip=info["trip"],
        stop_time=info["stop_s"],
        last=info["final_mode"],
        contacts=info["all_contacts"],
        gap_min=info["all_minimum_gap_mm"],
        p95_mm=info["gt_p95_mm"],
        n=info["gt_samples"],
        tilt_deg=info["tilt_deg"],
        x=info["walk_x"],
        rapid=info["rapid_return_chain"],
        stay_all=peak_low(d, until=18.0)[0],
        **measures(d),
    )


def contacts():
    rows = []
    calibration = []
    files = sorted((OUT / "contacts").glob("*.npz"))
    assert len(files) == 20
    for path in files:
        offset, job = path.stem.split("_")
        s = dict(np.load(path, allow_pickle=False))
        t = s["t"]
        np.testing.assert_allclose(np.diff(t), 0.002, atol=1.0e-10)
        scene = OUT / f"offset_{offset}mm" / "full" / f"long_{job}" / "feet.npz"
        d = dict(np.load(scene, allow_pickle=False))
        d.update(height(d["q"], d["n"]))
        # Use the same 50 Hz decision record and the current simulated
        # geometry. This comparison includes the observation latency.
        band = (d["t"] >= 2.4) & (d["t"] <= 9.37) & (d["spread"] <= 10.0)
        rr_actual = 1000 * (d["world_feet"][band, 3, 2] - 0.032)
        calibration.extend(np.abs(rr_actual - d["lift"][band, 3]))
        for w in windows(d):
            i, j = w["indices"]
            a, b = np.rint(d["t"][[i, j]] * 500).astype(int)
            # After mj_step, geom_xpos belongs to the pre-integration geometry.
            # Pair each center increment with the solved force of the physics
            # step that produced the increment. Avoid velocity quadrature error.
            np.testing.assert_allclose(
                s["center"][[a - 1, b - 1]], d["world_feet"][[i, j]], rtol=0, atol=1.0e-10
            )
            diff = (d["world_feet"][j, 3, :2] - d["world_feet"][i, 3, :2]) * 1000
            move = np.diff(s["center"][a - 1 : b, 3, :2], axis=0) * 1000.0
            load = s["normal"][a - 1 : b - 1, 3]
            patch = s["patch_v"][a - 1 : b - 1, 3, :2] * 2.0
            on = load > 1.0e-6
            np.testing.assert_allclose(move.sum(0), diff, atol=1.0e-7)
            rows.append(
                dict(
                    case=path.stem,
                    lo=w["lo"],
                    hi=w["hi"],
                    shrink_mm=w["shrink"],
                    peak_spread_mm=w["max_spread"],
                    steps=b - a,
                    contact_steps=int(on.sum()),
                    forward_mm=diff[0],
                    air_forward_mm=move[~on, 0].sum(),
                    contact_forward_mm=move[on, 0].sum(),
                    contact_surface_x_mm=patch[on, 0].sum(),
                    contact_surface_xy_mm=np.linalg.norm(patch[on], axis=1).sum(),
                    peak_gap_mm=(s["center"][a - 1 : b, 3, 2].max() - 0.032) * 1.0e3,
                )
            )
    rows.sort(key=lambda r: r["shrink_mm"], reverse=True)
    csv_write("contacts.csv", rows)
    write(
        OUT / "low_height_check.json",
        dict(
            simulated_samples=len(calibration),
            rr_height_abs_diff_mm=summary(calibration),
            definition="50 Hz low-spread ticks vs current MuJoCo RR sphere height incl. compliance and latency",
        ),
    )
    return rows


def render_trials():
    rows = []
    settings = ["rendered", "offset_-90mm", "offset_+90mm"]
    for group in settings:
        for index in range(10):
            baseline = OLD if group == "rendered" else OUT / group / "full"
            a = read_scene(baseline, index)
            b = read_scene(OUT / group / "leg_center", index)
            for key in ("road", "offset_m", "lag_ms", "yaw_deg"):
                if key in a and key in b:
                    assert a[key] == b[key]
            for variant, r in (("full", a), ("leg_center", b)):
                rows.append(dict(group=group, index=index, variant=variant, **r))
    csv_write("rendered_trials.csv", rows)
    return rows


def review_field(d):
    assert all(r["camera_pair_valid"] for r in d["tracking"])
    assert len({r["schedule_skips"] for r in d["tracking"]}) == 1
    assert not any(r["arm_degraded"] for r in d["tracking"])
    current = summarize(d)
    sep = np.linalg.norm(d["xyz"][:, 1] - d["xyz"][:, 3], axis=1)
    csv_rows = []
    for k, r in enumerate(d["tracking"]):
        item = dict(
            line=k + d["line"],
            second=d["t"][k],
            control_ms=d["cycle"][k],
            dispatch_ms=r["command_dispatch_dt_ms"],
            age_ms=1000 * r["vision_capture_age_s"],
            vision_seq=int(d["seq"][k]),
            vision_goal_y_mm=r["visual_status"]["tool_goal_b"][1] * 1000,
            yaw_before_scale=d["visual_rate"][k],
            yaw_scale=r["balance"]["yaw_scale"],
            target_delta=d["requested"][k],
            after_limit=d["applied"][k],
            bound=d["limit"][k],
            fr_rr_distance_mm=sep[k],
            four_foot_spread_mm=d["spread"][k],
        )
        for j, foot in enumerate(FEET):
            item[foot + "_lift_mm"] = d["lift"][k, j]
            item[foot + "_above_lowest_mm"] = d["relative"][k, j]
            item[foot + "_x_mm"] = d["leveled"][k, j, 0]
        csv_rows.append(item)
    csv_write("field_ticks.csv", csv_rows)
    frames = [w for w in windows(d) if w["shrink"] >= 40]
    assert len(frames) == 2
    fits = load(OUT / "tile_motion.json")["fits"]
    for num, (w, event) in enumerate(zip(frames, current["peak_events"]), 1):
        i, j = w["indices"]
        w["line"] = [i + d["line"], j + d["line"]]
        w["p95_low"] = np.percentile(d["spread"][i : j + 1], 95)
        w["raw_goal_mm"] = np.median([row["vision_goal_y_mm"] for row in csv_rows[i : j + 1]])
        w["ankle_goal_gap"] = np.median(d["cmd"][i - 1 : j, 9:13] - d["q"][i : j + 1, 9:13], axis=0)
        near = [f for f in fits if f["window"] == num]
        assert len(near) == 12
        w["tiles"] = {foot: summary([f["feet_mm"][a] for f in near]) for a, foot in enumerate(FEET)}
        w["body_tiles"] = summary([f["body_mm"] for f in near])
        w["event"] = event
        k = event["line"] - d["line"]
        assert np.ptp(d["seq"][k - 4 : k + 1]) == 0 and np.ptp(d["visual_rate"][k - 4 : k + 1]) < 1.0e-8
    prior = []
    for folder in sorted((DB / "r5p").glob("live_*_full")):
        old = measured(folder)
        for f in windows(old):
            if f["shrink"] >= 40:
                i, j = f["indices"]
                prior.append(
                    dict(
                        run=folder.name,
                        lo=f["lo"],
                        hi=f["hi"],
                        shrink=f["shrink"],
                        yaw=np.median(old["visual_rate"][i : j + 1]),
                        source=sha256((folder / "control.jsonl").read_bytes()).hexdigest(),
                    )
                )
    assert len(prior) == 2
    return dict(
        field=measures(d),
        windows=frames,
        older=prior,
        longest={i: peak_low(d, threshold=i) for i in (8, 10, 12, 15)},
        timing=current["cycle"],
    )


def verify():
    files = load(BUNDLE / "sha256.json")
    for name, h in files.items():
        assert sha256((BUNDLE / name).read_bytes()).hexdigest() == h, name
    print("local package verified", len(files))
    return len(files)


if __name__ == "__main__":
    count = verify()
    field = review_field(measured())
    replays = review_replay()
    rendered = render_trials()
    contact_rows = contacts()
    assert len(replays) == 75 and len(rendered) == 60
    print(len(replays), len(rendered), len(field["windows"]))
    write(
        OUT / "field_review.json",
        dict(
            local_files=count,
            **field,
            replays=replays,
            rendered=rendered,
            contact_windows=len(contact_rows),
            largest_sim_window=contact_rows[0],
        ),
    )
