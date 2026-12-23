"""Score the nozzle motion against MuJoCo physics and the actual road centerline.
This file is never imported from the actor, camera pipeline or training simulator.
"""

import numpy as np
import csv
import argparse
from scores import m, rows, WORK, S, read


def trajectory(p):
    c = dict(np.load(p / "contacts.npz"))
    road = p / "ground.npy"
    if not road.exists():
        road = m.OUT / "arm_observation/closed/plus" / p.name / "ground.npy"
    stations = np.load(road)
    x, y = stations.T
    assert (np.diff(x) > 0).all()
    times = c["t"]
    tip = c["tip"]
    assert len(tip) == len(times)
    # One common method for archived R5S results and new models.
    dx, dy = np.gradient(tip[:, :2], 0.010, axis=0).T
    slope = (np.interp(tip[:, 0] + 0.015, x, y) - np.interp(tip[:, 0] - 0.015, x, y)) / 0.03
    tan = np.stack((np.ones_like(slope), slope), axis=1)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    vt = dx * tan[:, 0] + dy * tan[:, 1]
    return times, vt, tan, c


def speed_metrics(p):
    if not (p / "contacts.npz").is_file():
        return {}
    info = read(p / "summary.json")
    t, v, tan, c = trajectory(p)
    planned = float(info["case"]["stop_s"])
    valid = (t >= 2.40) & (t < min(planned, info["stop_s"]) - 0.01)
    if valid.sum() < 20:
        return {}
    speed = v[valid]
    dt = t[valid]
    gap = 1000.0 * c["gap"][valid]
    path = p / "ground.npy"
    if not path.exists():
        path = m.OUT / "arm_observation/closed/plus" / p.name / "ground.npy"
    stations = np.load(path)
    xx, yy = c["tip"][:, :2].T
    lateral = np.abs(yy[valid] - np.interp(xx[valid], *stations.T)) * 1000.0
    err = abs(speed - 0.2)
    acc = np.gradient(speed, 0.010)
    out = dict(
        tcp_samples=int(valid.sum()),
        tcp_mean=float(speed.mean()),
        tcp_std=float(speed.std()),
        simultaneous_pct=100.0
        * float(np.mean((abs(gap - 45.0) <= 10.0) & (err <= 0.05) & (lateral <= 20.0))),
        height_err95_mm=float(np.percentile(abs(gap - 45.0), 95)),
        tip_travel_x_m=float(xx[valid][-1] - xx[valid][0]),
        tcp_range05=float(np.percentile(speed, 5)),
        tcp_range95=float(np.percentile(speed, 95)),
        tcp_error_95=float(np.percentile(err, 95)),
        tcp_rmse=float(np.sqrt(np.mean(err**2))),
        reverse_pct=float(100.0 * np.mean(speed < 0.0)),
        reverse_travel_mm=float(-10.0 * np.minimum(0.0, speed).sum()),
        within20_pct=float(100.0 * np.mean(err <= 0.02)),
        within50_pct=float(100.0 * np.mean(err <= 0.05)),
        within100_pct=float(100.0 * np.mean(err <= 0.1)),
        tcp_accel_rms=float(np.mean(acc**2) ** 0.5),
        height_std_mm=float(gap.std()),
        height_45_10_pct=float(100.0 * np.mean(abs(gap - 45.0) <= 10.0)),
        cycle_count=int(np.sum((speed[1:] < 0.0) & (speed[:-1] >= 0.0))),
    )
    if (p / "velocity_gt.npz").exists():
        true = dict(np.load(p / "velocity_gt.npz"))
        n = len(true["time"])
        np.testing.assert_allclose(t[:n], true["time"], atol=1e-8)
        np.testing.assert_allclose(true["tip"], c["tip"][:n], atol=1e-8)
        vt = (tan[:n] * true["vec"][:, :2]).sum(1)
        span = valid[:n]
        diff = np.abs(v[:n] - vt)[span]
        out.update(
            derivative_mae=float(diff.mean()),
            vel_true_std=float(vt[span].std()),
            vel_true_mean=float(vt[span].mean()),
            vel_true_p95=float(np.percentile(abs(vt[span] - 0.2), 95)),
            vel_true_reverse_pct=float(100.0 * np.mean(vt[span] < 0)),
            vel_true_within50_pct=float(100.0 * np.mean(abs(vt[span] - 0.2) <= 0.05)),
        )
        sensor = dict(np.load(p / "velocity.npz"))
        s = sensor["time"]
        # The observable state is sampled on the policy clock. Interpolate ground truth for evaluation only.
        use = (s >= dt[0]) & (s < dt[-1])
        active = use & (sensor["speed"][:, 15] > 0.0)
        if np.any(active):
            v_est = sensor["speed"][active, 0]
            aligned = np.interp(s[active], t[:n], vt)
            residual = np.abs(v_est - aligned)
            out.update(
                est_valid_pct=float(100.0 * active.sum() / use.sum()),
                est_abs50=float(np.median(residual)),
                est_abs95=float(np.percentile(residual, 95)),
                est_bias=float(np.mean(v_est - aligned)),
                est_corr=float(np.corrcoef(v_est, aligned)[0, 1]),
                integrated_abs_peak=float(np.max(abs(sensor["speed"][active, 17]))),
                age95=float(np.percentile(sensor["input"][active, 74], 95)),
            )
            if sensor["speed"].shape[1] == 28:
                # Compare nominal FK height and point-to-line estimate against
                # the actual geometry at policy timestamps. Never fed back.
                estimate = sensor["speed"][active, 27]
                exact = np.interp(s[active], t, c["gap"])
                err_mm = (estimate - exact) * 1000.0
                out.update(
                    gap_est_bias_mm=float(np.median(err_mm)),
                    gap_est_abs95_mm=float(np.percentile(abs(err_mm), 95)),
                    gap_est_peak_mm=float(np.max(err_mm)),
                    gap_est_center_mm=float(np.median(estimate) * 1e3),
                )
                # Local signed normal distance, configured world x in the preferred forward direction.
                dist = (np.interp(xx, *stations.T) - yy) * tan[:, 0]
                target = np.interp(s[active], t, dist)
                line = sensor["speed"][active, 19:27]
                predicted = (line[:, 1] * line[:, 3] - line[:, 0] * line[:, 4]) * 0.2
                out.update(
                    line_est_abs95_mm=float(1e3 * np.percentile(abs(predicted - target), 95)),
                    line_int_peak_ms=float(np.max(abs(line[:, 5:8])) * 0.1),
                )
    return out


def prepared(folder):
    data = rows(folder)
    for r in data:
        p = folder.parent / r["file"]
        r.update(speed_metrics(p))
    return data


def historical():
    a = []
    with (S / "r5s_100.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            d = {}
            for k, v in r.items():
                if v == "":
                    continue
                if v in ("True", "False"):
                    d[k] = v == "True"
                else:
                    try:
                        d[k] = float(v)
                    except ValueError:
                        d[k] = v
            p = S / r["file"]
            d["case"] = int(d["case"])
            d.update(speed_metrics(p))
            a.append(d)
    assert len(a) == 100
    return a


def group(rows):
    return dict(
        n=len(rows),
        done=sum(bool(r["done"]) for r in rows),
        min_gap=min([r["gap_min"] for r in rows if "gap_min" in r] + [1e6]),
        **{
            k: float(np.median([r[k] for r in rows if k in r]))
            for k in (
                "low10",
                "long_low",
                "slip_mm_per_m",
                "p95_mm",
                "body_p95_mm",
                "speed_mps",
                "tcp_mean",
                "tcp_std",
                "reverse_pct",
                "within50_pct",
                "rim_median_mm",
                "height_std_mm",
                "vel_true_std",
                "est_abs95",
                "est_valid_pct",
            )
            if any(k in r for r in rows)
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+")
    a = parser.parse_args()
    for name in a.groups:
        data = historical() if name == "r5s" else prepared(WORK / name)
        if not data:
            continue
        m.table(WORK / (name + "_quality.csv"), data)
        for variant in sorted({(r["variant"], r["model"], r["series"], r["group"]) for r in data}):
            chosen = [r for r in data if (r["variant"], r["model"], r["series"], r["group"]) == variant]
            scores = group(chosen)
            print(*variant, *[round(x, 4) for x in scores.values()])


if __name__ == "__main__":
    main()
