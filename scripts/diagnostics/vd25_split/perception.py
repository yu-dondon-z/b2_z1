"""Fit a simulation-only observation model. Only regular training routes, no R5S holdout."""

import json
import numpy as np
from scipy.spatial.transform import Rotation
from scores import WORK, m


def samples(group):
    for p in sorted((WORK / group).glob("end/*/offset_+0/long_*")):
        if not (p / "feet.npz").exists():
            continue
        road = np.load(m.OUT / "arm_observation/closed/plus" / p.name / "ground.npy")
        f = np.load(p / "feet.npz")
        c = np.load(p / "contacts.npz")
        e = json.loads((p / "events.json").read_text())
        assert np.allclose(f["t"], [r["t"] for r in e[: len(f["t"])]])
        tool = f["tool"]
        for i, r in enumerate(e[: len(tool) - 1]):
            if e[i + 1]["seq"] == r["seq"] or not r["measured"] or r["t"] < 2.75:
                continue
            t = r["t"] - r["age"]
            a = c["base"][np.abs(c["t"] - t).argmin()]
            x, y, z = a[:3]
            rot = Rotation.from_quat(a[[4, 5, 6, 3]]).as_matrix()
            yaw = np.arctan2(rot[1, 0], rot[0, 0])
            offsets = np.array([-1.12, 0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.50])
            path = (np.interp(x + offsets, *road.T) - y - np.sin(yaw) * offsets) * np.cos(yaw)
            X = np.r_[1.0, rot[2, 0], rot[2, 1], z - 0.51, path]
            change = tool[i, :3] - tool[i - 1, :3]
            yield X, np.r_[r["raw"], tool[i, :3]], np.linalg.norm(change) < 0.00498


def fit():
    out = WORK / "training"
    out.mkdir(exist_ok=True)
    data = []
    for group in ["baseline", "commands"]:
        x, y, valid = map(np.array, zip(*samples(group)))
        good = [(np.abs(y[:, 0]) < 0.76), valid, (np.abs(y[:, 2]) < 0.0799) & valid, valid]
        data.append((x, y, good))
        if group == "baseline":
            # The front fit only has access to forward stations. The back fit uses one rear station.
            w = np.zeros((4, 12))
            for k, mask in enumerate(good):
                ids = ([0, 1, 2, 3] + list(range(5, 12))) if k == 0 else [0, 1, 2, 3, 4]
                a = x[mask][:, ids]
                w[k, ids] = np.linalg.solve(a.T @ a + 0.001 * np.eye(a.shape[1]), a.T @ y[mask, k])
            np.save(out / "camera.npy", w)
            print(np.round(w, 5))
        err = x @ w.T - y
        err[:, 2] = np.clip((x @ w.T)[:, 2], -0.08, 0.08) - y[:, 2]
        print(group, len(y), np.round(np.percentile(np.abs(err), [50, 95], axis=0), 4))
    # Keep a small resampling bank, with the front and rear residuals paired.
    x, y, good = data[0]
    use = good[0] & good[2]
    residual = (y - x @ w.T)[use]
    np.save(
        out / "noise.npy",
        np.clip(residual, -np.array([0.15, 0.012, 0.02, 0.015]), np.array([0.15, 0.012, 0.02, 0.015])),
    )
    return w


if __name__ == "__main__":
    fit()
