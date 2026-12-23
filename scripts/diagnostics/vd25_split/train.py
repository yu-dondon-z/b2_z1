"""Antithetic evolution strategies on MuJoCo rollouts. The split MLPs are copied,
then 38 coefficients of their feedback layers are trained with whole-episode returns.
Training never opens a camera or calls a robot control loop.
"""

import argparse
from pathlib import Path
import time
import json
import numpy as np
import torch
from batch import Batch, TRAIN, WORK, design, timings, repeat
from policy import Split, D, N_LEG, MEM, save_policy, digest, ACTOR_HASH


def metrics(y, precision=False):
    """Per-episode losses and diagnostics. Truncations incur a separate terminal penalty."""
    horizon, N = y.shape[:2]
    status = y[-1, :, 0]
    finished = status == 0.0
    start = 125
    track = y[start:]
    speed = (y[-1, :, 6] - y[start, :, 6]) / np.maximum(1.0, y[-1, :, 1] - y[start, :, 1])
    peak = np.max(y[:, :, 3], axis=0)
    gap = np.min(y[:, :, 4], axis=0)
    jump = np.max(y[:, :, 2], axis=0)
    # Diagonal pairs, measured against the lowest foot in this frame.
    z = track[:, :, 23:27]
    dz = z - np.min(z, axis=2, keepdims=True)
    pair = np.maximum(dz[:, :, :2], dz[:, :, 3:1:-1])
    t = track[:, :, 1:2]
    low = pair <= 0.010
    since = np.maximum.accumulate(np.where(low, t[0], t), axis=0)
    lowmax = np.max(t - since, axis=(0, 2))
    lift = np.mean(dz > 0.015, axis=0)
    lift_min = lift.min(1)
    asym = lift.max(1) - lift.min(1)
    mean_height = track[:, :, 4].mean(0)
    height_var = track[:, :, 4].std(0)

    def residual(k):
        abs_err = np.abs(track[:, :, k])
        return abs_err.mean(0), np.percentile(abs_err, 95, axis=0)

    tip, tip95 = residual(13)
    body, body95 = residual(12)
    # Penalize unstable stepping and changes in pitch as well as tracking the tool.
    attitude = np.mean(np.abs(track[:, :, 21:23]), axis=(0, 2))
    gait = (
        1.20 * np.clip((lowmax - 0.52) / 0.40, 0, 2.40)
        + 1.6 * np.clip((0.16 - lift_min) / 0.14, 0, 1)
        + 0.5 * np.clip(asym / 0.08, 0, 3)
        + 0.45 * attitude / 0.15
        + 0.7 * np.maximum(0.0, peak - 5.6)
        + 0.75 * np.maximum(0.0, jump - 0.31) / 0.14
    )
    progress = 1.45 * np.minimum(4.0, np.abs(speed - 0.2) / 0.018)
    lateral = 0.98 * body / 0.026 + 0.58 * body95 / 0.050 + 1.55 * tip / 0.032 + 1.26 * tip95 / 0.058
    height = (
        0.90 * np.abs(mean_height - 0.055) / 0.020
        + 0.34 * height_var / 0.010
        + 2.2 * np.clip((0.020 - gap) / 0.015, 0.0, 3.0)
    )
    terminal = (~finished) * (16.0 + 7.0 * (1.0 - y[-1, :, 1] / (horizon * 0.022)))
    if precision:
        # Prioritize the slower foot, measured workpoint and straight-line drift.
        heading_error = np.mean(np.abs(track[:, :, 30]), axis=0)
        gait += 0.6 * np.clip((lowmax - 0.62) / 0.13, 0.0, 2.0) + 0.5 * np.maximum(
            0.0, (0.175 - lift_min) / 0.04
        )
        lateral = (
            0.7 * body / 0.025
            + 0.41 * body95 / 0.050
            + 1.48 * tip / 0.017
            + 1.05 * tip95 / 0.038
            + 0.48 * heading_error / 0.05
        )
        height = (
            0.8 * np.abs(mean_height - 0.061) / 0.018
            + 0.25 * height_var / 0.01
            + 2.9 * np.clip((0.021 - gap) / 0.011, 0.0, 3.0)
        )
        terminal *= 1.4
    loss = gait + progress + lateral + height
    cost = np.where(finished, loss, terminal + np.clip(loss, 0.0, 16.0) * 0.65)
    return dict(
        cost=cost,
        gait=gait,
        progress=progress,
        lateral=lateral,
        height=height,
        done=finished,
        tip=tip,
        tip95=tip95,
        body95=body95,
        speed=speed,
        gap=gap,
        clearance=mean_height,
        peak=peak,
        jump=jump,
        low=lowmax,
        lift=lift_min,
        attitude=attitude,
        asym=asym,
        nvalid=np.sum(y[:, :, 0] == 0.0, axis=0),
    )


class Rollout:
    def __init__(self, n, threads=12, device="cuda", lateral_arm=1.0, precision=False):
        self.env = Batch(n, threads)
        self.n = n
        self.device = device
        self.precision = precision
        self.policy = torch.jit.script(Split(lateral_arm).set_weights(np.zeros((n, D))).eval().to(device))

    @torch.inference_mode()
    def simulate(self, w, draw, sequence, history=False):
        env = self.env
        h = torch.zeros((self.n, MEM), device=self.device)
        x = env.reset(draw)
        y = np.empty((len(sequence), self.n, 36), np.float32)
        xh = np.empty((len(sequence), self.n, 77), np.float32) if history else None
        p = self.policy
        values = torch.as_tensor(w, device=self.device, dtype=torch.float32).reshape(-1, D)
        p.gait.copy_(values[:, :N_LEG])
        p.tool.copy_(values[:, N_LEG:])
        for i, ext in enumerate(sequence):
            if history:
                xh[i] = x
            pair, h = p(torch.from_numpy(x).to(self.device), h)
            action = p.combine(pair).contiguous().cpu().numpy()
            x, y[i] = env.step(action, ext)
        if not np.isfinite(y).all():
            raise RuntimeError("invalid training sample")
        return (y, xh) if history else y

    def matched(self, w, horizon, seeds, level=1.0):
        count = len(w)
        batch = self.n // count
        assert count * batch == self.n
        draw = design(batch, seeds, level)
        seq = timings(draw, horizon, seeds + 111, self.env.noise)
        y = self.simulate(np.repeat(w, batch, axis=0), repeat(draw, count), np.tile(seq, (1, count, 1)))
        return {k: v.reshape(count, batch) for k, v in metrics(y, self.precision).items()}


def summary(d, j):
    return {
        k: round(float(np.mean(v[j]) if k in ("done", "cost") else np.median(v[j])), 6)
        for k, v in d.items()
    }


def validation(envs, w, gen, horizon, level, seed=3648671):
    rows = envs.matched(np.stack([np.zeros(D), w]), horizon, seed, level)
    return dict(gen=gen, base=summary(rows, 0), actor=summary(rows, 1))


def display(row):
    for k in ("base", "actor"):
        r = row[k]
        print(
            row["gen"],
            k,
            "loss, done, speed, diag, peak, body95, tip95, height, min, lift",
            *[
                r[col]
                for col in (
                    "cost",
                    "done",
                    "speed",
                    "low",
                    "peak",
                    "body95",
                    "tip95",
                    "clearance",
                    "gap",
                    "lift",
                )
            ],
            flush=True,
        )


def train(args):
    g = args.generations
    k = args.directions
    train_dir = TRAIN / args.name
    assert args.name.isidentifier()
    train_dir.mkdir(exist_ok=False)
    rng = np.random.default_rng(args.seed)
    cfg = vars(args).copy()
    cfg.update(
        source_actor=ACTOR_HASH,
        models={p.name: digest(p) for p in sorted((TRAIN / "snapshots").glob("*"))},
        code={
            p.name: digest(p)
            for p in sorted(Path(__file__).parent.glob("*.*"))
            if p.suffix in (".py", ".cpp")
        },
        noise=digest(TRAIN / "noise.npy"),
        sensor=digest(TRAIN / "camera.npy"),
    )
    (train_dir / "settings.json").write_text(json.dumps(cfg, indent=1))
    env = Rollout(args.batch * 2 * k, args.threads, args.device, args.mask, args.precision)
    if args.initial:
        w = np.array(
            json.loads((WORK / "models" / args.initial / "model.json").read_text())["weights"], float
        )
    else:
        w = np.zeros(D)
    print("start", args.name, "N", env.n, flush=True)
    steps = 0
    t0 = time.time()
    m = np.zeros(D)
    v = m.copy()
    rows = []
    best = None
    bestscore = np.inf
    for i in range(g + 1):
        if i % args.check == 0 or i == g:
            report = validation(env, w, i, args.valhorizon, 1.0)
            display(report)
            result = dict(**report, weights=w.tolist(), steps=steps, wall=round(time.time() - t0, 3))
            with (train_dir / "evaluation.jsonl").open("a") as f:
                f.write(json.dumps(result) + "\n")
            np.save(train_dir / ("generation_%03d.npy" % i), w)
            score = report["actor"]["cost"] - report["actor"]["done"] * 6.0
            if score < bestscore:
                bestscore = score
                best = result
        if i == g:
            break
        # Antithetic directions use exactly the same terrain, timing and noise.
        delta = rng.normal(size=(k, D))
        if args.stage == "legs":
            delta[:, N_LEG:] = 0.0
        if args.stage == "arm":
            delta[:, :N_LEG] = 0.0
        if args.stage == "joint":
            delta[: k // 4, N_LEG:] = 0.0
            delta[k // 4 : k // 2, :N_LEG] = 0.0
        sigma = args.sigma * (1.0 - 0.65 * i / g)
        pop = w[None, :] + sigma * np.concatenate([delta, -delta])
        h = int(args.horizon * (0.8 + 0.2 * i / g))
        seed = int(rng.integers(0, 19999999))
        stats = env.matched(pop.clip(-3.0, 3.0), h, seed, 0.57 + 0.43 * min(i / (g * 0.45), 1.0))
        steps += int(stats["nvalid"].sum())
        cost = stats["cost"]
        # Average clipped, per-scene differences. Preserve the failure penalty but
        # stop a single exceptional trajectory from dominating all gradient directions.
        advantage = np.clip(cost[k:] - cost[:k], -6.0, 6.0).mean(axis=1)
        grad = (advantage[:, None] * delta).mean(axis=0) / (2.0 * sigma)
        grad -= 0.026 * w
        if args.stage == "legs":
            grad[N_LEG:] = 0.0
        if args.stage == "arm":
            grad[:N_LEG] = 0.0
        m = 0.8 * m + 0.2 * grad
        v = 0.93 * v + 0.07 * (grad * grad)
        rate = args.lr * (1.0 - 0.8 * i / g)
        w += rate * m / (1.0 - 0.8 ** (i + 1)) / (np.sqrt(v / (1.0 - 0.93 ** (i + 1))) + 0.08)
        w = np.clip(w, -2.7, 2.7)
        rows.append(
            dict(
                gen=i,
                weights=w.tolist(),
                loss=float(cost.mean()),
                steps=steps,
                seed=seed,
                mean_gradient=float(np.mean(abs(grad))),
                passed=float(stats["done"].mean()),
            )
        )
        with (train_dir / "progress.jsonl").open("a") as f:
            f.write(json.dumps(rows[-1]) + "\n")
        if (i + 1) % 5 == 0:
            print(
                i + 1,
                steps,
                round(time.time() - t0, 1),
                round(cost.mean(), 4),
                round(float(stats["done"].mean()), 3),
                flush=True,
            )
    origin = dict(
        algorithm="antithetic ES",
        phase=args.stage,
        run=args.name,
        initial=args.initial,
        generation=best["gen"],
        steps_to_selection=best["steps"],
        total_valid_transitions=steps,
        validation=best["actor"],
    )
    print("selected", origin)
    save_policy(args.name, np.array(best["weights"]), origin, args.mask)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--generations", type=int, default=60)
    p.add_argument("--directions", type=int, default=12)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--check", type=int, default=10)
    p.add_argument("--horizon", type=int, default=500)
    p.add_argument("--valhorizon", type=int, default=640)
    p.add_argument("--device", default="cuda")
    p.add_argument("--stage", choices=["legs", "arm", "joint"], default="joint")
    p.add_argument("--initial", default="")
    p.add_argument("--mask", type=float, default=1.0)
    p.add_argument("--precision", action="store_true")
    p.add_argument("--sigma", type=float, default=0.43)
    p.add_argument("--lr", type=float, default=0.16)
    p.add_argument("--seed", type=int, default=883025)
    train(p.parse_args())
