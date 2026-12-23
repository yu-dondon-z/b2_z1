"""Train the Z1-only speed columns and, optionally, the gait and arm heads.

Each antithetic pair sees the same draw of initial condition, tool mount,
camera noise, dropped tangents, actuation latency and sensor errors. Rewards
are computed using post-physics TCP velocity, never the estimator output.
"""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from batch import TRAIN, WORK, Batch, design, repeat, timings
from policy import digest, N_LEG, D, ACTOR_HASH
from speed import SpeedPolicy, P, HISTORY, save, source, TUNE, matrices
from train import metrics, summary


def errors(draw, horizon, seed, level=1.0):
    n = len(draw["k"])
    rng = np.random.default_rng(seed)
    x = np.empty((horizon, n, 5), np.float32)
    x[:, :, 0] = 1.0 + level * rng.uniform(-0.08, 0.06, n)
    shift = rng.uniform(-0.025, 0.025, (n, 3))
    jitter = rng.normal(0.0, np.hypot(0.018, 0.008), (horizon, n, 3))
    spikes = (rng.random((horizon, n, 1)) < 0.04) * rng.uniform(-0.05, 0.05, (horizon, n, 3))
    x[:, :, 1:4] = level * (shift + jitter + spikes)
    # A lost image is held invalid for the period. Original visual guards are
    # independently exercised by the full-fidelity rig.
    x[:, :, 4] = np.repeat((rng.random(((horizon + 14) // 15, n)) > 0.04 * level).astype("f"), 15, axis=0)[
        :horizon
    ]
    return x


def score(y, beta=1.0, robust=False):
    r = metrics(y, precision=True)
    seg = y[125:]
    v = seg[:, :, 32]
    target = 0.20
    err = v - target
    step = (seg[1:, :, 1] - seg[:-1, :, 1]).clip(0.002, 0.050)
    acc = np.diff(v, axis=0) / step
    center = np.abs(seg[:, :, 33] + 0.85)
    drift = np.maximum(center - 0.04, 0.0)
    r.update(
        tcp_mean=v.mean(0),
        tcp_std=v.std(0),
        rev=(v < 0.0).mean(0),
        within50=(abs(err) <= 0.05).mean(0),
        within100=(abs(err) <= 0.10).mean(0),
        tcp95=np.percentile(abs(err), 95, axis=0),
        acc=np.mean(abs(acc), axis=0),
        stroke=np.percentile(center, 95, axis=0),
        z_rms=seg[:, :, 4].std(0),
    )
    fine = np.mean(np.exp(-((err / 0.035) ** 2)), axis=0)
    coarse = np.mean(np.exp(-((err / 0.12) ** 2)), axis=0)
    smooth = np.mean(np.minimum(9.0, (acc / 1.5) ** 2), axis=0)
    speed = (
        2.4 * (1.0 - fine)
        + 3.1 * (1.0 - coarse)
        + 0.26 * smooth
        + 2.35 * np.minimum(r["tcp_std"] / 0.10, 2.0)
        + 0.65 * np.clip(r["rev"] / 0.10, 0, 2.0)
        + 0.90 * np.abs(r["tcp_mean"] - 0.2) / 0.035
        + 1.10 * np.minimum(9.0, (drift / 0.06) ** 2).mean(0)
        + 0.62 * np.minimum(r["z_rms"] / 0.011, 2.0)
    )
    r["speedcost"] = speed
    # All safety, terminal, gait and stability terms are still evaluated.
    r["cost"] += beta * np.minimum(14.0, speed)
    if robust:
        # Additional checks for a late first valid frame and longitudinal drift.
        # Retain the hard collision and prior guard penalties.
        sag = np.maximum(0.0, 0.026 - r["gap"])
        jitter = (r["z_rms"] / 0.009).clip(0, 3)
        r["cost"] += 4.0 * np.clip(sag / 0.015, 0.0, 3.0) + 0.63 * jitter
        r["cost"] += 0.90 * np.clip(np.maximum(0.0, r["stroke"] - 0.027) / 0.016, 0, 3)
        r["cost"] += 2.45 * np.minimum(2.0, r["tcp_std"] / 0.055) + 0.47 * r["acc"].clip(0.0, 3.0)
    return r


class BatchLoop:
    def __init__(self, n, parent, threads=12, device="cuda", beta=1.0, robust=False):
        self.b = Batch(n, threads)
        self.n = n
        self.device = device
        self.beta = beta
        self.robust = robust
        cfg = source(parent)
        m = SpeedPolicy(np.tile(cfg["weights"], (n, 1)), cfg["lateral_arm"], n)
        if self.robust:
            m.actor.leg_gain = torch.ones(2 * n, 63)
            m.actor.arm_gain = torch.ones(2 * n, 70)
            self.a, self.l = (val.to(device) for val in matrices())
        m.randomize = True
        self.model = torch.jit.script(m.to(device).eval())
        self.gains = np.array(cfg["weights"])
        self.mask = cfg["lateral_arm"]

    @torch.inference_mode()
    def rollout(self, p, draw, seq, noise, record=False):
        b = self.b
        p = torch.as_tensor(p, device=self.device, dtype=torch.float32)
        self.model.actor.gait.copy_(p[:, :N_LEG])
        self.model.actor.tool.copy_(p[:, N_LEG:D])
        self.model.adapter.copy_(p[:, D : D + P].reshape(-1, 3, 3))
        if self.robust:
            scaled = p[:, D + P :].repeat(2, 1)
            self.model.actor.leg_gain.copy_(1.0 + scaled @ self.l)
            self.model.actor.arm_gain.copy_(1.0 + scaled @ self.a)
        y = np.empty((len(seq), self.n, 36), np.float32)
        h = torch.zeros((self.n, HISTORY), device=self.device)
        x = np.empty((len(draw["k"]), 81), np.float32)
        log = []
        obs = b.reset(draw)
        model = self.model
        for i, u in enumerate(seq):
            x[:, :77] = obs
            x[:, 76] *= noise[i, :, 4]
            x[:, 77:] = noise[i, :, :4]
            pair, h, r = model(torch.from_numpy(x).to(self.device), h)
            act = model.combine(pair).contiguous().cpu().numpy()
            obs, y[i] = b.step(act, u)
            if record:
                log.append(r.cpu().numpy())
        if not np.isfinite(y).all():
            raise RuntimeError("nonfinite simulation")
        return (y, np.asarray(log)) if record else y

    def sample(self, w, horizon, seed, level=1.0, noise=1.0, record=False):
        variants = len(w)
        n = self.n // variants
        assert n * variants == self.n
        draw = design(n, seed, level)
        seq = timings(draw, horizon, seed + 99, self.b.noise)
        if self.robust:
            # Fit offset and residual calibration drift stay correlated over a clip.
            # Deliberately include simultaneous low z and saturated lateral target.
            rng = np.random.default_rng(seed + 134)
            progress = np.arange(horizon)[:, None] / 50.0
            plane = rng.uniform(-0.022, 0.018, n) + rng.uniform(-0.024, 0.024, n) * np.sin(
                progress * rng.uniform(0.5, 1.25, n) + rng.uniform(-2.0, 2.0, n)
            )
            plane[:, ::4] = 0.0
            plane[:, 1::6] = np.clip((progress - 4.6) * 0.015, -0.033, 0.021)
            seq[:, :, 5] += plane
            seq[:, :, 3] -= 0.38 * plane
            seq[:, :, 4] += rng.uniform(-0.006, 0.006, n)
            draw["bias"][1::6] = -0.086
            draw["delay"][1::6] = 8
            draw["mu"][1::6] = 1.0
        obs_noise = errors(draw, horizon, seed + 116, noise)
        y = self.rollout(
            np.repeat(w, n, axis=0),
            repeat(draw, variants),
            np.tile(seq, (1, variants, 1)),
            np.tile(obs_noise, (1, variants, 1)),
            record,
        )
        if record:
            return y
        stats = score(y, self.beta, self.robust)
        return {k: v.reshape(variants, n) for k, v in stats.items()}


def evaluate(e, w, gen, seed, horizon):
    zero = w.copy()
    zero[D : D + P] = 0.0
    rows = e.sample(np.stack((zero, w)), horizon, seed, 1.0, 0.65)
    stats = dict(gen=gen, off=summary(rows, 0), on=summary(rows, 1))
    for key in ("off", "on"):
        print(
            gen,
            key,
            "cost,done,body,tcp,low,tip95,gap,apex,std,rev,a,hit50",
            *[
                round(stats[key][k], 5)
                for k in (
                    "cost",
                    "done",
                    "speed",
                    "tcp_mean",
                    "low",
                    "tip95",
                    "gap",
                    "clearance",
                    "tcp_std",
                    "rev",
                    "acc",
                    "within50",
                )
            ],
            flush=True,
        )
    return stats


def train(args):
    path = TRAIN / args.name
    assert args.name.isidentifier()
    path.mkdir(exist_ok=False)
    cfg = vars(args).copy()
    cfg.update(
        baseline=ACTOR_HASH,
        source=digest(WORK / "models" / args.parent / "policy.pt"),
        code={p.name: digest(p) for p in Path(__file__).parent.iterdir() if p.suffix in (".py", ".cpp")},
    )
    (path / "settings.json").write_text(json.dumps(cfg, indent=1))
    k = args.directions
    env = BatchLoop(args.batch * 2 * k, args.parent, args.threads, args.device, args.beta, args.robust)
    par = source(args.parent)
    initial = np.array(par.get("speed_weights", np.zeros(P))).reshape(-1)
    w = np.r_[env.gains, initial]
    scale = np.r_[np.full(N_LEG, args.legs), np.full(D - N_LEG, args.arm), np.full(P, args.feedback)]
    if args.robust:
        w = np.r_[w, par.get("tuned", np.zeros(TUNE))]
        scale = np.r_[scale, np.full(TUNE, args.tuning)]
    if args.interp > 0:
        w[:N_LEG] = (1.0 - args.interp) * w[:N_LEG] + args.interp * np.array(
            source(args.interp_source)["weights"][:N_LEG]
        )
    rng = np.random.default_rng(args.seed)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    t0 = time.time()
    steps = 0
    best = None
    bestloss = np.inf
    for i in range(args.generations + 1):
        if i % args.eval_every == 0 or i == args.generations:
            stats = evaluate(env, w, i, args.validation_seed, args.valhorizon)
            report = dict(**stats, steps=steps, elapsed=time.time() - t0, params=w.tolist())
            with (path / "evaluation.jsonl").open("a") as f:
                f.write(json.dumps(report) + "\n")
            s = stats["on"]
            total = s["cost"] + 10.0 * (1.0 - s["done"])
            np.save(path / ("generation_%03d.npy" % i), w)
            if total < bestloss and (i > 0 or np.any(initial)):
                best = report
                bestloss = total
        if i == args.generations:
            break
        length = int(args.horizon * (0.85 + 0.15 * i / args.generations))
        seed = int(rng.integers(111, 2**30))
        vectors = rng.normal(size=(k, len(w)))
        noise = args.sigma * (1.0 - 0.72 * i / args.generations)
        pop = w[None, :] + scale * noise * np.concatenate((vectors, -vectors))
        stats = env.sample(pop.clip(-3.5, 3.5), length, seed, 0.7 + 0.3 * min(1.0, i / 25), args.noise)
        steps += int(stats["nvalid"].sum())
        bound = 5.4 if args.robust else (3.4 if args.legs else 2.35)
        dist = np.clip(stats["cost"][k:] - stats["cost"][:k], -bound, bound)
        grad = (dist.mean(1)[:, None] * vectors).mean(0) / (2.0 * noise)
        grad -= 0.018 * w
        m = 0.78 * m + 0.22 * grad
        v = 0.92 * v + 0.08 * grad * grad
        lr = args.lr * (1.0 - 0.80 * i / args.generations)
        w += scale * lr * m / (1.0 - 0.78 ** (i + 1)) / (np.sqrt(v / (1.0 - 0.92 ** (i + 1))) + 0.03)
        w = w.clip(-3.2, 3.2)
        info = dict(
            gen=i,
            params=w.tolist(),
            seed=seed,
            loss=float(np.mean(stats["cost"])),
            steps=steps,
            completion=float(stats["done"].mean()),
            std=float(np.median(stats["tcp_std"])),
        )
        with (path / "progress.jsonl").open("a") as f:
            f.write(json.dumps(info) + "\n")
        if (i + 1) % 5 == 0:
            print(i + 1, steps, round(time.time() - t0, 2), info["loss"], info["std"], flush=True)
    w = np.asarray(best["params"])
    provenance = dict(
        phase="VF4_speed",
        algorithm="antithetic ES",
        run=args.name,
        parent=args.parent,
        generation=best["gen"],
        transitions_to_selection=best["steps"],
        total=steps,
        on=best["on"],
        off=best["off"],
    )
    print("select", best["gen"], steps, w[D:])
    for active in (True, False):
        save(
            args.name if active else args.name + "_off",
            w[:D],
            env.mask,
            w[D : D + P],
            provenance,
            active,
            w[D + P :] if args.robust else None,
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--parent", default="es2")
    p.add_argument("--generations", type=int, default=55)
    p.add_argument("--directions", type=int, default=8)
    p.add_argument("--threads", type=int, default=13)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--horizon", type=int, default=410)
    p.add_argument("--valhorizon", type=int, default=550)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=911379)
    p.add_argument("--validation-seed", type=int, default=713675)
    p.add_argument("--device", default="cuda")
    p.add_argument("--interp", type=float, default=0.22)
    p.add_argument("--interp-source", default="iso1")
    p.add_argument("--legs", type=float, default=0.0)
    p.add_argument("--arm", type=float, default=0.0)
    p.add_argument("--feedback", type=float, default=1.0)
    p.add_argument("--sigma", type=float, default=0.36)
    p.add_argument("--lr", type=float, default=0.19)
    p.add_argument("--noise", type=float, default=0.9)
    p.add_argument("--beta", type=float, default=1.45)
    p.add_argument("--robust", action="store_true")
    p.add_argument("--tuning", type=float, default=1.0)
    train(p.parse_args())
