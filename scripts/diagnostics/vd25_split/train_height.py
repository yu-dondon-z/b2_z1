"""Advance the line PI experiment with an explicit 45 mm lower-rim objective.
Only the vertical portion of the PI subspace is trainable. All offsets in
the physical scene are withheld from the policy. The long fixture is a stress
test, outside the mounting envelope used to fit the precision candidate.
"""

import json, argparse, time
from pathlib import Path
import numpy as np
import torch
from train_line import LineLoop
from batch import design, repeat, timings, TRAIN
from speed import source, WORK
from train_speed import score, errors, digest
from line import save_line


def simulate(e, p, seed, horizon, stress=False):
    k = len(p)
    n = e.n // k
    d = design(n, seed, 0.8)
    d["k"] = np.array([0, 1, 0, 4, 0, 5, 1, 0] * (n // 8 + 1))[:n]
    if stress:
        d["k"][:] = 3
    s = timings(d, horizon, seed + 1, e.b.noise)
    noise = errors(d, horizon, seed + 2, 0.8)
    # Correlated registration bias and occasional delayed vertical transitions.
    rng = np.random.default_rng(seed + 3)
    phase = np.arange(horizon)[:, None] / 50.0
    dz = rng.uniform(-0.014, 0.014, n) + rng.uniform(-0.016, 0.016, n) * np.sin(
        phase * rng.uniform(0.45, 1.6, n)
    )
    dz[:, ::4] = 0.0
    s[:, :, 5] += dz
    s[:, :, 3] -= 0.38 * dz
    y = e.rollout(np.repeat(p, n, 0), repeat(d, k), np.tile(s, (1, k, 1)), np.tile(noise, (1, k, 1)))
    stats = score(y)
    g = y[125:, :, 4]
    height95 = np.percentile(abs(g - 0.045), 95, axis=0)
    within = np.mean(abs(g - 0.045) <= 0.010, axis=0)
    loss = (
        3.8 * np.minimum(2.0, np.mean(abs(g - 0.045), axis=0) / 0.015)
        + 0.75 * height95 / 0.028
        + 0.8 * stats["z_rms"] / 0.009
        + 1.2 * (1.0 - within)
        + 0.9 * stats["tcp_std"] / 0.052
        + 0.35 * stats["acc"]
        + 0.80 * stats["tip95"] / 0.033
        + 0.40 * stats["gait"]
        + 0.40 * stats["progress"]
        + 1.45 * stats["rev"]
        + np.clip((0.019 - stats["gap"]) / 0.012, 0.0, 3.0) * 3.6
    )
    stats.update(error95=height95, hit=within, loss=np.where(stats["done"], loss, 30.0 + 0.12 * loss))
    return {key: value.reshape(k, n) for key, value in stats.items()}


def report(d, i):
    return {
        key: float(np.mean(v[i]) if key in ("done", "loss") else np.median(v[i])) for key, v in d.items()
    }


def main(args):
    path = TRAIN / args.name
    assert args.name.isidentifier()
    path.mkdir(exist_ok=False)
    seed = np.random.default_rng(3511)
    base = np.array(source("line1")["line_weights"])
    sl = np.array([6, 7, 8, 9, 10, 12])
    scale = np.zeros_like(base)
    scale[sl] = [0.62, 0.52, 1.8, 0.72, 0.72, 1.1]
    w = base.copy()
    m = np.zeros_like(w)
    v = m.copy()
    e = LineLoop(128, "speed2", args.threads, args.device)
    cfg = vars(args).copy()
    cfg.update(
        seed=3511,
        source=digest(WORK / "models/line1/policy.pt"),
        code={p.name: digest(p) for p in Path(__file__).parent.iterdir() if p.suffix in (".py", ".cpp")},
    )
    (path / "settings.json").write_text(json.dumps(cfg, indent=1))
    start = time.time()
    steps = 0
    bestloss = np.inf
    best = None
    for i in range(args.generations + 1):
        if i % 10 == 0 or i == args.generations:
            stats = simulate(e, np.stack([base, w]), 112279, 530)
            r = dict(
                gen=i,
                weights=w.tolist(),
                steps=steps,
                wall=time.time() - start,
                base=report(stats, 0),
                actor=report(stats, 1),
            )
            a = r["actor"]
            print(
                i,
                "loss,done,h,h_std,hit,gap,tip95,vstd",
                *[
                    round(a[c], 5)
                    for c in ("loss", "done", "clearance", "z_rms", "hit", "gap", "tip95", "tcp_std")
                ],
                flush=True,
            )
            with (path / "evaluation.jsonl").open("a") as f:
                f.write(json.dumps(r) + "\n")
            total = a["loss"] + 10.0 * (1.0 - a["done"])
            if i and total < bestloss:
                best = r
                bestloss = total
        if i == args.generations:
            break
        sigma = 0.32 * (1.0 - 0.68 * i / args.generations)
        delta = seed.normal(size=(8, len(w)))
        pop = w[None, :] + np.vstack((delta, -delta)) * scale * sigma
        sid = int(seed.integers(1000, 2**30))
        d = simulate(e, pop.clip(-4.0, 4.0), sid, 375)
        steps += int(d["nvalid"].sum())
        diff = (d["loss"][8:] - d["loss"][:8]).clip(-3.0, 3.0)
        grad = (diff.mean(1)[:, None] * delta).mean(0) / (2.0 * sigma) - 0.018 * (w - base)
        m = 0.75 * m + 0.25 * grad
        v = 0.90 * v + 0.10 * grad * grad
        lr = 0.16 * (1.0 - 0.80 * i / args.generations)
        w += scale * lr * m / (1.0 - 0.75 ** (i + 1)) / (np.sqrt(v / (1.0 - 0.90 ** (i + 1))) + 0.02)
        w = w.clip(-3.7, 3.7)
        with (path / "progress.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    dict(gen=i, weights=w.tolist(), steps=steps, seed=sid, loss=float(d["loss"].mean()))
                )
                + "\n"
            )
        if (i + 1) % 5 == 0:
            print(i + 1, round(time.time() - start, 1), steps, flush=True)
    assert best is not None
    w = np.array(best["weights"])
    stress = simulate(e, np.stack([base, w]), 118411, 540, True)
    hazard = dict(base=report(stress, 0), actor=report(stress, 1))
    print("extra long", hazard["actor"], flush=True)
    (path / "challenge.json").write_text(json.dumps(hazard, indent=2))
    origin = dict(
        parent="speed2",
        initial="line1",
        phase="height",
        algorithm="antithetic ES",
        generation=best["gen"],
        validation=best,
        total=steps,
        run=args.name,
    )
    for suffix, active, line_active in [
        ("", True, True),
        ("_off", False, True),
        ("_noline", True, False),
        ("_neither", False, False),
    ]:
        save_line(args.name + suffix, "speed2", w, origin, active, line_active)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--generations", type=int, default=46)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", default="cpu")
    torch.set_num_threads(1)
    with torch.jit.optimized_execution(False):
        main(p.parse_args())
