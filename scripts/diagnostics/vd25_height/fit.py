"""Anti-paired ES for only the symmetric Z1 arm residual, offline."""

import argparse, json, time
import torch
import numpy as np
from paths import OUT, BASE, HERE, SRC, digest, save
from residual import Motor, DIM, CHANNELS, export
from batch import Batch, design, repeat, timings, TRAIN
from train_speed import errors, score


class Loop:
    def __init__(self, n, threads):
        self.n = n
        self.b = Batch(n, threads)
        self.model = torch.jit.script(Motor(n, True).eval())

    def run(self, p, seed, H, valid=False):
        # The same latency, camera noise, PI ramp and random outages apply to
        # each antithetic pair. The gate schedule is a proxy, not a camera.
        m = len(p)
        n = self.n // m
        assert n * m == self.n
        rng = np.random.default_rng(seed + 7)
        d = design(n, seed, 0.9)
        d["k"] = np.array([0, 1, 4, 0, 5, 1, 0, 0] * (n // 8 + 1))[:n]
        d["arm"] = rng.integers(49, 74, n)
        cmd = timings(d, H, seed + 1, self.b.noise)
        noise = errors(d, H, seed + 2, 0.6)
        starts = rng.uniform(2.6, 4.25, n)
        target = rng.uniform(0.74, 1.0, n)
        target[::2] = 1.0
        T = np.arange(H)[:, None] * 0.020
        gate = np.minimum(np.maximum(T - starts, 0.0), target)
        # Slow independent offsets, unaffected by physics truth.
        dz = rng.uniform(-0.010, 0.010, n) + rng.uniform(-0.011, 0.011, n) * np.sin(
            T * rng.uniform(0.45, 1.9, n)
        )
        dz[:, ::3] = 0.0
        cmd[:, :, 5] += dz
        cmd[:, :, 3] -= 0.38 * dz
        if not valid:
            # Simulate occasional retraction of an uncertain gain.
            drop = rng.random(n) < 0.12
            gate[:, drop] = np.minimum(gate[:, drop], np.clip(abs(T - 6.05) - 0.15, 0.0, 1.0))
        self.model.matrix.copy_(torch.as_tensor(np.repeat(p, n, axis=0).reshape(self.n, CHANNELS, 2)))
        obs = self.b.reset(repeat(d, m))
        x = np.empty((self.n, 82), np.float32)
        y = np.empty((H, self.n, 36), np.float32)
        state = torch.zeros(self.n, 22)
        for j, (u, eta, alpha) in enumerate(
            zip(np.tile(cmd, (1, m, 1)), np.tile(noise, (1, m, 1)), np.tile(gate, (1, m)))
        ):
            x[:, :77] = obs
            x[:, 76] *= eta[:, 4]
            x[:, 77:81] = eta[:, :4]
            x[:, 81] = alpha
            pair, state, _ = self.model(torch.from_numpy(x), state)
            act = self.model.combine(pair).contiguous().numpy()
            obs, y[j] = self.b.step(act, u)
        assert np.isfinite(y).all()
        a = score(y)
        z = y[230:, :, 4]
        v = y[230:, :, 32]
        err = abs(z - 0.045)
        std = z.std(0)
        vs = v.std(0)
        zv = np.diff(z, axis=0) / np.maximum(0.004, np.diff(y[230:, :, 1], axis=0))
        # Penalize vertical and tangential oscillations jointly, along with
        # contact, loss of progress, overcorrection, slip and tracking errors.
        hit = (err <= 0.010).mean(0)
        speed = (abs(v - 0.2) <= 0.05).mean(0)
        joint = ((err <= 0.010) & (abs(v - 0.2) <= 0.05) & (abs(y[230:, :, 13]) <= 0.02)).mean(0)
        loss = (
            1.9 * std / 0.007
            + 1.25 * vs / 0.048
            + 0.65 * zv.std(0) / 0.09
            + 0.85 * err.mean(0) / 0.008
            + 0.36 * np.percentile(err, 95, axis=0) / 0.016
            + 1.0 * (1.0 - hit)
            + 0.8 * (1.0 - speed)
            + 0.85 * (1.0 - joint)
            + 0.6 * a["acc"]
            + 0.6 * a["tip95"] / 0.031
            + 0.2 * a["gait"]
            + 0.4 * a["progress"]
            + 1.5 * a["rev"]
            + 4.0 * np.clip((0.021 - a["gap"]) / 0.01, 0.0, 3.0)
            + 1.5 * np.clip((np.abs(v.mean(0) - 0.2) - 0.008) / 0.015, 0.0, 2.0)
        )
        loss = np.where(a["done"], loss, 30.0 + 0.13 * loss)
        metrics = dict(
            loss=loss,
            steps=a["nvalid"],
            hit=hit,
            joint=joint,
            speed=speed,
            done=a["done"],
            zmed=np.median(z, axis=0),
            zstd=std,
            vstd=vs,
            zdot=zv.std(0),
            minimum=a["gap"],
            tip=a["tip95"],
        )
        return {k: t.reshape(m, n) for k, t in metrics.items()}


def train(a):
    assert a.tag.isidentifier() and list(TRAIN.glob("env_*.so"))
    work = OUT / "training" / a.tag
    work.mkdir(exist_ok=False, parents=True)
    rng = np.random.default_rng(a.seed)
    loop = Loop(128, a.threads)
    cfg = dict(
        vars(a),
        backbone=digest(BASE / "models/depth1/policy.pt"),
        code={
            p.name: digest(p)
            for p in [
                HERE / "residual.py",
                HERE / "fit.py",
                SRC / "arena.cpp",
                SRC / "batch.py",
                SRC / "velocity.py",
                SRC / "line.py",
                SRC / "train_speed.py",
                SRC / "depth_policy.py",
            ]
        },
    )
    save(work / "recipe.json", cfg)
    w = np.zeros(DIM)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    base = w.copy()
    start = time.monotonic()
    best = None
    steps = 0
    for i in range(a.generations + 1):
        if i % 8 == 0 or i == a.generations:
            d = loop.run(np.stack([base, w]), 739691, 525, True)

            def row(k):
                return {
                    s: float(
                        x[k].mean()
                        if s in ("done", "loss")
                        else np.min(x[k]) if s == "minimum" else np.median(x[k])
                    )
                    for s, x in d.items()
                }

            current = dict(
                gen=i,
                steps=steps,
                wall_s=time.monotonic() - start,
                baseline=row(0),
                trial=row(1),
                parameters=w.tolist(),
            )
            with (work / "eval.jsonl").open("a") as f:
                f.write(json.dumps(current, allow_nan=False) + "\n")
            print(
                i,
                round(current["wall_s"], 1),
                steps,
                *(
                    round(current["trial"][k], 5)
                    for k in ("loss", "done", "hit", "joint", "zstd", "vstd", "minimum")
                ),
                flush=True,
            )

            def loss(t):
                e = t["trial"]
                return e["loss"] + 15.0 * (1.0 - e["done"]) + 3.0 * max(0.0, 0.016 - e["minimum"]) / 0.016

            if best is None or loss(current) < loss(best):
                best = current
        if i == a.generations:
            break
        sigma = 0.072 * (1.0 - 0.77 * i / a.generations)
        delta = rng.normal(0.0, 1.0, (8, DIM))
        pop = np.clip(w + sigma * np.row_stack([delta, -delta]), -0.62, 0.62)
        seed = int(rng.integers(10000, 2**30))
        d = loop.run(pop, seed, 385)
        steps += int(d["steps"].sum())
        diff = (d["loss"][8:] - d["loss"][:8]).clip(-2.4, 2.4).mean(1)
        g = (diff[:, None] * delta).mean(0) / (2.0 * sigma) - 0.095 * w
        m = 0.77 * m + 0.23 * g
        v = 0.93 * v + 0.07 * g * g
        lr = 0.035 * (1.0 - 0.84 * i / a.generations)
        w = np.clip(
            w + lr * m / (1.0 - 0.77 ** (i + 1)) / (np.sqrt(v / (1.0 - 0.93 ** (i + 1))) + 0.015),
            -0.60,
            0.60,
        )
        with (work / "updates.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    dict(generation=i, seed=seed, loss=float(d["loss"].mean()), steps=steps, w=w.tolist())
                )
                + "\n"
            )
    assert best["gen"] > 0, "no improvement over zero"
    save(work / "choice.json", best)
    export(
        a.tag,
        best["parameters"],
        dict(
            method="Z1 encoder ES", generation=best["gen"], steps=steps, recipe=digest(work / "recipe.json")
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--seed", type=int, default=77631)
    parser.add_argument("--threads", type=int, default=7)
    parser.add_argument("--generations", type=int, default=88)
    torch.set_num_threads(1)
    with torch.inference_mode(), torch.jit.optimized_execution(False):
        train(parser.parse_args())
