"""Fit the no-depth Z1 residual on paired independent MuJoCo draws."""

import argparse, time, json
import numpy as np
import torch
from paths import BASE, OUT, HERE, SRC, save, digest, read
from neutral import Neutral, NCOEF, export
from batch import Batch, design, timings, repeat
from train_speed import errors, score


class Engine:
    def __init__(self, n, threads):
        self.n = n
        self.b = Batch(n, threads)
        self.model = torch.jit.script(Neutral(n, True).eval())

    def run(self, params, seed, horizon):
        m = len(params)
        n = self.n // m
        assert m * n == self.n and np.max(abs(params[0])) == 0.0
        rng = np.random.default_rng(seed + 3)
        d = design(n, seed, 0.9)
        d["k"] = np.resize([0, 1, 3, 0, 5, 2, 4, 3], n)
        d["arm"] = rng.integers(48, 75, n)
        cmd = timings(d, horizon, seed + 1, self.b.noise)
        noise = errors(d, horizon, seed + 2, 0.64)
        dz = rng.uniform(-0.01, 0.01, n)
        cmd[:, :, 5] += dz
        cmd[:, :, 3] -= 0.38 * dz
        self.model.m.matrix[:, :8].copy_(torch.as_tensor(np.repeat(params, n, 0).reshape(self.n, 8, 2)))
        obs = self.b.reset(repeat(d, m))
        x = np.empty((self.n, 81), np.float32)
        y = np.empty((horizon, self.n, 36), np.float32)
        state = torch.zeros(self.n, 22)
        for i, (u, v) in enumerate(zip(np.tile(cmd, (1, m, 1)), np.tile(noise, (1, m, 1)))):
            x[:, :77] = obs
            x[:, 76] *= v[:, 4]
            x[:, 77:] = v[:, :4]
            pair, state, _ = self.model(torch.from_numpy(x), state)
            obs, y[i] = self.b.step(self.model.combine(pair).contiguous().numpy(), u)
        assert np.isfinite(y).all()
        d = score(y)
        z = y[125:, :, 4]
        z0 = z.mean(0)
        zv = np.diff(z, axis=0) / np.maximum(0.004, np.diff(y[125:, :, 1], axis=0))
        reference = np.tile(z0[:n], m)
        target = np.tile(d["gap"][:n], m)
        # Reward smoother movement at the reference height, with a stronger
        # penalty on downward shifts and on worse minimum clearance.
        loss = (
            2.5 * d["z_rms"] / 0.007
            + 3.2 * d["tcp_std"] / 0.045
            + 0.65 * np.maximum(0.0, d["tcp_std"] - np.tile(d["tcp_std"][:n], m)) / 0.010
            + 1.1 * zv.std(0) / 0.09
            + 0.5 * d["tip95"] / 0.029
            + 0.3 * d["gait"]
            + 0.55 * d["progress"]
            + 0.52 * d["acc"]
            + 0.8 * d["rev"]
            + 0.52 * abs(z0 - reference) / 0.005
            + 1.1 * np.maximum(0.0, reference - z0 - 0.0005) / 0.003
            + 0.95 * np.maximum(0.0, target - d["gap"] - 0.001) / 0.005
            + 4.0 * np.clip((0.021 - d["gap"]) / 0.011, 0.0, 3.0)
        )
        loss = np.where(d["done"], loss, 35.0 + 0.1 * loss)
        data = dict(
            loss=loss,
            done=d["done"],
            gap=d["gap"],
            steps=d["nvalid"],
            zstd=d["z_rms"],
            zdot=zv.std(0),
            vstd=d["tcp_std"],
            err=z0 - reference,
            tip95=d["tip95"],
        )
        return {k: t.reshape(m, n) for k, t in data.items()}


def train(a):
    dest = OUT / "training" / a.tag
    dest.mkdir(parents=True, exist_ok=False)
    code = [
        HERE / "neutral.py",
        HERE / "fit_neutral.py",
        HERE / "residual.py",
        SRC / "train_speed.py",
        SRC / "batch.py",
        SRC / "arena.cpp",
    ]
    cfg = dict(
        vars(a),
        base=digest(BASE / "models/line1/policy.pt"),
        warm=digest(OUT / "models/steady1/model.json"),
        sources={f.name: digest(f) for f in code},
    )
    save(dest / "recipe.json", cfg)
    zero = np.zeros(NCOEF)
    w = np.asarray(read(OUT / "models/steady1/model.json")["residual"])[:8].flatten() * 0.28
    g1 = zero.copy()
    g2 = zero.copy()
    e = Engine(136, a.threads)
    rng = np.random.default_rng(a.seed)
    best = None
    steps = 0
    start = time.monotonic()
    for i in range(a.generations + 1):
        if i % 8 == 0 or i == a.generations:
            p = e.run(np.stack([zero, w]), 583673, 504)

            def metrics(j):
                return {
                    k: float(
                        v[j].mean()
                        if k in ("loss", "done")
                        else v[j].min() if k == "gap" else np.median(v[j])
                    )
                    for k, v in p.items()
                }

            row = dict(
                gen=i,
                steps=steps,
                seconds=time.monotonic() - start,
                base=metrics(0),
                current=metrics(1),
                weights=w.tolist(),
            )
            with (dest / "eval.jsonl").open("a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            for k in ["base", "current"] if i == 0 else ["current"]:
                print(
                    i,
                    k,
                    steps,
                    round(row["seconds"], 1),
                    *(round(row[k][key], 6) for key in ("loss", "done", "gap", "zstd", "vstd", "err")),
                    flush=True,
                )

            def rating(v):
                j = v["current"]
                return (
                    j["loss"]
                    + 15 * (1 - j["done"])
                    + 3.0 * max(0.0, v["base"]["gap"] - 0.002 - j["gap"]) / 0.012
                )

            if best is None or rating(row) < rating(best):
                best = row
        if i == a.generations:
            break
        sigma = 0.048 * (1.0 - 0.74 * i / a.generations)
        delta = rng.normal(size=(8, NCOEF))
        pop = np.vstack([zero, np.clip(w + sigma * np.vstack([delta, -delta]), -0.62, 0.62)])
        sid = int(rng.integers(1000, 2**30))
        d = e.run(pop, sid, 350)
        steps += int(d["steps"].sum())
        losses = d["loss"][1:]
        contrast = (losses[8:] - losses[:8]).clip(-1.8, 1.8).mean(1)
        grad = (contrast[:, None] * delta).mean(0) / (2.0 * sigma) - 0.05 * w
        g1 = 0.71 * g1 + 0.29 * grad
        g2 = 0.92 * g2 + 0.08 * grad * grad
        lr = 0.03 * (1.0 - 0.87 * i / a.generations)
        w = np.clip(
            w + lr * g1 / (1.0 - 0.71 ** (i + 1)) / (np.sqrt(g2 / (1.0 - 0.92 ** (i + 1))) + 0.025),
            -0.60,
            0.60,
        )
        with (dest / "updates.jsonl").open("a") as f:
            f.write(json.dumps(dict(gen=i, seed=sid, steps=steps, w=w.tolist())) + "\n")
    assert best["base"]["loss"] > best["current"]["loss"]
    save(dest / "choice.json", best)
    export(
        a.tag,
        best["weights"],
        dict(
            method="no-sleeve paired Z1 ES",
            generation=best["gen"],
            steps=steps,
            recipe=digest(dest / "recipe.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=["hold1"])
    p.add_argument("--generations", type=int, default=64)
    p.add_argument("--threads", type=int, default=7)
    p.add_argument("--seed", type=int, default=68134)
    torch.set_num_threads(1)
    with torch.inference_mode(), torch.jit.optimized_execution(False):
        train(p.parse_args())
