"""Adapt the eight line PI columns without modifying the existing gait or feedback layers."""

import argparse
from pathlib import Path
import numpy as np
import torch
import time, json
from line import PIActor, projection, source, LINE_N, LINE_STATE, save_line
from train_speed import BatchLoop, summary, TRAIN, WORK, Batch, digest


class LineLoop(BatchLoop):
    def __init__(self, n, parent, threads, device, robust=True):
        self.b = Batch(n, threads)
        self.n = n
        self.device = device
        self.beta = 0.78
        self.robust = robust
        p = source(parent)
        m = PIActor(p, n)
        m.randomize = True
        self.model = torch.jit.script(m.to(device).eval())

    @torch.inference_mode()
    def rollout(self, p, draw, seq, noise, record=False):
        b = self.b
        self.model.projection.copy_(projection(torch.as_tensor(p, dtype=torch.float32, device=self.device)))
        y = np.empty((len(seq), self.n, 36), np.float32)
        h = torch.zeros((self.n, LINE_STATE), device=self.device)
        x = np.empty((self.n, 81), np.float32)
        log = []
        obs = b.reset(draw)
        for i, u in enumerate(seq):
            x[:, :77] = obs
            x[:, 76] *= noise[i, :, 4]
            x[:, 77:] = noise[i, :, :4]
            acts, h, r = self.model(torch.from_numpy(x).to(self.device), h)
            act = self.model.combine(acts).contiguous().cpu().numpy()
            obs, y[i] = b.step(act, u)
            if record:
                log.append(r.cpu().numpy())
        assert np.isfinite(y).all()
        return (y, np.array(log)) if record else y


def loss(d):
    return (
        d["cost"]
        + 1.35 * d["tip95"] / 0.029
        + 1.2 * d["tip"] / 0.014
        + 0.56 * d["z_rms"] / 0.008
        + 0.57 * np.minimum(3.0, np.abs(d["clearance"] - 0.053) / 0.012)
        + 0.5 * d["tcp_std"] / 0.055
        + 3.0 * np.maximum(0.0, 0.018 - d["gap"]) / 0.012
    )


def main(args):
    torch.set_num_threads(1)
    path = TRAIN / args.name
    path.mkdir(exist_ok=False)
    assert args.name.isidentifier()
    cfg = vars(args).copy()
    cfg.update(
        source=digest(WORK / "models" / args.parent / "policy.pt"),
        code={p.name: digest(p) for p in Path(__file__).parent.iterdir() if p.suffix in (".py", ".cpp")},
    )
    (path / "settings.json").write_text(json.dumps(cfg, indent=1))
    k = args.directions
    env = LineLoop(args.batch * 2 * k, args.parent, args.threads, "cuda")
    rng = np.random.default_rng(args.seed)
    w = np.zeros(LINE_N)
    m = w.copy()
    v = w.copy()
    bestloss = np.inf
    best = None
    steps = 0
    start = time.time()
    for i in range(args.generations + 1):
        if i % 10 == 0 or i == args.generations:
            d = env.sample(np.stack([np.zeros_like(w), w]), args.valhorizon, 575593, 1.0, 0.70)
            d["loss"] = loss(d)
            report = dict(
                gen=i,
                off=summary(d, 0),
                on=summary(d, 1),
                params=w.tolist(),
                steps=steps,
                wall=time.time() - start,
            )
            for name in ("off", "on"):
                print(
                    i,
                    name,
                    "loss,done,tip95,v_std,h_std,h,gap,low",
                    *[
                        round(report[name][k], 5)
                        for k in ("loss", "done", "tip95", "tcp_std", "z_rms", "clearance", "gap", "low")
                    ],
                    flush=True,
                )
            with (path / "evaluation.jsonl").open("a") as f:
                f.write(json.dumps(report) + "\n")
            np.save(path / ("generation_%03d.npy" % i), w)
            total = float(d["loss"][1].mean() + 10.0 * (1.0 - report["on"]["done"]))
            if i and total < bestloss:
                best = report
                bestloss = total
        if i == args.generations:
            break
        seed = int(rng.integers(0, 2**30))
        vectors = rng.normal(size=(k, LINE_N))
        noise = args.sigma * (1.0 - 0.78 * i / args.generations)
        pop = w[None, :] + noise * np.vstack((vectors, -vectors))
        length = int(args.horizon * (0.8 + 0.2 * i / args.generations))
        env.robust = i % 4 in (0, 1)
        d = env.sample(pop.clip(-3.0, 3.0), length, seed, 0.55 + 0.45 * min(1.0, i / 40.0), 0.72)
        env.robust = True
        steps += int(d["nvalid"].sum())
        cost = loss(d)
        diff = np.clip(cost[k:] - cost[:k], -3.8, 3.8)
        grad = (diff.mean(1)[:, None] * vectors).mean(0) / (2.0 * noise) - 0.014 * w
        m = 0.80 * m + 0.20 * grad
        v = 0.93 * v + 0.07 * grad * grad
        rate = args.lr * (1.0 - 0.8 * i / args.generations)
        w += rate * m / (1.0 - 0.80 ** (i + 1)) / (np.sqrt(v / (1.0 - 0.93 ** (i + 1))) + 0.025)
        w = np.clip(w, -2.7, 2.7)
        info = dict(
            gen=i,
            seed=seed,
            steps=steps,
            params=w.tolist(),
            loss=float(cost.mean()),
            done=float(d["done"].mean()),
        )
        with (path / "progress.jsonl").open("a") as f:
            f.write(json.dumps(info) + "\n")
        if (i + 1) % 5 == 0:
            print(i + 1, steps, round(time.time() - start, 1), info["loss"], info["done"], flush=True)
    p = np.array(best["params"])
    origin = dict(
        parent=args.parent,
        phase="VF4_line_PI",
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
        save_line(args.name + suffix, args.parent, p, origin, active, line_active)
    print("selected", best["gen"], steps, p)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--directions", type=int, default=10)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--generations", type=int, default=60)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--horizon", type=int, default=480)
    p.add_argument("--valhorizon", type=int, default=700)
    p.add_argument("--sigma", type=float, default=0.32)
    p.add_argument("--lr", type=float, default=0.155)
    p.add_argument("--seed", type=int, default=58433)
    p.add_argument("--parent", default="speed2")
    with torch.jit.optimized_execution(False):
        main(p.parse_args())
