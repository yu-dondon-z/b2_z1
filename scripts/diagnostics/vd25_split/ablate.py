"""Matched yaw-path ablation on the fast simulator. No changes to sensor values or guards."""

import argparse
import json
import torch
import numpy as np
from train import Rollout, metrics, summary
from policy import Split, WORK
from batch import design, repeat, timings


def sweep(args):
    torch.set_num_threads(1)
    n = args.batch
    factors = [1.0, 0.5, 0.0, -0.25]
    b = len(factors)
    sim = Rollout(b * n, 12)
    masks = torch.cat([Split(x).joint_mask.expand(n, 63) for x in factors])
    sim.policy.joint_mask = torch.cat([masks, masks]).to(sim.device)
    for label in args.tags:
        weights = np.array(json.loads((WORK / "models" / label / "model.json").read_text())["weights"])
        w = np.repeat(weights[None, :], b * n, axis=0)
        data = []
        for level in (0.0, 0.65, 1.0):
            draw = design(n, 8520, level)
            if not level:
                for name, value in dict(
                    k=0, angle=0.0, bias=-0.014, lag=175, period=150, first=96, noise=0.85
                ).items():
                    draw[name][:] = value
            seq = timings(draw, 775, 4464, sim.env.noise)
            y = sim.simulate(w, repeat(draw, b), np.tile(seq, (1, b, 1)))
            stats = metrics(y)
            stats["heading"] = np.median(y[160:, :, 9], axis=0)
            stats["offset"] = np.median(y[160:, :, 13], axis=0)
            stats = {k: v.reshape(b, n) for k, v in stats.items()}
            for i, factor in enumerate(factors):
                scores = summary(stats, i)
                print(
                    label,
                    level,
                    factor,
                    *[
                        round(scores[x], 4)
                        for x in (
                            "cost",
                            "done",
                            "speed",
                            "low",
                            "body95",
                            "tip95",
                            "heading",
                            "offset",
                            "clearance",
                        )
                    ],
                )
                data.append(dict(level=level, factor=factor, stats=scores))
        (WORK / "training" / ("ablation_" + label + ".json")).write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    p.add_argument("--batch", type=int, default=36)
    sweep(p.parse_args())
