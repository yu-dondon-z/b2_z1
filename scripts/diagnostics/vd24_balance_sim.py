"""MuJoCo-only, VD24 handover with paired inference at the deployment boundary."""

import json
from multiprocessing import get_context
from tempfile import TemporaryDirectory
from unittest.mock import patch
import argparse
import numpy as np
import torch
import vd24_entry_sim as entry
import vd24_dynamic as sim

OUT = entry.ROOT / "outputs/vd24_balance"
ARM = entry.ARM
LEG = np.setdiff1d(np.arange(18), ARM)
Mirror = entry.mirror_action18

# yaw command scale, lateral command scale, antisymmetric leg gain,
# raw action fraction in history, arm reference smoothing per 20 ms
FINAL = (0.3, 1.0, 1.0, 0.0, 0.032)


class Balanced(entry.Entry):
    # Only the screening runs use non-unit side/odd gains or synthetic history.
    config = FINAL

    def begin(self, record):
        super().begin(record)
        self.engine.entry_mirror_full_s = float("inf")
        self.engine.entry_mirror_end_s = float("inf")
        self.t = 0.0

    def tick(self, record, index, angles, speeds, history):
        self.t = record.times[index]
        ret = super().tick(record, index, angles, speeds, history)
        return ret

    def infer_batch(self, obs):
        if (
            len(obs) != 2
            or not hasattr(self, "engine")
            or self.engine.mode != "tracking"
        ):
            return super().infer_batch(obs)
        yaw, side, odd, _ = self.config[:4]
        w = entry.blend(0.0, 1.0, (self.t - 0.8) / 0.8)
        # paired inference, preserve measured state and both camera pipelines
        batch = obs.copy()
        batch[:, 2] *= 1 + w * (yaw - 1.0)
        batch[:, 4] *= 1 + w * (side - 1.0)
        act = super().infer_batch(batch)
        if odd != 1.0:
            a = (act[0] + Mirror(act[1])) * 0.5
            d = (a - Mirror(a)) * 0.5
            a[LEG] += w * (odd - 1.0) * d[LEG]
            act[0] = a
            act[1] = Mirror(a)
        return act

    def submit(self, target, now, **kw):
        ref = super().submit(target, now, **kw)
        if self.engine.mode == "tracking":
            self.raw = target[ARM].copy()
        return ref


def run(pipe, record, advance, cfg, i, duration, folder):
    class Trial(Balanced):
        config = cfg

        def tick(self, *args, **kwargs):
            ret = super().tick(*args, **kwargs)
            if cfg[3]:
                self.previous[ARM] += cfg[3] * (self.raw - ret) / 0.25
            return ret

    scenario = folder.parents[1].name
    original_profile = sim.vd22_tape_profile

    def profile(curve, seed):
        stations, meta = original_profile(
            0.5 if scenario in ("left", "right") else curve, seed
        )
        if scenario == "right":
            stations[:, 1] *= -1.0
        return stations, meta

    with patch.object(entry, "Entry", Trial), patch.object(
        sim, "vd22_tape_profile", profile
    ):
        r = entry.trial(
            pipe,
            record,
            advance,
            "continuous",
            i,
            duration,
            folder,
            alpha=cfg[4] if len(cfg) > 4 else 0.04,
        )
    if scenario in ("left", "right"):
        r.update(group=scenario, curve=0.5, side=1 if scenario == "left" else -1)
        r["passed"] = bool(sim.classify(r) and r.get("first_contact_s") is None)
    if folder.parent.name == "timing":
        r["passed"] = r["stop_ok"]
        r["tracking_criterion_used"] = False
    r["cfg"] = cfg
    (folder / "summary.json").write_text(json.dumps(r, indent=2, allow_nan=False))
    print(
        folder.parents[1].name,
        i,
        duration,
        *[
            round(v, 2) if isinstance(v, float) else v
            for v in (
                r.get(k)
                for k in [
                    "gt_p95_mm",
                    "tcp_x",
                    "rebound_mm",
                    "error_mm",
                    "min_mm",
                    "work_span_mm",
                    "stop_s",
                    "passed",
                    "failure",
                ]
            )
        ],
        flush=True,
    )


def worker(batch):
    torch.set_num_threads(1)
    sim.cv2.setNumThreads(1)
    pipe = sim.detector()
    record = entry.Recording(entry.LOG, entry.arm_model(entry.SCENE, 1.0))
    with TemporaryDirectory() as tmp, torch.inference_mode():
        advance = entry.native_filter(tmp)
        for args in batch:
            run(pipe, record, advance, *args)


def launch(cases):
    with get_context("spawn").Pool(4) as pool:
        pool.map(worker, [cases[j::4] for j in range(4)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["screen", "full", "alpha", "verify", "extended", "curves"]
    )
    args = parser.parse_args()
    cfgs = [
        (0.3, 1.0, 1.0, 0.0),
        (0.5, 1.0, 1.0, 0.0),
        (1.0, 1.0, 0.85, 0.0),
        (1.0, 1.0, 0.7, 0.0),
        (1.0, 1.0, 1.0, 0.1),
        (1.0, 1.0, 1.0, -0.1),
        (1.0, 0.5, 1.0, 0.0),
        (0.3, 0.5, 1.0, 0.0),
    ]
    if args.stage == "screen":
        launch(
            [
                (cfg, 0, 12.0, OUT / "screen" / str(j) / "test" / "0_12")
                for j, cfg in enumerate(cfgs)
            ]
        )
    elif args.stage == "full":
        launch(
            [
                (cfgs[0], i, t, OUT / "full" / "test" / f"{i}_{t}")
                for i in [2, 5, 8, 0, 1, 3, 4, 6, 7, 9]
                for t in [12.0, 1.7]
            ]
        )

    elif args.stage == "alpha":
        launch(
            [
                (
                    (0.3, 1.0, 1.0, 0.0, a),
                    i,
                    12.0,
                    OUT / "alpha" / str(a) / "test" / f"{i}_12",
                )
                for i in (2, 0)
                for a in (0.025, 0.03, 0.032, 0.035)
            ]
        )
    elif args.stage == "verify":
        final = FINAL
        launch(
            [
                (final, i, t, OUT / "verify" / "test" / f"{i}_{t}")
                for t in [12.0, 1.7]
                for i in range(10)
            ]
            + [
                (final, i, t, OUT / "verify" / "timing" / f"{i}_{t}")
                for t in [0.6, 1.0, 1.4, 2.0, 2.4, 3.0]
                for i in range(3)
            ]
        )

    elif args.stage == "extended":
        final = FINAL
        launch(
            [
                (final, i, 46.0, OUT / group / "test" / f"{i}_46")
                for group, i in [("left", 0), ("right", 0), ("long", 0), ("long", 2)]
            ]
        )
    elif args.stage == "curves":
        final = FINAL
        launch(
            [
                (final, i, 46.0, OUT / group / "test" / f"{i}_46")
                for i in [2, 5, 8, 1, 3, 4, 6, 7, 9]
                for group in ("left", "right")
            ]
        )
