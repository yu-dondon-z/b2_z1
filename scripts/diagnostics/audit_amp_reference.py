#!/usr/bin/env python3
"""Read-only dual_cmd/current reward accounting and expert-motion AMP audit.

No simulator, optimizer or actor outputs. Historical TensorBoard does NOT
contain the actual rollout style reward; do not replace that gap with f(mean D).
"""
import argparse
import ast
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import numpy as np
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[2]
package = ModuleType("b2_z1")
package.__path__ = [str(ROOT / "source/b2_z1/b2_z1")]
sys.modules.setdefault("b2_z1", package)  # no Isaac task/UI imports for offline audit
from b2_z1.amp_config import MOTION_FILES, AMP_JOINT_NAMES, AMP_FOOT_NAMES
from b2_z1.assets.vd17_contract import REFERENCE_COMMIT, reference_profile
from b2_z1.rsl_rl.datasets import AMPLoader
from b2_z1.rsl_rl.networks import AMP_Discriminator
from b2_z1.rsl_rl.utils.amp_utils import Normalizer


def distribution(values):
    a = np.asarray(values, dtype=float)
    return dict(mean=float(a.mean()), p05=float(np.quantile(a, .05)),
                median=float(np.median(a)), p95=float(np.quantile(a, .95)))


def audit(checkpoint, logdir, window):
    torch.set_num_threads(1)
    with redirect_stdout(io.StringIO()):
        loader = AMPLoader("cpu", .02, motion_files=MOTION_FILES)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    d = AMP_Discriminator(86, .2, [1024, 512], "cpu", task_reward_lerp=.8)
    d.load_state_dict(ck["discriminator_state_dict"])
    normalizer = Normalizer(43)
    for name in ("mean", "var", "count"):
        setattr(normalizer, name, ck["amp_normalizer_state_dict"][name])
    experts = []
    with torch.no_grad():
        for i, path in enumerate(MOTION_FILES):
            times = np.linspace(0, max(0, loader.trajectory_lens[i] - .02), 256)
            indices = np.full(len(times), i)
            first = loader.get_full_frame_at_time_batch(indices, times)
            second = loader.get_full_frame_at_time_batch(indices, times + .02)
            def features(frame):
                return torch.cat((frame[:, 7:49], frame[:, 2:3]), -1)
            reward, score = d.predict_amp_reward(features(first), features(second),
                                                 torch.zeros(len(first)), normalizer)
            experts.append(dict(file=Path(path).name, samples=len(first),
                body_vx_m_s=distribution(first[:, 31].numpy()),
                body_vy_m_s=distribution(first[:, 32].numpy()),
                discriminator=distribution(score[:, 0].numpy()),
                weighted_style_per_step=distribution(reward.numpy()),
                zero_style_fraction=float((reward == 0).float().mean())))
    result = dict(reference_commit=REFERENCE_COMMIT, checkpoint=str(checkpoint.resolve()),
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  checkpoint_iteration=ck["iter"], amp_features=43, actor_dt_s=.02,
                  joint_order=AMP_JOINT_NAMES, foot_order=list(AMP_FOOT_NAMES), expert_motions=experts,
                  reference_profile=reference_profile(),
                  source_discriminator_equals_reference=not subprocess.check_output(
                      ["git", "diff", REFERENCE_COMMIT, "--",
                       "source/b2_z1/b2_z1/rsl_rl/networks/amp_discriminator.py"], cwd=ROOT),
                  caveat="Expert scoring verifies loading/map; it does not validate current policy gait.")
    if logdir:
        acc = EventAccumulator(str(logdir), size_guidance={"scalars": 0})
        acc.Reload()
        tags = acc.Tags()["scalars"]
        summaries = {}
        for tag in tags:
            if tag.startswith(("Episode_Reward/", "Loss/amp", "AMPReward/", "Loss/learning_rate")):
                rows = acc.Scalars(tag)[-window:]
                summaries[tag] = dict(mean=float(np.mean([r.value for r in rows])),
                                      first_iteration=rows[0].step, last_iteration=rows[-1].step,
                                      count=len(rows))
        result["tensorboard"] = summaries
        terms = {k.split("/", 1)[1]: v["mean"] for k, v in summaries.items()
                 if k.startswith("Episode_Reward/")}
        result["historical_task_rates"] = dict(
            total=sum(terms.values()), positive=sum(v for v in terms.values() if v > 0),
            negative=sum(v for v in terms.values() if v < 0),
            mixed_task_per_actor_step=.8 * .02 * sum(terms.values()),
            maximum_possible_mixed_style_per_actor_step=.2 * (1 - .8),
            actual_style_available=any(t.startswith("AMPReward/") for t in tags),
            interpretation="Episode_Reward rates are weighted sums divided by configured episode length; "
                           "they are not a substitute for rollout AMPReward/* measurements.")
        saved = yaml.load((logdir / "params/env.yaml").read_text(), Loader=yaml.BaseLoader)
        weights = {k: float(v["weight"]) for k, v in saved["rewards"].items() if isinstance(v, dict)}
        current = reference_profile()["reward_weights"]
        source = subprocess.check_output(["git", "show", REFERENCE_COMMIT +
            ":source/b2_z1/b2_z1/tasks/manager_based/b2_z1/b2_z1_env_cfg.py"], cwd=ROOT, text=True)
        cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "RewardsCfg")
        original = {n.targets[0].id: ast.literal_eval(next(k.value for k in n.value.keywords if k.arg == "weight"))
                    for n in cls.body if isinstance(n, ast.Assign)}
        result["reward_sets"] = dict(upstream=original, saved_current=weights, candidate=current,
            removed_from_candidate=sorted(set(weights) - set(current)),
            saved_zero_weights=sorted(k for k, v in weights.items() if v == 0),
            changed_weights={k: dict(old=weights[k], candidate=v) for k, v in current.items()
                             if k in weights and weights[k] != v})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--logdir", type=Path)
    p.add_argument("--window", type=int, default=500)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = audit(a.checkpoint, a.logdir, a.window)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("expert_motions", "tensorboard")}, indent=2))


if __name__ == "__main__":
    main()
