"""Read-only accounting for the existing AMP/task interpolation (per actor step)."""
import torch


METRIC_NAMES = (
    "task_raw", "task_weighted", "style_raw", "style_weighted", "combined",
    "discriminator", "style_zero_fraction", "task_abs_weighted",
)


def reward_metrics(discriminator, task_reward, combined_reward, score):
    """Do not infer style reward from mean D: the clipped map is nonlinear."""
    task = task_reward.reshape(-1)
    score = score.reshape(-1)
    combined = combined_reward.reshape(-1)
    if task.shape != score.shape or task.shape != combined.shape:
        raise ValueError("AMP/task accounting requires equal per-environment shapes")
    style = discriminator.amp_reward_coef * torch.clamp(1 - .25 * (score - 1).square(), min=0)
    lerp = discriminator.task_reward_lerp
    weighted_task = lerp * task if lerp > 0 else torch.zeros_like(task)
    weighted_style = (1 - lerp) * style if lerp > 0 else style
    return torch.stack((task.mean(), weighted_task.mean(), style.mean(), weighted_style.mean(),
                        combined.mean(), score.mean(), (style == 0).float().mean(),
                        weighted_task.abs().mean()))
