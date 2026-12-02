"""Per-environment automatic level-up/down curriculum for VF3 Stage 2 (`arm-auto`).

Mirrors Isaac Lab's terrain-level curriculum pattern: each parallel environment owns an
integer difficulty level ``level[i] in {0, ..., K-1}`` mapping cleanly to the 5 progressive
Stage 2 specs (``arm_small25 -> arm_mid25 -> arm_full25 -> arm_full50 -> arm_full75``).

Pure PyTorch math so level tables and upgrade/downgrade logic can be unit-tested on CPU
without launching Isaac Sim.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch


class VF3ArmLevelTable:
    """Vectorized lookup tables for per-environment Stage 2 curriculum parameters."""

    def __init__(self, level_specs: Sequence[dict], *, device: torch.device | str = "cpu") -> None:
        if not level_specs:
            raise ValueError("VF3ArmLevelTable requires at least one level specification.")
        dev = torch.device(device)
        self.num_levels = len(level_specs)
        self.device = dev

        def _f(vals):
            return torch.tensor(vals, dtype=torch.float32, device=dev)

        def _i(vals):
            return torch.tensor(vals, dtype=torch.long, device=dev)

        self.move_prob = _f([float(s["probabilities"][1]) for s in level_specs])
        self.lat_amp_lo = _f([float(s["laterality_amplitude_m"][0]) for s in level_specs])
        self.lat_amp_hi = _f([float(s["laterality_amplitude_m"][1]) for s in level_specs])
        self.bias_x_max = _f([float(s["bias_x_max_m"]) for s in level_specs])
        self.bias_y_max = _f([float(s["bias_y_max_m"]) for s in level_specs])
        self.hold_clr_lo = _f([float(s["hold_clearance_range_m"][0]) for s in level_specs])
        self.hold_clr_hi = _f([float(s["hold_clearance_range_m"][1]) for s in level_specs])
        self.seam_clr_lo = _f([float(s["seam_clearance_range_m"][0]) for s in level_specs])
        self.seam_clr_hi = _f([float(s["seam_clearance_range_m"][1]) for s in level_specs])
        self.sensor_stride = _i([max(1, int(s["sensor_stride"])) for s in level_specs])
        self.lat_min = _i([max(0, int(s["latency_steps"][0])) for s in level_specs])
        self.lat_max = _i([max(int(s["latency_steps"][0]), int(s["latency_steps"][1])) for s in level_specs])
        self.pos_noise_std = _f([float(s["pos_noise_std_m"]) for s in level_specs])
        self.tan_noise_std = _f([float(s["tangent_noise_std_rad"]) for s in level_specs])
        self.dropout_prob = _f([float(s["dropout_prob"]) for s in level_specs])
        self.max_fifo_len = int(self.lat_max.max().item()) + 1


def compute_arm_level_transitions(
    levels: torch.Tensor,
    *,
    num_levels: int,
    ep_steps: torch.Tensor,
    timed_out: torch.Tensor,
    terminated: torch.Tensor,
    steady_count: torch.Tensor,
    mean_lat_m: torch.Tensor,
    mean_z_m: torch.Tensor,
    mean_incl_rad: torch.Tensor,
    tool_contact_any: torch.Tensor,
    max_lat_err_m: float = 0.012,
    max_z_err_m: float = 0.015,
    max_inclination_rad: float = 0.08,
    min_eval_steps: int = 50,
    downgrade_on_early_termination: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-env level upgrades/downgrades on episode completion.

    - Initial reset (``ep_steps <= 0``) leaves levels unchanged.
    - Early termination (``terminated & ~timed_out``) downgrades level by 1 (min 0).
    - Clean full-episode timeout with sufficient steady samples, zero tool contact, and
      mean lateral/Z/inclination errors within gate promotes level by 1 (max ``num_levels - 1``).
    """
    had_episode = ep_steps > 0
    if downgrade_on_early_termination:
        demote = had_episode & terminated & (~timed_out)
    else:
        demote = torch.zeros_like(had_episode)

    promote = (
        had_episode
        & timed_out
        & (~terminated)
        & (steady_count >= int(min_eval_steps))
        & (mean_lat_m <= float(max_lat_err_m))
        & (mean_z_m <= float(max_z_err_m))
        & (mean_incl_rad <= float(max_inclination_rad))
        & (~tool_contact_any)
    )

    delta = promote.to(levels.dtype) - demote.to(levels.dtype)
    new_levels = (levels + delta).clamp(0, int(num_levels) - 1)
    actual_promoted = new_levels > levels
    actual_demoted = new_levels < levels
    return new_levels, actual_promoted, actual_demoted


def vf3_arm_auto_levels(
    env,
    env_ids: Sequence[int] | slice,
    *,
    max_lat_err_m: float = 0.012,
    max_z_err_m: float = 0.015,
    max_inclination_rad: float = 0.08,
    min_eval_steps: int = 50,
    downgrade_on_early_termination: bool = True,
) -> dict[str, float]:
    """Isaac Lab CurriculumTerm callable updating per-env VF3 Stage 2 difficulty levels."""
    base_cmd = env.command_manager.get_term("base_velocity")
    ee_cmd = env.command_manager.get_term("ee_target")
    levels_all = base_cmd.arm_curriculum_levels
    num_levels = int(base_cmd.arm_level_table.num_levels)

    if isinstance(env_ids, slice):
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids]
    else:
        ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)

    if ids.numel() > 0:
        ep_steps = env.episode_length_buf[ids]
        timed_out = env.termination_manager.time_outs[ids]
        terminated = env.termination_manager.terminated[ids]

        steady_cnt = ee_cmd._auto_steady_count[ids]
        denom = steady_cnt.clamp_min(1).to(torch.float32)
        mean_lat = ee_cmd._auto_lat_sum[ids] / denom
        mean_z = ee_cmd._auto_z_sum[ids] / denom
        mean_incl = ee_cmd._auto_incl_sum[ids] / denom
        tool_hit = ee_cmd._auto_tool_hit[ids]

        new_lv, _, _ = compute_arm_level_transitions(
            levels_all[ids],
            num_levels=num_levels,
            ep_steps=ep_steps,
            timed_out=timed_out,
            terminated=terminated,
            steady_count=steady_cnt,
            mean_lat_m=mean_lat,
            mean_z_m=mean_z,
            mean_incl_rad=mean_incl,
            tool_contact_any=tool_hit,
            max_lat_err_m=max_lat_err_m,
            max_z_err_m=max_z_err_m,
            max_inclination_rad=max_inclination_rad,
            min_eval_steps=min_eval_steps,
            downgrade_on_early_termination=downgrade_on_early_termination,
        )
        levels_all[ids] = new_lv
        ee_cmd.reset_auto_accumulators(ids)

    lv_f = levels_all.to(torch.float32)
    return {
        "mean_level": float(lv_f.mean().item()),
        "min_level": float(lv_f.min().item()),
        "max_level": float(lv_f.max().item()),
        "max_level_frac": float((levels_all == (num_levels - 1)).to(torch.float32).mean().item()),
    }
