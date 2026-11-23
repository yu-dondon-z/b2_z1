"""Actual, pre-autoreset alignment evidence; no additional actor observation."""
import torch

NAMES = ("samples", "moving", "vx", "command_vx", "vy", "command_vy", "lateral_error",
         "wz", "command_wz", "yaw_rate_error", "tcp_error", "yaw_valid", "yaw_abs", "yaw_outside")


def sample_totals(velocity, angular_velocity, command, tcp_error, yaw, yaw_valid, time_s, profile):
    finite = (torch.isfinite(velocity).all(-1) & torch.isfinite(angular_velocity).all(-1)
              & torch.isfinite(command).all(-1) & torch.isfinite(tcp_error) & torch.isfinite(time_s))
    moving = (command[:, :2].norm(dim=-1) > .05) | (command[:, 2].abs() > .05)
    values = []
    for mask in (finite, finite & (time_s >= profile["active_after_s"])):
        mv, yv = mask & moving, mask & yaw_valid & torch.isfinite(yaw)
        zero = torch.zeros_like(tcp_error)
        val = lambda x, m: torch.where(m, x, zero).sum()
        values.extend((mask.sum(), mv.sum(), val(velocity[:, 0], mv), val(command[:, 0], mv),
                       val(velocity[:, 1], mv), val(command[:, 1], mv),
                       val((velocity[:, 1]-command[:, 1]).abs(), mv),
                       val(angular_velocity[:, 2], mv), val(command[:, 2], mv),
                       val((angular_velocity[:, 2]-command[:, 2]).abs(), mv),
                       val(tcp_error, mask), yv.sum(), val(yaw.abs(), yv),
                       (yv & (yaw.abs() > profile["yaw_deadzone_rad"])).sum()))
    return torch.stack(values).detach()


def log_values(totals):
    if totals.shape != (2 * len(NAMES),):
        raise ValueError("VD20 alignment totals shape mismatch")
    result = {}
    for i, suffix in enumerate(("all", "steady")):
        p = dict(zip(NAMES, totals[i*len(NAMES):(i+1)*len(NAMES)]))
        for name in ("samples", "moving", "yaw_valid"):
            result[f"{suffix}_{name}_count"] = p[name]
        for out, numerator, denominator in (
            ("body_vx_mps", "vx", "moving"), ("command_vx_mps", "command_vx", "moving"),
            ("body_vy_mps", "vy", "moving"), ("command_vy_mps", "command_vy", "moving"),
            ("lateral_error_mps", "lateral_error", "moving"),
            ("body_wz_radps", "wz", "moving"), ("command_wz_radps", "command_wz", "moving"),
            ("yaw_rate_error_radps", "yaw_rate_error", "moving"),
            ("tcp_error_m", "tcp_error", "samples"),
            ("gun_yaw_error_rad", "yaw_abs", "yaw_valid"),
            ("gun_yaw_outside_fraction", "yaw_outside", "yaw_valid"),
        ):
            if p[denominator].item() > 0:
                result[f"{suffix}_{out}"] = p[numerator]/p[denominator]
    return result
