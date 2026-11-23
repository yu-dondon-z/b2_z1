"""Sample-weighted pre-autoreset VD19 evidence, not actor inputs or rewards."""
import torch

NAMES = ("samples", "moving", "vx", "command_vx", "velocity_error", "stationary",
         "tcp_error", "yaw_valid", "yaw_abs", "yaw_outside")


def sample_totals(velocity, command, tcp_error, yaw_error, yaw_valid, time_s, deadzone):
    moving = command[:, :2].norm(dim=-1) > .05
    finite = (torch.isfinite(velocity).all(-1) & torch.isfinite(command).all(-1)
              & torch.isfinite(tcp_error) & torch.isfinite(time_s))
    values = []
    for mask in (finite, finite & (time_s >= 2.)):
        mv, yv = mask & moving, mask & yaw_valid
        zero = torch.zeros_like(tcp_error)
        val = lambda x, m: torch.where(m, x, zero).sum()
        values.extend((mask.sum(), mv.sum(), val(velocity[:, 0], mv), val(command[:, 0], mv),
                       val((velocity[:, :2]-command[:, :2]).norm(dim=-1), mv),
                       (mv & (velocity[:, :2].norm(dim=-1) < .03)).sum(),
                       val(tcp_error, mask), yv.sum(), val(yaw_error.abs(), yv),
                       (yv & (yaw_error.abs() > deadzone)).sum()))
    return torch.stack(values).detach()


def log_values(totals):
    if totals.shape != (2 * len(NAMES),):
        raise ValueError("VD19 tracking totals shape mismatch")
    result = {}
    for i, suffix in enumerate(("all", "steady")):
        p = dict(zip(NAMES, totals[i*len(NAMES):(i+1)*len(NAMES)]))
        for name in ("samples", "moving", "yaw_valid"):
            result[f"{suffix}_{name}_count"] = p[name]
        for out, numerator, denominator in (
            ("body_vx_mps", "vx", "moving"), ("command_vx_mps", "command_vx", "moving"),
            ("xy_velocity_error_mps", "velocity_error", "moving"),
            ("moving_stationary_fraction", "stationary", "moving"),
            ("tcp_error_m", "tcp_error", "samples"),
            ("gun_yaw_error_rad", "yaw_abs", "yaw_valid"),
            ("gun_yaw_outside_fraction", "yaw_outside", "yaw_valid"),
        ):
            if p[denominator].item() > 0:
                result[f"{suffix}_{out}"] = p[numerator] / p[denominator]
    return result
