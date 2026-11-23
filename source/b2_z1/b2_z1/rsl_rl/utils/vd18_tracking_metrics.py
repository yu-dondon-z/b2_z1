"""Pre-reset physical task statistics; no observation or reward modification."""
import torch


TOTAL_NAMES = (
    "all_count", "all_tcp_error", "all_tcp_under_100mm", "all_tcp_under_50mm",
    "all_tcp_under_20mm", "all_tcp_coarse", "all_tcp_fine",
    "all_moving_count", "all_body_vx", "all_command_vx", "all_velocity_error", "all_stationary",
    "steady_count", "steady_tcp_error", "steady_tcp_under_100mm", "steady_tcp_under_50mm",
    "steady_tcp_under_20mm", "steady_tcp_coarse", "steady_tcp_fine",
    "steady_moving_count", "steady_body_vx", "steady_command_vx", "steady_velocity_error", "steady_stationary",
)


def tracking_sample_totals(velocity_b, velocity_command, tcp_error, episode_time_s,
                           coarse_kernel, fine_kernel):
    """Sum actual 50 Hz pre-reset samples, separately for all times and steady.

    The steady 2 s exclusion matches the unchanged startup ramp. Moving statistics use
    commanded XY speed > .05 m/s; stationary means measured XY speed < .03 m/s.
    These are diagnostic labels, not additional rewards or terminations.
    """
    steady = episode_time_s >= 2.
    all_moving = velocity_command[:, :2].norm(dim=-1) > .05
    moving = steady & all_moving
    speed = velocity_b[:, :2].norm(dim=-1)
    error = (velocity_b[:, :2] - velocity_command[:, :2]).norm(dim=-1)
    zero = torch.zeros_like(tcp_error)

    def masked(value, mask):
        return torch.where(mask, value, zero).sum()

    return torch.stack((
        torch.ones_like(tcp_error).sum(), tcp_error.sum(), (tcp_error < .1).float().sum(),
        (tcp_error < .05).float().sum(), (tcp_error < .02).float().sum(),
        coarse_kernel.sum(), fine_kernel.sum(),
        all_moving.float().sum(), masked(velocity_b[:, 0], all_moving),
        masked(velocity_command[:, 0], all_moving), masked(error, all_moving),
        ((speed < .03) & all_moving).float().sum(),
        steady.float().sum(), masked(tcp_error, steady),
        ((tcp_error < .1) & steady).float().sum(),
        ((tcp_error < .05) & steady).float().sum(),
        ((tcp_error < .02) & steady).float().sum(),
        masked(coarse_kernel, steady), masked(fine_kernel, steady),
        moving.float().sum(), masked(velocity_b[:, 0], moving),
        masked(velocity_command[:, 0], moving), masked(error, moving),
        ((speed < .03) & moving).float().sum(),
    )).detach()


def tracking_log_values(totals):
    """Omit unavailable evidence instead of reporting fake zero tracking error."""
    if totals.ndim != 1 or len(totals) != len(TOTAL_NAMES):
        raise ValueError("Invalid VD18 task statistics shape")
    values = dict(zip(TOTAL_NAMES, totals))
    result = {"episode_sample_count": values["all_count"],
              "steady_sample_count": values["steady_count"],
              "moving_sample_count": values["all_moving_count"],
              "steady_moving_sample_count": values["steady_moving_count"]}
    groups = (
        ("all_count", {"tcp_error_all_samples_mean_m": "all_tcp_error",
                        "tcp_under_100mm_all_samples_fraction": "all_tcp_under_100mm",
                        "tcp_under_50mm_all_samples_fraction": "all_tcp_under_50mm",
                        "tcp_under_20mm_all_samples_fraction": "all_tcp_under_20mm",
                        "tcp_coarse_kernel_all_samples_mean": "all_tcp_coarse",
                        "tcp_fine_kernel_all_samples_mean": "all_tcp_fine"}),
        ("all_moving_count", {"body_vx_all_moving_mean_mps": "all_body_vx",
                              "command_vx_all_moving_mean_mps": "all_command_vx",
                              "xy_velocity_error_all_moving_mean_mps": "all_velocity_error",
                              "moving_stationary_all_fraction": "all_stationary"}),
        ("steady_count", {"tcp_error_steady_mean_m": "steady_tcp_error",
                           "tcp_under_100mm_steady_fraction": "steady_tcp_under_100mm",
                           "tcp_under_50mm_steady_fraction": "steady_tcp_under_50mm",
                           "tcp_under_20mm_steady_fraction": "steady_tcp_under_20mm",
                           "tcp_coarse_kernel_steady_mean": "steady_tcp_coarse",
                           "tcp_fine_kernel_steady_mean": "steady_tcp_fine"}),
        ("steady_moving_count", {"body_vx_steady_moving_mean_mps": "steady_body_vx",
                                 "command_vx_steady_moving_mean_mps": "steady_command_vx",
                                 "xy_velocity_error_steady_moving_mean_mps": "steady_velocity_error",
                                 "moving_stationary_steady_fraction": "steady_stationary"}),
    )
    for count, fields in groups:
        if values[count].item() > 0:
            result.update({name: values[key] / values[count] for name, key in fields.items()})
    return result
