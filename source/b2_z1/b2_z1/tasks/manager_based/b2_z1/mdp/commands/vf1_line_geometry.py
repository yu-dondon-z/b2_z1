"""Pure-PyTorch point-to-line geometry for VF1 closed-loop seam tracking.

Simulator-independent so every geometric property (orthogonality, sign convention,
sharp-curve locality, radial clamping, and markerless rear-FOV line fitting) can be
unit-tested directly on CPU without starting Isaac Sim.
"""
from __future__ import annotations

import torch

from ..tcp_frame import quat_apply, quat_apply_inverse


def _unit_2d(vec_xy: torch.Tensor, fallback: tuple[float, float] = (1.0, 0.0)) -> torch.Tensor:
    norm = torch.linalg.vector_norm(vec_xy, dim=-1, keepdim=True)
    fb = vec_xy.new_tensor(fallback).expand_as(vec_xy)
    return torch.where(norm > 1.0e-8, vec_xy / norm.clamp_min(1.0e-8), fb)


def _left_normal_2d(tangent_xy: torch.Tensor) -> torch.Tensor:
    """Right-hand horizontal normal (+Z cross tangent): points to the left of travel."""
    return torch.stack((-tangent_xy[..., 1], tangent_xy[..., 0]), dim=-1)


def project_point_to_local_polyline_xy(
    points_w: torch.Tensor,
    query_xy_w: torch.Tensor,
    base_xy_w: torch.Tensor,
    *,
    window_rear_m: float = 1.80,
    window_front_m: float = 0.35,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project 2D world query point onto the local rear window of a seam polyline.

    Restricting candidates to arc-length ``[s_base - window_rear_m, s_base + window_front_m]``
    prevents jump ambiguities on tight S-curves (kappa = 1.0 1/m) while allowing backward
    tangent extrapolation behind segment 0 during episode startup.

    Returns:
        closest_xy_w: (B, 2) foot of perpendicular on the local seam line.
        tangent_xy_w: (B, 2) unit forward horizontal tangent along the seam.
        signed_lat_err: (B,) signed point-to-line distance (m); >0 means seam is to the left of tip.
        perp_xy_w: (B, 2) strictly orthogonal vector from query_xy_w toward the seam line.
    """
    if points_w.ndim != 3 or points_w.shape[1] < 2 or points_w.shape[2] < 2:
        raise ValueError("points_w must have shape (B, N>=2, >=2).")
    pts = points_w[..., :2]
    bsz, n_pts, _ = pts.shape
    starts = pts[:, :-1]  # (B, N-1, 2)
    segs = pts[:, 1:] - starts  # (B, N-1, 2)
    lengths = torch.linalg.vector_norm(segs, dim=-1)  # (B, N-1)
    safe_len_sq = lengths.square().clamp_min(1.0e-12)
    valid_seg = lengths > 1.0e-6

    # 1. Locate base arc-length station s_base to anchor the local rear window.
    rel_base = base_xy_w[:, None, :] - starts
    t_base = ((rel_base * segs).sum(dim=-1) / safe_len_sq).clamp(0.0, 1.0)
    proj_base = starts + t_base.unsqueeze(-1) * segs
    dist_base = torch.linalg.vector_norm(proj_base - base_xy_w[:, None, :], dim=-1)
    dist_base = dist_base.masked_fill(~valid_seg, float("inf"))
    nearest_base_seg = dist_base.argmin(dim=1)  # (B,)

    cum_s = torch.cat((lengths.new_zeros(bsz, 1), lengths.cumsum(dim=1)), dim=1)  # (B, N)
    batch_idx = torch.arange(bsz, device=pts.device)
    s_base = (
        cum_s[batch_idx, nearest_base_seg]
        + t_base[batch_idx, nearest_base_seg] * lengths[batch_idx, nearest_base_seg]
    )  # (B,)
    seg_mid_s = 0.5 * (cum_s[:, :-1] + cum_s[:, 1:])
    in_window = (
        valid_seg
        & (seg_mid_s >= (s_base - window_rear_m)[:, None])
        & (seg_mid_s <= (s_base + window_front_m)[:, None])
    )
    # Always allow segment 0 when the robot is still near the lead-in start.
    in_window[:, 0] = in_window[:, 0] | (valid_seg[:, 0] & (s_base <= window_rear_m))
    # Fallback: if all segments are masked (e.g. robot far off-track), fall back to all valid segments.
    any_in_window = in_window.any(dim=1, keepdim=True)
    in_window = torch.where(any_in_window, in_window, valid_seg)

    # 2. Project query_xy_w onto candidate segments; allow backward extension on segment 0.
    rel_q = query_xy_w[:, None, :] - starts
    t_raw = (rel_q * segs).sum(dim=-1) / safe_len_sq
    t_clamped = t_raw.clamp(0.0, 1.0)
    # Segment 0 extends backward along the initial straight lead-in (t <= 1.0).
    t_ext = t_clamped.clone()
    t_ext[:, 0] = t_raw[:, 0].clamp(max=1.0)
    proj_q = starts + t_ext.unsqueeze(-1) * segs
    dist_q = torch.linalg.vector_norm(proj_q - query_xy_w[:, None, :], dim=-1)
    dist_q = dist_q.masked_fill(~in_window, float("inf"))
    best_seg = dist_q.argmin(dim=1)

    closest_xy_w = proj_q[batch_idx, best_seg]
    tangent_xy_w = _unit_2d(segs[batch_idx, best_seg])
    left_xy_w = _left_normal_2d(tangent_xy_w)
    # Project strictly onto the local normal to guarantee zero tangent leakage at vertices.
    signed_lat_err = ((closest_xy_w - query_xy_w) * left_xy_w).sum(dim=-1)
    perp_xy_w = signed_lat_err.unsqueeze(-1) * left_xy_w
    closest_orth_xy_w = query_xy_w + perp_xy_w
    return closest_orth_xy_w, tangent_xy_w, signed_lat_err, perp_xy_w


def project_point_to_straight_exercise_xy(
    query_xy_w: torch.Tensor,
    base_pos_w: torch.Tensor,
    base_yaw_quat_w: torch.Tensor,
    lateral_offset_m: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form point-to-line projection for straight hold/move exercise lines.

    The target line runs parallel to the robot's horizontal heading (+X of base_yaw_quat_w)
    and passes through ``base_pos_w + lateral_offset_m * left_axis_w``.
    """
    unit_x = base_pos_w.new_tensor((1.0, 0.0, 0.0)).expand_as(base_pos_w)
    fwd_xy = _unit_2d(quat_apply(base_yaw_quat_w, unit_x)[:, :2])
    left_xy = _left_normal_2d(fwd_xy)
    line_origin_xy = base_pos_w[:, :2] + lateral_offset_m.unsqueeze(-1) * left_xy
    signed_lat_err = ((line_origin_xy - query_xy_w) * left_xy).sum(dim=-1)
    perp_xy_w = signed_lat_err.unsqueeze(-1) * left_xy
    closest_xy_w = query_xy_w + perp_xy_w
    return closest_xy_w, fwd_xy, signed_lat_err, perp_xy_w


def fit_local_line_from_visible_points(
    points_b: torch.Tensor,
    seen: torch.Tensor,
    query_xy_b: torch.Tensor,
    *,
    window_m: float = 0.65,
    min_points: int = 3,
    min_span_m: float = 0.08,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit a local horizontal seam line strictly from rear-D435i visible points in base frame.

    Unlike fixed-station point interpolation (x = -0.95 m), local line fitting remains valid
    even when the welding rod occludes the seam directly beneath the tip, as long as a clean
    near-field/adjacent visible segment exists within ``window_m`` of the tip.

    Args:
        points_b: (B, N, 3) observed points in base frame (rear-to-front ordered).
        seen: (B, N) bool visibility mask from the rear D435i camera model.
        query_xy_b: (B, 2) current effective gun tip horizontal position in base frame.

    Returns:
        closest_xy_b: (B, 2) orthogonal foot of query_xy_b on the fitted local line.
        tangent_xy_b: (B, 2) unit forward tangent (+X-aligned with path order) in base frame.
        signed_lat_err: (B,) signed point-to-line distance (m) in base horizontal plane.
        valid: (B,) bool indicating sufficient visible geometric support.
    """
    pts_xy = points_b[..., :2]  # (B, N, 2)
    bsz, n_pts, _ = pts_xy.shape
    dist = torch.linalg.vector_norm(pts_xy - query_xy_b[:, None, :], dim=-1)
    local_mask = seen & (dist <= window_m)
    # If tip is slightly outside window_m from the nearest visible segment (e.g. near-field
    # rod occlusion), select the nearest visible points within +0.45 m of the closest visible point.
    dist_seen = dist.masked_fill(~seen, float("inf"))
    min_dist = dist_seen.min(dim=1, keepdim=True).values
    fallback_mask = seen & (dist <= (min_dist + 0.45)) & (min_dist <= 1.10)
    use_mask = torch.where(local_mask.sum(dim=1, keepdim=True) >= min_points, local_mask, fallback_mask)

    count = use_mask.sum(dim=1)  # (B,)
    w = use_mask.to(pts_xy.dtype)
    w_sum = w.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_xy = (w.unsqueeze(-1) * pts_xy).sum(dim=1) / w_sum  # (B, 2)
    centered = (pts_xy - mean_xy[:, None, :]) * w.unsqueeze(-1)  # (B, N, 2)

    # Analytic 2x2 PCA principal axis (fast, differentiable, no SVD convergence edge cases).
    cxx = (centered[..., 0] * centered[..., 0]).sum(dim=1)
    cyy = (centered[..., 1] * centered[..., 1]).sum(dim=1)
    cxy = (centered[..., 0] * centered[..., 1]).sum(dim=1)
    trace = cxx + cyy
    diff = cxx - cyy
    disc = torch.sqrt((diff * diff + 4.0 * cxy * cxy).clamp_min(0.0))
    lam1 = 0.5 * (trace + disc)
    # Eigenvector corresponding to largest eigenvalue lam1.
    vx = torch.where(diff >= 0.0, lam1 - cyy, cxy)
    vy = torch.where(diff >= 0.0, cxy, lam1 - cxx)
    # Handle exact diagonal symmetry where cxy==0 and cxx==cyy.
    deg = (vx.abs() + vy.abs()) < 1.0e-12
    vx = torch.where(deg, torch.ones_like(vx), vx)
    vy = torch.where(deg, torch.zeros_like(vy), vy)
    tangent_xy_b = _unit_2d(torch.stack((vx, vy), dim=-1))

    # Orient tangent consistently with path index order (rear -> front).
    idx = torch.arange(n_pts, device=pts_xy.device, dtype=pts_xy.dtype)[None, :]
    idx_mean = (idx * w).sum(dim=1, keepdim=True) / w_sum
    order_dir = (((idx - idx_mean) * w).unsqueeze(-1) * centered).sum(dim=1)
    flip = (order_dir * tangent_xy_b).sum(dim=-1, keepdim=True) < 0.0
    tangent_xy_b = torch.where(flip, -tangent_xy_b, tangent_xy_b)

    # Check longitudinal span along fitted line so degenerate clusters are rejected.
    proj_s = (centered * tangent_xy_b[:, None, :]).sum(dim=-1)
    s_max = proj_s.masked_fill(~use_mask, -1.0e9).max(dim=1).values
    s_min = proj_s.masked_fill(~use_mask, 1.0e9).min(dim=1).values
    span = (s_max - s_min).clamp_min(0.0)

    left_xy_b = _left_normal_2d(tangent_xy_b)
    signed_lat_err = ((mean_xy - query_xy_b) * left_xy_b).sum(dim=-1)
    perp_xy_b = signed_lat_err.unsqueeze(-1) * left_xy_b
    closest_xy_b = query_xy_b + perp_xy_b

    valid = (
        (count >= min_points)
        & (span >= min_span_m)
        & (lam1 > 1.0e-6)
        & (signed_lat_err.abs() <= 0.40)
    )
    closest_xy_b = torch.where(valid[:, None], closest_xy_b, query_xy_b)
    tangent_xy_b = torch.where(valid[:, None], tangent_xy_b, tangent_xy_b.new_tensor((1.0, 0.0)).expand_as(tangent_xy_b))
    signed_lat_err = torch.where(valid, signed_lat_err, torch.zeros_like(signed_lat_err))
    return closest_xy_b, tangent_xy_b, signed_lat_err, valid


def yaw_only_quat_wxyz(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Extract pure gravity-aligned yaw quaternion (wxyz), stripping pitch and roll.

    Decouples horizontal/vertical end-effector error coordinates from cyclic trotting
    pitch and roll oscillations (matching deployment IMU gravity de-tilting).
    """
    w, x, y, z = quat_wxyz.unbind(dim=-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    half = 0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack((torch.cos(half), zeros, zeros, torch.sin(half)), dim=-1)


def update_leaky_integral(
    prev_integral: torch.Tensor,
    measured_error_m: torch.Tensor,
    dt_s: float,
    *,
    decay: float = 0.98,
    clamp_ms: float = 0.08,
    reset_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bounded leaky integral update: I_t = clip(gamma * I_{t-1} + dt * e_t, -I_max, I_max)."""
    updated = (float(decay) * prev_integral + float(dt_s) * measured_error_m).clamp(
        -float(clamp_ms), float(clamp_ms)
    )
    if reset_mask is not None:
        updated = torch.where(reset_mask.unsqueeze(-1), torch.zeros_like(updated), updated)
    return updated


def pack_closed_loop_line_obs(
    perp_xy_w: torch.Tensor,
    ez_w: torch.Tensor,
    tangent_xy_w: torch.Tensor,
    base_quat_w: torch.Tensor,
    *,
    lat_clamp_m: float = 0.15,
    z_clamp_m: float = 0.25,
    err_scale: float = 5.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clamp, rotate into gravity-aligned horizontal frame H (yaw-only), and pack core 5D obs.

    Using ``yaw_only_quat_wxyz(base_quat_w)`` ensures horizontal lateral error and vertical
    ground clearance error never cross-couple when the quadruped pitches or rolls.

    Returns:
        obs_5d: (B, 5) ``[e_x_h * err_scale, e_y_h * err_scale, e_z_h * err_scale, t_x_h, t_y_h]``.
        e_perp_h_clamped: (B, 3) clamped 3D error in frame H (meters, fed to leaky integrator).
        e_perp_h_unclamped: (B, 3) true unclamped 3D orthogonal error in frame H (meters).
        t_xy_h: (B, 2) unit horizontal seam tangent in frame H.
    """
    lat_norm = torch.linalg.vector_norm(perp_xy_w, dim=-1, keepdim=True)
    lat_factor = torch.where(
        lat_norm > lat_clamp_m,
        lat_clamp_m / lat_norm.clamp_min(1.0e-8),
        torch.ones_like(lat_norm),
    )
    clamped_xy_w = perp_xy_w * lat_factor
    clamped_z_w = ez_w.clamp(-z_clamp_m, z_clamp_m)

    e_unclamped_w = torch.cat((perp_xy_w, ez_w.unsqueeze(-1)), dim=-1)
    e_clamped_w = torch.cat((clamped_xy_w, clamped_z_w.unsqueeze(-1)), dim=-1)

    yaw_q = yaw_only_quat_wxyz(base_quat_w)
    e_perp_h_unclamped = quat_apply_inverse(yaw_q, e_unclamped_w)
    e_perp_h_clamped = quat_apply_inverse(yaw_q, e_clamped_w)

    t_3d_w = torch.cat((tangent_xy_w, torch.zeros_like(tangent_xy_w[:, :1])), dim=-1)
    t_3d_h = quat_apply_inverse(yaw_q, t_3d_w)
    t_xy_h = _unit_2d(t_3d_h[:, :2], fallback=(1.0, 0.0))

    obs_5d = torch.cat((e_perp_h_clamped * float(err_scale), t_xy_h), dim=-1)
    return obs_5d, e_perp_h_clamped, e_perp_h_unclamped, t_xy_h
