"""Rectified D435i ideal measurements. Optical axes are right/down/forward."""
import torch

# Snapshot: rl_sar_b2_z1/config/vd5_measured_cameras.yaml:rear_d435i
R_BC = ((0., .770435, -.637519), (1., 0., 0.), (0., -.637519, -.770435))
T_BC = (-.434510, 0., .026751)
K = (607.6587524414062, 607.8262329101562, 323.6682434082031, 246.74317932128906)


def observe(points_b):
    r = points_b.new_tensor(R_BC)
    t = points_b.new_tensor(T_BC)
    optical = (points_b - t) @ r
    depth = optical[..., 2]
    fx, fy, cx, cy = K
    u = cx + fx * optical[..., 0] / depth.clamp_min(.05)
    v = cy + fy * optical[..., 1] / depth.clamp_min(.05)
    seen = ((depth >= .05) & (depth <= 5.) & (u >= 0) & (u < 640)
            & (v >= 0) & (v < 480))
    rays = torch.stack(((u-cx)/fx, (v-cy)/fy, torch.ones_like(u)), -1)
    return torch.where(seen[..., None], (rays * depth[..., None]) @ r.T + t, 0.), seen


def direct_target(points, seen, projected_base, trail):
    """Interpolate within a single observed run; never bridge invisible segments.

    Path is ordered rear-to-front. Use the near endpoint and a local secant
    (~15 cm) to estimate station at the projected base, not the hidden curve.
    """
    delta = points[:, 1:] - points[:, :-1]
    length = delta.norm(dim=-1)
    edge = seen[:, 1:] & seen[:, :-1] & (length > 1.e-5)
    station = torch.cat((length[:, :1]*0., torch.where(edge, length, 0.).cumsum(1)), 1)
    group = (~seen).long().cumsum(1)
    near = ((points-projected_base[:, None]).norm(dim=-1)
            .masked_fill(~seen, float("inf")).argmin(1))
    row = torch.arange(len(points), device=points.device)
    s = station[row, near]
    run = seen & (group == group[row, near, None])
    fit = run & ((station-s[:, None]).abs() <= .15)
    ds = station - ((station*fit).sum(1) / fit.sum(1).clamp_min(1))[:, None]
    direction = ((ds*fit)[..., None]*points).sum(1)
    tangent = torch.nn.functional.normalize(direction, dim=-1)
    gap = ((projected_base-points[row, near])*tangent).sum(-1)
    target_s = s+gap-trail
    usable = edge & run[:, :-1] & (station[:, :-1] <= target_s[:, None]) & (target_s[:, None] <= station[:, 1:])
    i = usable.long().argmax(1)
    part = ((target_s-station[row, i])/length[row, i].clamp_min(1.e-6)).clamp(0., 1.)
    target = points[row,i] + part[:,None]*delta[row,i]
    valid = (usable.any(1) & (fit.sum(1)>=3) & (direction.norm(dim=-1)>1.e-8)
             & (gap>=0.) & (gap<=1.2) & ((target[:,0]+trail).abs()<=.35) & (target[:,1].abs()<=.35))
    return torch.where(valid[:,None], target, 0.), valid
