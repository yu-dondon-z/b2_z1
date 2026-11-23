#!/usr/bin/env python3
"""Measure the first Isaac episode without treating rollout survival as a pass."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from analyze_vd12_play import Settings, filtered_metrics, legacy_metrics
from review_vd14_play import distribution, rotation_wxyz
from review_vd15_stage import read_trace, score


def project_path(xy, path):
    start = path[:-1]
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError('Expected a finite, nondegenerate world polyline')
    tangent = np.diff(path, axis=0) / lengths[:, None]
    delta = xy[:, None, :] - start
    along = np.clip((delta * tangent).sum(axis=-1), 0., lengths)
    residual = delta - along[..., None] * tangent
    pick = np.square(residual).sum(axis=-1).argmin(axis=-1)
    row = np.arange(len(xy))
    nearest_tangent = tangent[pick]
    return (np.r_[0., lengths.cumsum()][pick] + along[row, pick],
            np.linalg.norm(residual[row, pick], axis=-1), nearest_tangent)


def report(directory):
    m = json.loads((directory / 'manifest.json').read_text())
    summary = json.loads((directory / 'summary.json').read_text())
    if not m['task'].startswith('Unitree-b2z1-VD22-') or not m['real_terminations_retained']:
        raise ValueError('Expected a checked VD22 Play')
    profile = m['vd22_stage_profile']
    removed = profile.get('removed_reward_terms', [])
    result = dict(directory=str(directory), seed=m['seed'], stage=profile['stage'],
                  removed_reward_terms=removed,
                  foot_descent_weight=(None if 'vd9_foot_descent_200hz' in removed
                                       else profile.get('foot_descent_weight', -2.)),
                  exercise=m['exercise'], checkpoint_sha256=m['checkpoint_sha256'],
                  planned_turn_angles_rad=m['path_turn_angles_rad'][0], status=summary['status'],
                  terminal=summary['terminal'], duration_s=summary['duration_s'],
                  scope='Pre-reset Isaac geometry-teacher exercise; not vision, promotion or deployment approval')
    if summary['duration_s'] < 6.:
        return result | {'insufficient_steady_window': True}
    trace = read_trace(directory)
    d = trace['data']
    t = d['times']
    active = (t >= 3.) & (t <= t[-1] - 1.)
    net_progress, cross_track, tangent = project_path(d['base'][:, :2], np.asarray(m['path_polyline_w'][0])[:, :2])
    # Filter displacement in world first, then project local path-normal
    # motion so a build-up of arc angle is not mistaken for side-to-side jitter.
    from scipy.signal import butter, sosfiltfilt

    after = t >= 2. - 1e-9
    hp = sosfiltfilt(butter(3, 3., btype='highpass', fs=200., output='sos'), d['tcp'][after, :2], axis=0)
    normal = tangent[after][:, [1, 0]] * [-1., 1.]
    normal_hp = (normal * hp).sum(axis=1)[active[after]]
    tracking = filtered_metrics(d['tcp'], d['target'], t, Settings(), legacy_metrics())
    motion = score(trace, float(t[-1]))
    with gzip.open(directory / 'physics_200hz.jsonl.gz', 'rt') as stream:
        gun_quat = np.asarray([json.loads(line)['tcp_quaternion_wxyz'][0] for line in stream])[active]

    def yaw_error(quaternions, reference):
        heading = np.asarray([rotation_wxyz(q)[:2, 0] for q in quaternions])
        valid = np.linalg.norm(heading, axis=1) > .05
        signed_cross = reference[:, 0] * heading[:, 1] - reference[:, 1] * heading[:, 0]
        dot = (heading * reference).sum(axis=1)
        return dict(undefined_samples=int((~valid).sum()),
                    absolute_deg=distribution(np.abs(np.degrees(np.arctan2(signed_cross[valid], dot[valid])))))

    pc, interval = net_progress[active], t[active]
    return result | dict(
        along_path_speed_mps=float((pc[-1] - pc[0]) / (interval[-1] - interval[0])),
        farthest_path_progress_m=float(pc.max()),
        base_cross_track_mm=distribution(cross_track[active] * 1000.),
        base_path_yaw_error=yaw_error(d['quat'][active], tangent[active]),
        gun_path_yaw_error=yaw_error(gun_quat, -tangent[active]),
        tcp_error_mm=motion['tcp_tracking_error_mm'], gun_axis_error_deg=motion['gun_axis_error_deg'],
        front_width_m=motion['front_width_m'], inclination_deg=motion['inclination_deg'],
        tcp_highpass_3hz_path_normal_rms_mm=float(np.sqrt(np.mean(normal_hp**2)) * 1000.),
        tcp_error_world_bandpass=tracking['tracking_error_world_bandpass_0p5_3hz'],
        feet=motion['feet'], foot_impacts=motion['foot_impacts']['by_foot'],
        repeats=motion['total_repeats'], meaningful_landings=motion['total_meaningful_landings'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('play_dirs', nargs='+', type=Path)
    args = parser.parse_args()
    print(json.dumps([report(path) for path in args.play_dirs], indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
