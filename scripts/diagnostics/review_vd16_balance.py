#!/usr/bin/env python3
"""Offline tube COM and measured left/right flight review of 200 Hz logs.

No simulator, actor, optimizer or changes to the recorded data. Uses actual
encoder FK, not the commanded arm pose, for the uniform tube midpoint. The
commanded midpoint is a task reference, not the whole-robot COM. Reuses the
VD15 event definitions and native MuJoCo force/state alignment.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from review_vd15_stage import read_trace, gait, contract
from review_vd14_play import distribution, rotation_wxyz
from vd14_play_contract import ASSETS, URDF, load_source
from analyze_vd12_play import sha256


def review(directory):
    trace = read_trace(directory)
    d = trace['data']
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest['geometry_profile']['urdf_sha256'] != sha256(URDF):
        raise ValueError('This review requires the unchanged mount75 model')
    with gzip.open(directory/'physics_200hz.jsonl.gz', 'rt') as stream:
        rows = [json.loads(line) for line in stream]
    with gzip.open(directory/'actor_50hz.jsonl.gz', 'rt') as stream:
        actors = [json.loads(line) for line in stream]
    isaac = trace['simulator'] == 'isaac'
    names = manifest['joint_names' if isaac else 'joint_order']
    q = np.array([r['joint_position_rad'][0] if isaac else r['joint_position18_rad'] for r in rows])
    if not isaac:
        q = q[:-1]
    fk = load_source('vd16_review_fk', ASSETS/'vd11_geometry_audit.py').GunRobotGeometryAudit(URDF)
    com, tip, axes = [], [], []
    for sample in q:
        rotation, origin = fk._fk(fk._positions(names, sample))['link06']
        com.append(origin + rotation @ np.array([.275, 0., .1]))
        tip.append(origin + rotation @ np.array([.825, 0., .1]))
        axes.append(rotation[:, 0])
    com, tip, axes = np.array(com), np.array(tip), np.array(axes)
    rotation = np.array([rotation_wxyz(v) for v in d['quat']])
    observed_tip_b = np.einsum('nji,nj->ni', rotation, d['tcp']-d['base'])
    fk_error = float(np.max(np.linalg.norm(tip-observed_tip_b, axis=1)))
    if fk_error > .002:
        raise ValueError('TCP encoder FK/log mismatch: %sm' % fk_error)
    at = np.array([r['time_s'] for r in actors])
    obs = np.array([r['observations'][0] if isaac else r['observation'] for r in actors])
    indices = np.maximum(0, np.searchsorted(at, d['times']-1.e-9, side='right')-1)
    command = obs[indices, 3:10]
    desired_axis = np.array([rotation_wxyz(v)[:, 0] for v in command[:, 3:7]])
    desired_com = command[:, :3]-.55*desired_axis
    p = contract.gait_profile()
    tracker = gait.SwingTracker(1, 'cpu', .005, p)
    flight = np.zeros((len(d['times']), 4), dtype=bool)
    moving = ((np.linalg.norm(d['command'][:, :2], axis=1) >= p['minimum_linear_command_m_s'])
              | (np.abs(d['command'][:, 2]) >= p['minimum_yaw_command_rad_s']))
    for i, time in enumerate(d['times']):
        active = bool(moving[i] and time >= p['active_after_s'])
        tracker.step(torch.tensor(d['foot'][i, :, 2][None]-p['foot_radius_m'], dtype=torch.float),
                     torch.tensor(d['force'][i, :, 2][None], dtype=torch.float), torch.tensor([active]))
        flight[i] = ((tracker.air_samples[0] >= tracker.minimum_air)
                     & (tracker.peak[0] >= p['meaningful_clearance_m'])).numpy() & active
    selected = (d['times'] >= 3.-1.e-9) & (d['times'] <= 29.+1.e-9) & moving
    if not selected.any():
        raise ValueError('No moving samples in the 3..29s review interval')
    phases = {}
    for left, right, name in ((0, 1, 'front'), (2, 3, 'hind')):
        ls, rs = selected & flight[:, left], selected & flight[:, right]
        left_height = float(np.mean(d['base'][ls, 2])) if ls.any() else None
        right_height = float(np.mean(d['base'][rs, 2])) if rs.any() else None
        phases[name] = dict(left_flight_samples=int(ls.sum()), right_flight_samples=int(rs.sum()),
            left_height_mean_m=left_height, right_height_mean_m=right_height,
            left_minus_right_height_mm=None if left_height is None or right_height is None
                else (left_height-right_height)*1000.)
    roll = np.arctan2(rotation[:, 2, 1], rotation[:, 2, 2])
    return dict(directory=str(directory.resolve()), simulator=trace['simulator'],
        checkpoint=trace['checkpoint'], checkpoint_sha256=trace['checkpoint_sha256'],
        iteration=trace['iteration'], trace_sha256=trace['trace_sha256'],
        measurement_window_s=[3., 29.], moving_samples=int(selected.sum()),
        tcp_fk_max_error_m=fk_error, task_relative_com_lateral_error_abs_mm=
            distribution(np.abs(com[selected, 1]-desired_com[selected, 1])*1000.),
        actual_tube_com_body_y_abs_mm=distribution(np.abs(com[selected, 1])*1000.),
        gun_axis_horizontal_body_heading_abs_deg=distribution(
            np.degrees(np.abs(np.arctan2(axes[selected, 1], -axes[selected, 0])))),
        abs_roll_deg=distribution(np.abs(np.degrees(roll[selected]))),
        base_height_m=distribution(d['base'][selected, 2]), flight_phase_height=phases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = dict(reviews=[review(p) for p in args.logs],
        method='Actual 18-axis URDF FK: tube COM=link06*(.275,0,.1); TCP=(.825,0,.1); '
            'task COM=command_tip-.55*command_axis. World base height conditioned on actual '
            'flight >=40ms and peak clearance >=5mm; missing phase is null, never zero.',
        contact_phase='MuJoCo force[1:] aligned to state[:-1]; Isaac same-step sensors',
        source_sha256={str(p):sha256(p) for p in (Path(__file__), URDF,
            ASSETS/'vd11_geometry_audit.py',
            ASSETS.parent/'tasks/manager_based/b2_z1/mdp/vd15_gait.py')},
        no_simulation=True, no_training=True, deployment_accepted=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    for r in result['reviews']:
        print(r['simulator'], r['iteration'], 'COM abs-y mm', r['actual_tube_com_body_y_abs_mm']['median'],
              'task lateral error mm', r['task_relative_com_lateral_error_abs_mm']['median'],
              'phase height mm', {k:v['left_minus_right_height_mm'] for k,v in r['flight_phase_height'].items()})


if __name__ == '__main__':
    main()
