#!/usr/bin/env python3
"""Read-only VD15 stage review: TB snapshot and measured first-episode gait.

No optimizer/actor/simulator. Events reuse the actual VD15 torch tracker.
MuJoCo native beginning-state force is aligned to the previous end-state pose.
Reports full samples plus a common horizon within each simulator, never mixing
a failed short sample's statistics with a baseline's whole 30 seconds.
"""
import argparse
import gzip
import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np
import torch

from analyze_vd12_play import Settings, filtered_metrics, legacy_metrics, sha256, touchdowns
from review_vd14_play import distribution, rotation_wxyz

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'source/b2_z1/b2_z1/assets'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


package = types.ModuleType('vd15_stage_assets')
package.__path__ = [str(ASSETS)]
sys.modules[package.__name__] = package
contract = load('vd15_stage_assets.vd15_contract', ASSETS / 'vd15_contract.py')
gait = load('vd15_stage_gait', ROOT / 'source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/vd15_gait.py')


def training_snapshot(path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    accumulator = EventAccumulator(str(path), size_guidance={'scalars': 0}).Reload()
    keys = [k for k in accumulator.Tags()['scalars'] if not k.endswith('/time')]
    latest = max(p.step for k in keys for p in accumulator.Scalars(k))
    ranges = [(100, 599), (1500, 1999), (3000, 3499), (max(0, latest - 499), latest)]
    windows = []
    for start, end in ranges:
        scalars = {}
        for key in keys:
            values = [p.value for p in accumulator.Scalars(key) if start <= p.step <= end]
            if values:
                scalars[key] = dict(mean=float(np.mean(values)), samples=len(values))
        windows.append(dict(first_iteration=start, last_iteration=end, scalars=scalars))
    return dict(log_dir=str(path.resolve()), last_iteration=latest, windows=windows,
                events=[dict(path=str(p), sha256=sha256(p)) for p in path.glob('events.out.tfevents.*')],
                note='Live file snapshot; episode metrics mix commands and standing/moving environments, not event-pooled gait accuracy.')


def read_trace(directory):
    manifest = json.loads((directory / 'manifest.json').read_text())
    summary = json.loads((directory / 'summary.json').read_text())
    with gzip.open(directory / 'physics_200hz.jsonl.gz', 'rt') as stream:
        rows = [json.loads(line) for line in stream]
    if not rows:
        raise ValueError('Empty trace')
    isaac = 'joint_position_rad' in rows[0]
    if isaac and manifest['num_envs'] != 1:
        raise ValueError('This stage comparison requires a single first episode')
    if not np.allclose(np.diff([r['time_s'] for r in rows]), .005, atol=1e-9, rtol=0):
        raise ValueError('Expected contiguous 200 Hz samples')
    with gzip.open(directory / 'actor_50hz.jsonl.gz', 'rt') as stream:
        actors = [json.loads(line) for line in stream]
    actor_times = np.array([r['time_s'] for r in actors])
    actor_commands = np.array([r['observations'][0][:3] if isaac else r['observation'][:3] for r in actors])

    def array(isaac_key, mj_key):
        return np.array([r[isaac_key][0] if isaac else r[mj_key] for r in rows])

    times = np.array([r['time_s'] for r in rows])
    command = actor_commands[np.maximum(0, np.searchsorted(actor_times, times - 1e-9, side='right') - 1)]
    data = dict(times=times, foot=array('foot_position_w', 'foot_position_world_m'),
                force=array('foot_contact_force_w', 'foot_force_world_n'),
                velocity=array('foot_velocity_w', 'foot_velocity_world_m_s'),
                tcp=array('tcp_position_w', 'tcp_position_w_m'),
                target=array('tcp_command_world_50hz_zoh', 'tcp_target_w_50hz_zoh_m'),
                base=array('base_position_w', 'base_position_w_m'),
                quat=array('base_quat_wxyz', 'base_quaternion_wxyz'),
                axis_error=array('gun_axis_error_rad', 'gun_axis_error_rad'), command=command)
    if not isaac:
        data = {key: value[:-1] for key, value in data.items()}
        data['force'] = np.array([r['foot_force_world_n'] for r in rows[1:]])
    return dict(directory=str(directory.resolve()), simulator='isaac' if isaac else 'mujoco',
                checkpoint=manifest['checkpoint'], checkpoint_sha256=manifest['checkpoint_sha256'],
                iteration=manifest['iteration'], summary=summary, data=data,
                trace_sha256=sha256(directory / 'physics_200hz.jsonl.gz'))


def score(trace, end_time):
    d = {key: value[trace['data']['times'] <= end_time + 1e-9] for key, value in trace['data'].items()}
    t = d['times']
    p = contract.gait_profile()
    tracker = gait.SwingTracker(1, 'cpu', .005, p)
    feet = [dict(peaks=[], repeats=0, meaningful=0, touchdown_times=[], displacement=[]) for _ in range(4)]
    liftoff_position = np.zeros((4, 3))
    active_count = 0
    for i in range(len(t)):
        moving = (np.linalg.norm(d['command'][i, :2]) >= p['minimum_linear_command_m_s']
                  or abs(d['command'][i, 2]) >= p['minimum_yaw_command_rad_s'])
        active = bool(moving and t[i] >= p['active_after_s'])
        active_count += int(active)
        was_contact = tracker.contact[0].numpy().copy()
        r = tracker.step(torch.tensor(d['foot'][i, :, 2][None] - p['foot_radius_m'], dtype=torch.float),
                         torch.tensor(d['force'][i, :, 2][None], dtype=torch.float), torch.tensor([active]))
        lifted = was_contact & ~tracker.contact[0].numpy()
        liftoff_position[lifted] = d['foot'][i, lifted]
        for j in range(4):
            if r['landing'][0, j]:
                feet[j]['peaks'].append(float(r['peak_at_landing_m'][0, j]) * 1000.)
                feet[j]['touchdown_times'].append(float(t[i]))
                feet[j]['displacement'].append(float(np.linalg.norm(d['foot'][i, j, :2] - liftoff_position[j, :2]) * 1000.))
            feet[j]['repeats'] += int(r['repeat_cost'][0, j])
            feet[j]['meaningful'] += int(r['meaningful'][0, j])
    by_foot = {}
    for name, f in zip(p['foot_names'], feet):
        peaks = np.array(f['peaks'])
        by_foot[name] = dict(landing_count=len(peaks), meaningful_landings=f['meaningful'], repeat_count=f['repeats'],
                            repeat_fraction=f['repeats']/f['meaningful'] if f['meaningful'] else None,
                            peak_clearance_mm=distribution(peaks), below_25mm_fraction=float(np.mean(peaks < 25)) if len(peaks) else None,
                            landing_intervals_s=distribution(np.diff(f['touchdown_times'])),
                            swing_endpoint_displacement_xy_mm=distribution(f['displacement']))
    selected = (t >= 3. - 1e-9) & (t <= end_time - 1. + 1e-9)
    rotation = np.array([rotation_wxyz(q) for q in d['quat']])
    feet_b = np.einsum('nji,nkj->nki', rotation, d['foot'] - d['base'][:, None, :])
    impacts = touchdowns(d['force'], d['velocity'], d['foot'][:, :, 2] - .032, t, t, Settings(), ('FL','FR','RL','RR'))
    motion = filtered_metrics(d['tcp'], d['target'], t, Settings(), legacy_metrics())
    return dict(end_time_s=end_time, active_movement_s=active_count*.005, feet=by_foot,
                total_repeats=sum(f['repeats'] for f in feet),
                total_meaningful_landings=sum(f['meaningful'] for f in feet), motion=motion, foot_impacts=impacts,
                inclination_deg=distribution(np.degrees(np.arccos(np.clip(rotation[selected, 2, 2], -1., 1.)))),
                front_width_m=distribution(feet_b[selected, 0, 1] - feet_b[selected, 1, 1]),
                gun_axis_error_deg=distribution(np.degrees(d['axis_error'][selected])),
                tcp_tracking_error_mm=distribution(np.linalg.norm(d['tcp'][selected]-d['target'][selected], axis=1)*1000.))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--logs', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    traces = [read_trace(p) for p in args.logs]
    common = {name: min(t['data']['times'][-1] for t in traces if t['simulator'] == name)
              for name in {t['simulator'] for t in traces}}
    reviews = []
    for trace in traces:
        full = score(trace, float(trace['data']['times'][-1]))
        matched = score(trace, float(common[trace['simulator']]))
        reviews.append({**{k:v for k,v in trace.items() if k != 'data'}, 'full': full, 'matched': matched})
        print(trace['simulator'], trace['iteration'], trace['summary'].get('reason', trace['summary'].get('status')),
              'duration', trace['summary']['duration_s'], 'FR peak median mm', full['feet']['FR_foot']['peak_clearance_mm'],
              'repeats', full['total_repeats'], '/', full['total_meaningful_landings'], flush=True)
    result = dict(training=training_snapshot(args.run), reviews=reviews,
                  common_end_times_s=common, gait_profile=contract.gait_profile(),
                  contact_phase='MuJoCo force[1:] aligned to state[:-1]; Isaac same-step sensor response',
                  no_training=True, no_export=True, deployment_accepted=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
