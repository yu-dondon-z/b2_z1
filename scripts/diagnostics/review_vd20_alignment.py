#!/usr/bin/env python3
"""Offline heading/slip/gun review; counterfactual reward rates are NOT new policy performance."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from review_vd15_stage import read_trace, load, ASSETS
from review_vd14_play import distribution, rotation_wxyz
from analyze_vd12_play import sha256

contract = load('vd15_stage_assets.vd20_contract', ASSETS/'vd20_contract.py')
URDF = contract.vd14_contract.vd13_contract.ASSET


def parallel_angle(angle):
    """Signed planar parallelism angle, not a command or a reversal of the gun."""
    return .5*np.arctan2(np.sin(2*angle), np.cos(2*angle))


def review(directory):
    trace = read_trace(directory)
    d = trace['data']
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest['geometry_profile']['urdf_sha256'] != sha256(URDF):
        raise ValueError('Alignment review requires the unchanged mount75 geometry')
    with gzip.open(directory/'physics_200hz.jsonl.gz','rt') as f:
        rows = [json.loads(s) for s in f]
    with gzip.open(directory/'actor_50hz.jsonl.gz','rt') as f:
        actors = [json.loads(s) for s in f]
    isaac = trace['simulator'] == 'isaac'
    joints = np.asarray([r['joint_position_rad'][0] if isaac else r['joint_position18_rad'] for r in rows])
    if not isaac:
        joints = joints[:-1]
    fk = load('vd20_alignment_fk',ASSETS/'vd11_geometry_audit.py').GunRobotGeometryAudit(URDF)
    names = manifest['joint_names' if isaac else 'joint_order']
    axes, tips = [], []
    for sample in joints:
        rotation, origin = fk._fk(fk._positions(names,sample))['link06']
        axes.append(rotation[:,0]); tips.append(origin+rotation@np.array([.825,0.,.1]))
    axes = np.asarray(axes)
    rotations = np.asarray([rotation_wxyz(q) for q in d['quat']])
    tip_b = np.einsum('nji,nj->ni',rotations,d['tcp']-d['base'])
    fk_error = float(np.linalg.norm(tip_b-np.asarray(tips),axis=1).max())
    if fk_error > .002:
        raise ValueError('Actual encoder FK and recorded TCP disagree')
    t = d['times']
    end = min(29.,t[-1]-1.)
    selected = (t>=3.-1e-9)&(t<=end+1e-9)
    if not selected.any():
        raise ValueError('No steady samples after 3 seconds')
    actor_t = np.asarray([a['time_s'] for a in actors])
    obs = np.asarray([a['observations'][0] if isaac else a['observation'] for a in actors])
    indices = np.maximum(0,np.searchsorted(actor_t,t-1e-9,side='right')-1)
    desired = np.asarray([rotation_wxyz(q)[:,0] for q in obs[indices,6:10]])
    yaw = np.arctan2(desired[:,0]*axes[:,1]-desired[:,1]*axes[:,0],
                     np.sum(desired[:,:2]*axes[:,:2],axis=1))
    valid = (np.linalg.norm(axes[:,:2],axis=1)>=.05)&(np.linalg.norm(desired[:,:2],axis=1)>=.05)
    raw_velocity = np.gradient(d['base'],t,axis=0)
    velocity_b = np.einsum('nji,nj->ni',rotations,raw_velocity)
    command = d['command']
    error = velocity_b[:,:2]-command[:,:2]
    p = contract.alignment_profile()
    old_linear = np.exp(-np.sum(error**2,axis=1)/.2**2)
    new_linear = np.exp(-(error[:,0]/p['forward_std_mps'])**2-(error[:,1]/p['lateral_std_mps'])**2)
    wz_error = command[:,2]-obs[indices,12]
    cost = lambda dead,scale: np.minimum((np.maximum(np.abs(yaw)-np.deg2rad(dead),0)/np.deg2rad(scale))**2,4.)
    half = 100
    smooth_v = (d['base'][2*half:,:2]-d['base'][:-2*half,:2])/(t[2*half:]-t[:-2*half])[:,None]
    smooth_t = t[half:-half]
    moving = (smooth_t>=3.-1e-9)&(smooth_t<=end+1e-9)&(np.linalg.norm(smooth_v,axis=1)>.03)
    base_yaw = np.arctan2(rotations[:,1,0],rotations[:,0,0])
    travel_yaw = np.arctan2(smooth_v[:,1],smooth_v[:,0])
    world_axes = np.einsum('nij,nj->ni',rotations,axes)
    gun_yaw_w = np.arctan2(world_axes[:,1],world_axes[:,0])
    return dict(directory=str(directory.resolve()),simulator=trace['simulator'],iteration=trace['iteration'],
        checkpoint=trace['checkpoint'],checkpoint_sha256=trace['checkpoint_sha256'],
        physics_sha256=trace['trace_sha256'],actor_sha256=sha256(directory/'actor_50hz.jsonl.gz'),
        measurement_window_s=[3.,end],tcp_encoder_fk_max_error_m=fk_error,
        base_yaw_world_deg=distribution(np.rad2deg(base_yaw[selected])),
        travel_heading_world_deg_1s=distribution(np.rad2deg(travel_yaw[moving])),
        body_vs_travel_parallel_abs_deg_1s=distribution(np.abs(np.rad2deg(parallel_angle(base_yaw[half:-half][moving]-travel_yaw[moving])))),
        gun_vs_travel_parallel_abs_deg_1s=distribution(np.abs(np.rad2deg(parallel_angle(gun_yaw_w[half:-half][moving]-travel_yaw[moving])))),
        gun_vs_command_base_xy_abs_deg=distribution(np.abs(np.rad2deg(yaw[selected&valid]))),
        gun_yaw_valid_fraction=float(valid[selected].mean()),
        command_vy_mean_mps=float(command[selected,1].mean()),
        actual_body_vy_mean_mps=float(velocity_b[selected,1].mean()),
        command_wz_mean_radps=float(command[selected,2].mean()),
        actual_gyro_wz_mean_radps=float(obs[indices[selected],12].mean()),
        counterfactual_reward_rates=dict(
            linear_old=float(6*old_linear[selected].mean()),linear_vd20=float(6*new_linear[selected].mean()),
            turn_old=float(2.5*np.exp(-wz_error[selected]**2/.3**2).mean()),
            turn_vd20=float(2.5*np.exp(-wz_error[selected]**2/p['yaw_rate_std_radps']**2).mean()),
            gun_yaw_old=float(-.5*cost(10,20)[selected&valid].mean()) if np.any(selected&valid) else None,
            gun_yaw_vd20=float(-.5*cost(3,10)[selected&valid].mean()) if np.any(selected&valid) else None))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs',nargs='+',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=dict(reviews=[review(path) for path in args.logs],
        method='200Hz actual root pose and 18-axis encoder FK; 1s central displacement for travel direction; '
               'full base rotation for gun yaw; 50Hz command ZOH. No commanded gun pose substitutes for actual gun axis.',
        limitations='Travel direction is measured displacement, not a ground-truth path tangent. '
                     'Reward rates are offline approximations on OLD trajectories, not trained VD20 results; '
                     'native gyro is ZOH and root velocity is position-differentiated; no AMP/dt weighting.',
        vd20_profile=contract.alignment_profile(),no_simulation=True,no_training=True,deployment_accepted=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    for r in result['reviews']:
        median = lambda value: value['median'] if value is not None else None
        print(r['simulator'],r['iteration'],'body/travel deg',median(r['body_vs_travel_parallel_abs_deg_1s']),
              'gun/travel deg',median(r['gun_vs_travel_parallel_abs_deg_1s']),
              'gun/command deg',median(r['gun_vs_command_base_xy_abs_deg']),
              'counterfactual rates',r['counterfactual_reward_rates'])


if __name__=='__main__':
    main()
