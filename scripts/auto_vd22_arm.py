"""Foreground simulation-only VD22 arm course. No export, hardware or tracking-stage transfer."""
import argparse
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import uuid
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT/'logs/rsl_rl/b2_z1_vd22_staged_amp'
OUT = ROOT/'outputs/vd22_auto_arm_v1'
SEED = LOG/'2026-11-19_21-15-31_vd22_arm_small_xy20_long/model_250.pt'
SHA = 'c2dea87dc19c1434e1873deedf9335cd57f9eec351755c3ae4f62c2e9303ae13'
OLD = ROOT/'outputs/vd22_small_review_20261120_A8uifH'
STAGES = ('mid25','full25','full50','full75')
FEET = ('FL','FR','RL','RR')

def dump(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def evaluate(run, cksha, task, mode, seed, reset):
    sys.path.insert(0,str(ROOT/'scripts/diagnostics'))
    from review_vd22_stage import report
    m = json.loads((run/'manifest.json').read_text())
    if (m['checkpoint_sha256'],m['task'],m['exercise'],m['seed'],m['reset_mode']) != (
            cksha,'Unitree-b2z1-VD22-'+task,mode,seed,reset):
        raise ValueError(f'Mismatched rollout: {run}')
    r = report(run)
    causes = r['terminal'] or {}
    if (r['status'] != 'completed_sampled_play' or abs(r['duration_s']-30)>0.01 or
            causes.get('causes',{}).get('time_out') != [0] or
            any(v for k,v in causes.get('causes',{}).items() if k!='time_out')):
        return {'pass':False,'reason':'incomplete or unsafe episode','run':str(run)}
    metrics = {}
    def check(key, value, lo, hi):
        metrics[key] = dict(value=float(value) if value is not None and np.isfinite(value) else None,
                            ok=bool(value is not None and lo<=value<=hi and np.isfinite(value)))
    check('speed',r['along_path_speed_mps'],.18,.22)
    check('repeat_fraction',r['repeats']/max(1,r['meaningful_landings']),0,.10)
    check('cross_p95_mm',r['base_cross_track_mm']['p95'],0,40)
    check('yaw_median_deg',r['base_path_yaw_error']['absolute_deg']['median'],0,5)
    check('tcp_p95_mm',r['tcp_error_mm']['p95'],0,40)
    check('tcp_jitter_mm',r['tcp_highpass_3hz_path_normal_rms_mm'],0,1.)
    # Same-seed reviewed hold-500 baseline; non-regression, NOT the deployment standard.
    parent = (ROOT/'outputs/vd22_holdxy20_500_wUb8gB/hold.json' if seed==42 else
              ROOT/'outputs/vd22_hold500_seed43_lsA1Zh/review.json')
    ref, = json.loads(parent.read_text())
    for f in FEET:
        foot=r['feet'][f+'_foot']
        base=ref['feet'][f+'_foot']
        check(f+'_landings',foot['meaningful_landings'],.75*base['meaningful_landings'],1.25*base['meaningful_landings'])
        check(f+'_clearance_mm',foot['peak_clearance_mm']['median'],.80*base['peak_clearance_mm']['median'],float('inf'))
        check(f+'_impact_N',r['foot_impacts'][f]['upward_force_peak_50ms_n']['p95'],0,
              1.20*ref['foot_impacts'][f]['upward_force_peak_50ms_n']['p95'])
    if mode=='move':
        with gzip.open(run/'physics_200hz.jsonl.gz','rt') as stream:
            rows=[x for l in stream if 3<=(x:=json.loads(l))['time_s']<=29]
        def arr(k): return np.asarray([x[k][0] for x in rows])
        w,x,y,z=arr('base_quat_wxyz').T
        yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        t=np.array([r['time_s'] for r in rows])*2*np.pi/m['arm_period_s'][0]
        design=np.column_stack((np.ones_like(t),np.sin(t),np.cos(t)))
        def phasor(k):
            d=arr(k)-arr('base_position_w')
            _,s,c=np.linalg.lstsq(design,-np.sin(yaw)*d[:,0]+np.cos(yaw)*d[:,1],rcond=None)[0]
            return complex(s,c)
        cmd=phasor('tcp_command_world_50hz_zoh')
        act=phasor('tcp_position_w')
        check('command_fraction',abs(cmd)/abs(m['arm_amplitude_m'][0]),.85,1.15)
        ratio=act/cmd if abs(cmd)>1e-6 else complex(float('nan'))
        check('amplitude_gain',abs(ratio),.8,1.2)
        check('phase_deg',abs(np.angle(ratio,deg=True)),0,20)
    return dict(run=str(run),metrics=metrics,**{'pass':all(v['ok'] for v in metrics.values())})

def gate(ck,stage,folder,existing=False):
    checks=[]
    sha=digest(ck)
    for seed,reset in ((42,'nominal'),(43,'mixed')):
        for mode in ('hold','move'):
            if existing:
                where=OLD/('250_'+('43_' if seed==43 else '')+mode)
            else:
                where=folder/f'{seed}_{mode}'
                proc=subprocess.run(['bash','scripts/play_vd22.sh','--stage',stage,'--exercise',mode,'--checkpoint',str(ck),
                                '--seed',str(seed),'--reset-mode',reset,'--no-render','--output-root',str(where)],cwd=ROOT)
                if proc.returncode and not (proc.returncode==2 and any(where.glob('play_*/summary.json'))):
                    proc.check_returncode()
            run,=where.glob('play_*')
            checks.append(evaluate(run,sha,'ArmSmallXY20' if existing else stage.capitalize(),mode,seed,reset))
    result=dict(checkpoint=str(ck),sha256=sha,checks=checks,passed=all(c['pass'] for c in checks))
    dump(folder/'verdict.json',result)
    return result['passed']

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check-only',action='store_true',help='re-score the existing small-250 plays only')
    args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=OUT/'state.json'
    if args.check_only or not state.exists():
        if digest(SEED)!=SHA: raise ValueError('Wrong initial checkpoint')
        ok=gate(SEED,None,OUT,True)
        print('Small-250 gate:',ok,OUT/'verdict.json',flush=True)
        if not ok: raise SystemExit(2)
        if args.check_only: return
        dump(state,dict(level=0,chunk=0,source=str(SEED),sha=SHA))
    while True:
        s=json.loads(state.read_text())
        if s['level']==len(STAGES) or s['chunk']>=4:
            print('All arm gates passed.' if s['level']==len(STAGES) else 'Four failed checks: paused for review.',state)
            return
        stage=STAGES[s['level']]
        ck=Path(s['source'])
        if digest(ck)!=s['sha']: raise ValueError('Source checkpoint changed')
        # Persist last assessed boundary. An interruption repeats at most one chunk.
        name='auto_'+stage+'_'+uuid.uuid4().hex[:12]
        folder=OUT/name
        folder.mkdir()
        resume=s['chunk']>0
        flags=(['--resume','--load_run',ck.parent.name,'--checkpoint',ck.name] if resume else ['--vd22-from',str(ck)])
        subprocess.run(['bash','scripts/train_vd22.sh',stage,*flags,'--run_name',name,'--max_iterations',
                        '251' if resume else '250'],cwd=ROOT,check=True)
        run,=LOG.glob('*_'+name)
        iteration=int(ck.stem.split('_')[-1])+250 if resume else 249
        candidate=run/f'model_{iteration}.pt'
        ok=gate(candidate,stage,folder)
        dump(state,dict(level=s['level']+int(ok),chunk=0 if ok else s['chunk']+1,
                        source=str(candidate),sha=digest(candidate),verdict=str(folder/'verdict.json')))
        print(stage,'PASS: promote' if ok else 'FAIL: stay',folder/'verdict.json',flush=True)

if __name__=='__main__': main()
