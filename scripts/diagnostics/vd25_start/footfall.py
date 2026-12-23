"""Replay selected episodes to distinguish a height crossing from a loaded contact.

The original 10 mm -> 1 mm return marker and all pass conditions are retained.
This observer reads the 500 Hz state only. It passes no value to either network.
"""
import os
import sys
from unittest.mock import patch
from functools import partial
import numpy as np
from study import BASE, TRIALS, OUT, read, save, table, folder, jobs
import rollout
import contact

NAMES = ("FL","FR","RL","RR")


def measure(job):
    dest=TRIALS/"force_replay"
    p=folder(job,dest)
    ref=folder(job)
    if job[0]=="trim2" and not ref.exists():
        ref=folder(job,BASE)
    assert (ref/"summary.json").is_file() and not p.exists()
    vt=rollout.trial.ex.closed.vt
    original=vt.Rig.physics
    samples=[]
    events=[]
    def sample(machine):
        i=machine.tick
        original(machine)
        if i==0:
            assert all(machine.model.geom(j).name.startswith(n+"_foot") for j,n in zip(machine.feet,NAMES))
        load,_=contact.contacts(machine)
        z=machine.data.geom_xpos[machine.feet,2].copy()-.032
        samples.append(np.r_[i*.002,z,load])
        if len(machine.contacts)>len(events):
            events.extend(machine.contacts[len(events):])
    os.environ["R5S_NEW_ROADS"]=str(job[-1])
    import delay_probe
    with patch.object(vt.Rig,"physics",sample),patch.object(rollout,"TRIALS",dest), \
            patch.object(delay_probe,"folder",partial(folder,base=dest)):
        rollout.one(job)
    s=read(ref/"summary.json")
    assert read(p/"summary.json")["events"]==s["events"]
    assert s["touchdowns"]==len(events)
    a=np.asarray(samples)
    for kind in ("contacts","velocity","feet"):
        with np.load(ref/(kind+".npz")) as x,np.load(p/(kind+".npz")) as y:
            for k in x.files:
                np.testing.assert_array_equal(x[k],y[k])
    c=dict(np.load(ref/"contacts.npz"))
    np.testing.assert_allclose(a[::5,0],c["t"],atol=1e-9)
    np.testing.assert_array_equal(a[::5,1:5],c["foot_height"])
    np.testing.assert_array_equal(a[::5,5:],c["load"])
    np.savez_compressed(p/"force.npz",samples=a,events=np.asarray(events))
    return audit(job)


def audit(job):
    p=folder(job,TRIALS/"force_replay")
    s=read(p/"summary.json")
    with np.load(p/"force.npz") as f:
        a=f["samples"]
        events=f["events"]
    time=a[:,0]
    out=[]
    around=[]
    last={}
    for t,foot,air in events:
        i=int(foot)
        if i in last and t-last[i]<.25:
            u=last[i]
            gap=(time>=u)&(time<t)
            touch1=(time>=u-.012)&(time<=min(u+.022,t-.006))
            touch2=(time>=t-.006)&(time<=t+.022)
            load=a[:,5+i]
            z=a[:,1+i]*1000.
            # Include the immediate approach for diagnosis, not for counting a new contact.
            out.append(dict(foot=NAMES[i],first_s=u,second_s=t,
                delta_ms=round(1000.*(t-u)),after_stop_s=round(u-s["stop_s"],4),
                first_min_mm=z[touch1].min(),first_load_n=load[touch1].max(),
                second_load_n=load[touch2].max(),lift_mm=z[gap].max(),
                above_10_ms=int(np.sum(gap&(z>10)))*2))
            for k in np.flatnonzero((time>=u-.09)&(time<=t+.09)):
                around.append(dict(ms=int(round(time[k]*1000)),foot=NAMES[i],height_mm=z[k],load_n=load[k]))
        last[i]=t
    assert len(out)==s["short_returns"]
    item=dict(seed=s["case"]["seed"],variant=job[0],stop_s=s["stop_s"],group=job[4],
              rapid_chain=s["rapid_return_chain"],matched_100hz=True,returns=out)
    name=f'{job[0]}_{job[1]}_{s["case"]["seed"]}'
    if job[4].startswith(("edge_","reserved_lag")):
        name+="_"+job[4].rsplit("_",1)[0]
    save(OUT/"results/feet"/(name+".json"),item)
    if around:
        table(OUT/"results/feet"/(name+".csv"),around)
    print(item,flush=True)
    return item


if __name__=="__main__":
    tag,suite,label,index=sys.argv[1:5]
    active=[x for x in jobs(tag,suite) if x[1]==label and x[2]==int(index)
            and (len(sys.argv)<6 or sys.argv[5].startswith("--") or x[4]==sys.argv[5])]
    if len(active)!=1:
        raise ValueError(f"Specify the group as the fifth argument. Matching jobs: {active}")
    j=active[0]
    (audit if "--audit" in sys.argv else measure)(j)
