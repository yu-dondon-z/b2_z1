"""Observe the same simulated rear image before and after the full input disturbance.

The clean frame in this comparison is a copy from the disturbed rollout, not a
second trajectory. No unperturbed data are forwarded to the controller.
"""
import os
from pathlib import Path
from unittest.mock import patch
import numpy as np
from study import TRIALS,OUT,read,digest,save,folder
from rear_optics import ALL,LABEL,measure
import rollout

JOB=ALL[0]


def record():
    import vd24_mount
    from transfer import Transfer
    job=JOB
    ref=folder(job,TRIALS/LABEL)
    base=TRIALS/"sensor_capture"
    path=folder(job,base)
    assert not path.exists()
    assert read(ref/"summary.json")["case"]["seed"]==96310
    trace=Transfer(job[2])
    original=vd24_mount.HoverCamera.capture
    snapshots=[]
    observations=[]
    def camera(instance,packet_fn,fm,fi,rm,ri,z,sensor,since):
        image,depth=measure(ri,z,rm,trace)
        removed=(z>0)&(depth==0)
        snapshots.append((ri.copy(),image.copy(),depth.copy(),removed))
        packet,meta=original(instance,packet_fn,fm,fi,rm,image,depth,sensor,since)
        rear=packet["rear"]
        trace.history[-1].update(visible=bool(rear.get("valid")),why=rear.get("reason"),
                                 sequence=rm["sequence"],floor=packet["r5s_floor"]["state"])
        observations.append(dict(seq=rm["sequence"],uv=rear.get("waypoints_uv",[]) if rear.get("valid") else []))
        return packet,meta
    os.environ["R5S_NEW_ROADS"]=str(job[-1])
    with patch.object(rollout,"TRIALS",base),patch.object(vd24_mount.HoverCamera,"capture",camera):
        rollout.one(job)
    assert read(ref/"sensor.json")["history"]==trace.history
    for k in ("summary.json","contacts.npz","qpos.npz","rim.json","feet.npz","velocity.npz",
              "ground.npy","velocity_gt.npz","inputs.json","rear.json","lower.json"):
        assert digest(ref/k)==digest(path/k),k
    data=read(path/"rim.json")["records"]
    assert len(data)==len(snapshots)==len(observations)
    for i,(r,item) in enumerate(zip(data,observations)):
        assert r["seq"]==item["seq"]==i+1
    np.savez_compressed(base/"raw.npz",**{k:np.stack(q) for k,q in
                     zip(("unfiltered","input","depth","removed"),zip(*snapshots))})
    save(base/"trace.json",observations)
    print("All sensor decisions and trajectory hashes identical",len(snapshots))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--example"]:
        from sweep import run
        import rear_optics
        print(run(JOB))
        print(rear_optics.run(0))
    elif sys.argv[1:]:
        raise SystemExit("sensor_capture.py [--example]")
    record()
