"""Independent full re-run of a selected trial, observing the original sensors.

The recorder runs in its own process. Velocity inputs, contacts and simulated
joint poses must match the unrecorded run, including data after parking.
"""
import argparse
import os
from unittest.mock import patch
import numpy as np
import cv2
from study import BASE, TRIALS, digest, read, save, folder, jobs
import rollout

DEMO = {"left": ("end", 4, 0), "bend": ("recent", 0, 2),
        "long": ("recent",9,0), "rear": ("mid_up",4,0),
        "offset": ("recent",4,1), "high": ("shorter",4,0), "straight": ("end",0,0)}


def selection(name, tag):
    model,index,roads = DEMO[name]
    suite={"long":"duration","rear":"edges"}.get(name,"primary")
    return next(j for j in jobs(tag,suite) if j[1:4]==(model,index,0) and j[-1]==roads
                and (name!="rear" or j[5]=="noisy"))


def recorded(name, tag):
    return folder(selection(name,tag), TRIALS/"recordings")


def view(v):
    uv = v.get("waypoints_uv",[])
    valid = bool(v.get("valid"))
    return dict(valid=valid, uv=uv if valid else [], reason=str(v.get("reason","")),
                extension=int((v.get("front_filter") or {}).get("extra_current_pixels",0)))


def repeat(name, tag):
    j = selection(name,tag)
    out = recorded(name,tag)
    ref = folder(j)
    if tag=="trim2" and not ref.exists():
        ref = folder(j,BASE)
    assert not out.exists(), out
    assert (ref/"qpos.npz").exists(), ref
    os.environ["R5S_NEW_ROADS"]=str(j[-1])
    engine = rollout.trial.ex.closed
    old_plant = engine.vt.full.Plant
    plant, pictures, traces = [], [], []
    class Record(old_plant):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            plant.append(self)

    import vd24_mount
    process = vd24_mount.FloorSession.process
    def snapshot(instance, packet_fn, fm, fi, rm, ri, depth, sensor):
        packet, meta = process(instance,packet_fn,fm,fi,rm,ri,depth,sensor)
        seq = int(rm["sequence"])
        assert fi.shape==(360,640,3) and ri.shape==(480,640,3) and depth.shape==ri.shape[:2]
        assert seq==fm["sequence"] and abs(fm["capture_timestamp"]-rm["capture_timestamp"])<1e-6
        if not traces:
            print("front",view(packet["front"])["valid"],"rear",view(packet["rear"])["valid"],
                  "depth",depth.dtype, np.percentile(depth[depth>0],(10,90)))
        traces.append(dict(seq=seq,t=float(rm["capture_timestamp"]-10.),
                           front=view(packet["front"]),rear=view(packet["rear"])))
        pictures.append(dict(front=fi.copy(),rear=ri.copy(),depth=depth.copy()))
        return packet,meta

    with patch.object(rollout,"TRIALS",TRIALS/"recordings"), patch.object(
        engine.vt.full,"Plant",Record), patch.object(vd24_mount.FloorSession,"process",snapshot):
        rollout.one(j)
    assert len(plant)==1
    info = read(out/"summary.json")
    assert info["events"]==read(ref/"summary.json")["events"]
    assert info["final_mode"]=="prone_hold" and not info["all_contacts"]
    q = np.asarray(plant[0].frames)
    z = np.asarray(plant[0].gaps)
    assert len(q)==len(z)==int(round(info["ready_at"]/.002))
    if tag=="bend4":
        assert read(out/"lower.json")==read(ref/"lower.json")
    checks = {}
    for kind in ("qpos","contacts","velocity","feet","velocity_gt"):
        with np.load(out/(kind+".npz")) as a, np.load(ref/(kind+".npz")) as b:
            assert set(a.files)==set(b.files)
            for k in a.files:
                np.testing.assert_array_equal(a[k], b[k])
            checks[kind]=a.files
    obs = read(out/"inputs.json")
    assert len(traces)==len(obs) and len(traces)==len(read(out/"rim.json")["records"])
    for r,front in zip(traces,obs):
        assert r["seq"]==front["sequence"] and r["front"]["valid"]==bool(front["valid"])
        if front["valid"]:
            np.testing.assert_allclose(r["front"]["uv"],front["uv"])
    np.savez_compressed(out/"preparation.npz",qpos=q,gap_mm=z)
    np.savez_compressed(out/"cameras.npz", **{k:np.asarray([p[k] for p in pictures]) for k in pictures[0]})
    save(out/"traces.json",traces)
    meta = dict(identical=True,profile=name,tag=tag,tests=checks,seed=info["case"]["seed"],
                pre_ticks=len(q),frames=len(traces),pre_gap_mm=float(z.min()),
                front_valid=sum(r["front"]["valid"] for r in traces),
                rear_valid=sum(r["rear"]["valid"] for r in traces),
                extension=sum(r["front"]["extension"]>0 for r in traces),
                reference=str(folder(j).relative_to(TRIALS)),actor=read(ref/"experiment.json")["actor"])
    save(out/"match.json",meta)
    print("match",meta)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("name",choices=list(DEMO))
    args = parser.parse_args()
    repeat(args.name,args.tag)
