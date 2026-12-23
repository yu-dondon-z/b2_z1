"""Matched VD24 R5R MuJoCo comparison. Never run an SDK or a hardware entry point."""
import argparse
import os
import sys
import subprocess
from collections import Counter
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
from study import OUT,BASE,ROOT,HERE,TRIALS,read,save,table,digest,jobs,folder,other

SCRIPTS=HERE.parent/"vd24_r5s"
ARCHIVE=BASE.parent/"vd24_board/r5s_20261222/physical"
OLD="vd24_pc4_20261222_r5r"
TARGET="bend4"


def cases():
    for j in jobs(TARGET,"primary"):
        if j[1]=="end":
            yield j


def directory(j,base=TRIALS):
    return base/"legacy/end/original"/f"offset_{j[3]:+d}"/f"long_{j[2]:02d}"


def verify(p):
    assert read(p/"summary.json")["release"]==OLD
    required=["inputs.json","scene.json","motion.json","rear.json","events.json","feet.npz","contacts.npz"]
    for name in required:
        assert (p/name).is_file(), p/name
    for k in ("inputs.json","rear.json"):
        assert not any(w in (p/k).read_text().lower() for w in
                       ("out of memory","cuda error","cudnn_status","device-side assert","cublas_status"))
    frozen=ARCHIVE/p.relative_to(TRIALS/"legacy")
    if frozen.is_dir():
        for q in required[:-1]+["summary.json"]:
            assert digest(frozen/q)==digest(p/q),p/q


def run(movie_only=False):
    manifest=ROOT/"releases"/OLD/"sha256.json"
    assert digest(manifest)=="945a93f485c26543ad0521196bddc57555c144e34ea74b9bd864a255e3741fb9"
    for name,checksum in read(manifest).items():
        assert digest(manifest.parent/name)==checksum
    log=OUT/"logs"
    log.mkdir(exist_ok=True,parents=True)
    work=list(cases())
    assert len(work)==30
    if movie_only:
        work=[j for j in work if j[2]==4 and j[3]==0]
        assert len(work)==1
    env=dict(os.environ,R5S_TRIALS=str(TRIALS/"legacy"),R5S_CONTACTS="1",
             R5S_NEW_ROADS="0",MUJOCO_GL="egl",PYTHONDONTWRITEBYTECODE="1")
    for ix,j in enumerate(work):
        p=directory(j)
        if not p.is_dir():
            output=log/f"r5r_{j[2]}_{j[3]:+d}.txt"
            with output.open("w") as f:
                result=subprocess.run([sys.executable,"-u",str(SCRIPTS/"physical.py"),
                                       f"original,end,{j[2]},{j[3]}"],env=env,
                                      cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(str(output)+"\n"+output.read_text()[:560])
        verify(p)
        s=read(p/"summary.json")
        print(ix+1,"/",len(work),j[3],j[2],s["stop_reason"],s["all_contacts"],flush=True)


def single(p,tag):
    from quality import trajectory,m
    from scores import evidence,peak_low
    t,v,_,c=trajectory(p)
    s=read(p/"summary.json")
    assert s["case"]["stop_s"]==18 and s["case"]["lag_ms"]==120 and s["case"]["mass"]==1
    assert s["period_s"]==.30 and s["lag_s"]==.35
    assert s["final_mode"]=="prone_hold" and s["stop_completed"]
    with patch.object(evidence,"peak_low",peak_low):
        r=evidence.read_scene(p.parent,int(p.name[-2:]))
    use=(t>=2.4)&(t<min(s["case"]["stop_s"],s["stop_s"])-.01)
    gap=1000*c["gap"]
    timed=not s["early"] and s["stop_reason"]=="X" and not s["trip"]
    hit=abs(gap[use]-45)<=10.
    contact=bool(s["all_contacts"])
    assert r["done"]==(timed and not contact)
    z=m.contact_metrics(p,s["stop_s"])
    return dict(tag=tag,seed=s["case"]["seed"],planned=timed,reason=s["stop_reason"],
                stop_s=s["stop_s"],contact=contact,done=r["done"],p95_mm=r["p95_mm"],
                leg_ms=s["case"]["delay_ms"],yaw=s["yaw"],offset=s["offset"],
                height_pct=float(100*hit.mean()),pass80=bool(r["done"] and hit.mean()>=.8),
                minimum=s["all_minimum_gap_mm"],contact_ticks=s["all_contacts"],
                tcp=float(np.mean(v[use])),slip=z.get("slip_mm_per_m"),low=r["low_s"],
                rapid=s["rapid_return_chain"],short=s["short_returns"],peak=r["peak_request_rad"],
                walk_x=s["walk_x"],brake_deg=s["pitch_brake_pp"],samples=int(use.sum()),
                frames_below=int((gap[use]<0.).sum()),summary=digest(p/"summary.json"),
                trace=digest(p/"contacts.npz"),feet=digest(p/"feet.npz"))


def result(block):
    return dict(n=len(block),planned=sum(x["planned"] for x in block),
                contact=sum(x["contact"] for x in block),done=sum(x["done"] for x in block),
                pass80=sum(x["pass80"] for x in block),rapid=sum(x["rapid"]>=2 for x in block),
                reasons=Counter(x["reason"] for x in block),minimum=min(x["minimum"] for x in block),
                short=sum(x["short"] for x in block),below=sum(x["frames_below"]>0 for x in block))


def report():
    rows=[]
    for j in cases():
        p=directory(j)
        verify(p)
        a=read(p/"summary.json")
        q=folder(j)
        b=read(q/"summary.json")
        for k in ("case","yaw","offset","lag_s","period_s","ready_at"):
            assert a[k]==b[k],(p,k)
        assert digest(p/"scene.json")==digest(q/"scene.json")
        assert a["release"]==OLD and b["release"]=="vd24_pc4_20261222_r5s"
        with np.load(p/"contacts.npz") as c,np.load(q/"contacts.npz") as d:
            for name in ("base","tip","foot_height","gap"):
                np.testing.assert_allclose(c[name][0],d[name][0],atol=1.e-10,rtol=0)
        for path,tag in ((p,"R5R"),(q,TARGET)):
            r=single(path,tag)
            r.update(index=j[2],offset_override=j[3])
            rows.append(r)
    groups={}
    for offset in (None,0,-90,90):
        items=[r for r in rows if offset is None or r["offset_override"]==offset]
        assert len(items)==(60 if offset is None else 20)
        matched=[(a,b) for a,b in zip(items[::2],items[1::2]) if a["planned"] and b["planned"]]
        assert matched
        both=[]
        for block in zip(*matched):
            part={}
            for k in ("tcp","slip","low","peak","height_pct","p95_mm","walk_x","brake_deg"):
                sample=[r[k] for r in block if r[k] is not None]
                part[k]=median(sample) if sample else None
                part[k+"_n"]=len(sample)
            both.append(part)
        groups["all" if offset is None else str(offset)]=dict(n=len(matched),
            stats=[result(items[::2]),result(items[1::2])],paired=both)
    table(OUT/"results/legacy.csv",rows)
    save(OUT/"results/legacy.json",groups)
    print(groups["all"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Use Python assertions.")
    if sys.argv[1:]==["--run"]:run()
    elif sys.argv[1:]==["--only-video"]:run(True)
    elif sys.argv[1:]==["--score"]:report()
    else:raise SystemExit("legacy.py --run, --only-video or --score")
