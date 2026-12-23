"""Matched clean / depth dropout / RGB blur / combined comparisons.

Run after rear_optics, single_optics, evaluate and sensor_score. Score one
directory per process so the reference and manipulated inputs cannot mix.
"""
from pathlib import Path
import os
import sys
import subprocess
from statistics import median

FOLDER=Path(__file__).resolve().parent
base=Path(os.environ.get("VD25_TRIALS",str(FOLDER.parents[2]/"outputs/vd25_start_20261223/trials"))).resolve()
if len(sys.argv)==3 and sys.argv[1]=="--score":
    assert sys.argv[2] in ("holes","blur")
    os.environ["VD25_TRIALS"]=str(base/("sensor_"+sys.argv[2]))

from study import OUT,HERE,TRIALS,folder,digest,read,save,table
from single_optics import ALL,MODES,SELF,FILE
from evaluate import score,summary
from export_samples import export
from transfer import META,Transfer
from validation import NAMES

D=OUT/"results"


def clean():
    return [r for r in read(D/"bend4_fresh.json") if r["variant"]=="bend4"]


def single(mode):
    assert mode in MODES and TRIALS==base/("sensor_"+mode)
    rows=[]
    for job,origin in zip(ALL,clean()):
        p=folder(job)
        a=read(p/"sensor.json")
        assert a["mode"]==mode and a["code"]==digest(SELF) and a["source"]==digest(FILE)
        assert a["optics"]==digest(META)
        assert a["pattern_code"]==digest(HERE.parent/"vd25_height/transfer.py")
        assert a["reference"]==origin["trial_hash"]
        for k in ("experiment.json","settings.json","ground.npy","scene.json"):
            assert digest(p/k)==digest(folder(job,base)/k)
        hx=a["history"]
        lens=Transfer(job[2])
        assert hx and len(hx)==len(read(p/"rear.json"))
        for i,h in enumerate(hx):
            assert h["seq"]==h["sequence"]==i+1
            assert h["pattern"]==lens.sequences[(i+1-11+7*job[2])%len(lens.sequences)]
            if mode=="blur":
                assert h["removed"]==0 and h["edited"]>=h["tape_rows_edited"]>0
                assert h["sigma"]==lens.sigmas[str(h["pattern"])]
            else:
                assert h["sigma"]==h["edited"]==h["tape_rows_edited"]==0
                assert 0<=h["removed"]<=h["candidates"]
        row=score(job)
        assert row["stopped"]=="prone_hold" and row["file"]==origin["file"]
        row.update(test=mode,trace=digest(p/"sensor.json"),frames_changed=sum(q["edited"]>0 or q["removed"]>0 for q in hx),
            dropped=sum(q["removed"] for q in hx),candidate_pixels=sum(q["candidates"] for q in hx),
            path_rejected=sum(q["floor"]=="frozen" and not q["visible"] for q in hx))
        rows.append(row)
    assert len(rows)==60
    save(D/f"rear_{mode}.json",rows)
    table(D/f"rear_{mode}.csv",rows)
    export("rear",mode)


def matrix():
    blocks={"clean":clean()}
    for m in (*MODES,"optics"):
        blocks[m]=read(D/f"rear_{m}.json")
    assert all(len(v)==60 for v in blocks.values())
    keys=("seed","model","case","mass","leg_ms","arm_ms","yaw_deg","offset_m","road_key","actor_hash","file")
    rows=[]
    for i,group in enumerate(zip(*blocks.values())):
        assert len({tuple(r[k] for k in keys) for r in group})==1
        common=all(r["done"] for r in group)
        for tag,r in zip(blocks,group):
            p=folder(ALL[i],base if tag=="clean" else base/("sensor_"+tag))
            assert digest(p/"summary.json")==r["trial_hash"]
            front=read(p/"inputs.json")
            rear=read(p/"rear.json")
            assert len(front)==len(rear)
            first=next((a for a in front if not a["valid"]),None)
            rows.append(dict(mode=tag,case=r["case"],model=r["model"],seed=r["seed"],matched=common,
                done=r["done"],pass80=r["pass80"],stop_s=r["stop_time"],reason=r["reason"],contact=r["contact"],
                minimum_mm=r["gap_min"],height=r["height_45_10_pct"],active=r["active_pct"],
                triple=r["simultaneous_pct"],p95_mm=r["p95_mm"],reason_front=first["reason"] if first else None,
                first_rejected=first["sequence"] if first else None,ref=r["trial_hash"]))
    records=[]
    for m,block in blocks.items():
        part=[r for r in rows if r["matched"] and r["mode"]==m]
        totals=summary(block)
        paired={k:median(x[k] for x in part) for k in ("height","active","p95_mm","triple")}
        records.append(dict(mode=m,n=60,common=len(part),done=totals["done"],pass80=totals["pass80"],
            minimum=totals["minimum"],contact=totals["contact"],frames=totals["frames"],hits=totals["hits"],
            pooled_pct=totals["hits"]*100/totals["frames"],medians=paired,
            early=[r["seed"] for r in block if not r["done"]],
            by_road=[dict(model=k,stats=summary([r for r in block if r["model"]==k])) for k in NAMES]))
    pairwise=[]
    paired=[r for r in rows if r["mode"]=="clean" and r["matched"]]
    for m in (*MODES,"optics"):
        part=[r for r in rows if r["mode"]==m and r["matched"]]
        assert [r["seed"] for r in part]==[r["seed"] for r in paired]
        delta=[x["height"]-y["height"] for x,y in zip(part,paired)]
        pairwise.append(dict(mode=m,n=len(delta),delta_pp=median(delta),
               improved=sum(d>0 for d in delta),unchanged=sum(d==0 for d in delta),worse=sum(d<0 for d in delta)))
    save(D/"sensor_matrix.json",dict(treatments=records,matched_delta=pairwise))
    table(D/"sensor_matrix.csv",rows)
    for r in records:
        print(r["mode"],r["common"],r["done"],r["pass80"],r["medians"],r["early"])
    print(pairwise)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    if len(sys.argv)==3 and sys.argv[1]=="--score":
        single(sys.argv[2])
    elif sys.argv[1:]==[]:
        for mode in MODES:
            subprocess.run([sys.executable,str(Path(__file__).resolve()),"--score",mode],cwd=HERE,check=True)
        matrix()
    else:
        raise SystemExit("python sensor_matrix.py")
