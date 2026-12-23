"""Verify the changed measurements, pair by the physical setup and score the raw-rear challenge."""
from pathlib import Path
import os
import sys
import argparse
from collections import Counter

# Use the same scorer and exporter in a separate process, always pointed at
# the auxiliary directory. References are read from the unmodified trial set.
base=Path(os.environ.get("VD25_TRIALS",str(Path(__file__).resolve().parents[3]/"outputs/vd25_start_20261223/trials"))).resolve()
os.environ["VD25_TRIALS"]=str(base/"sensor_optics")
import numpy as np
from study import TRIALS,OUT,read,digest,save,table,folder
from rear_optics import FILE,ALL,LABEL
from evaluate import score,summary
from export_samples import export
from transfer import META


def analyse(count):
    assert TRIALS==base/LABEL
    ref=[r for r in read(OUT/"results/bend4_fresh.json") if r["variant"]=="bend4"]
    clean,disturbed,records=[],[],[]
    assert len(ref)==len(ALL)==60
    for a,job in zip(ref[:count],ALL):
        p=folder(job)
        original=folder(job,base)
        meta=read(p/"sensor.json")
        assert meta["code"]==digest(FILE) and meta["optics"]==digest(META)
        assert meta["pattern_code"]==digest(FILE.parent.parent/"vd25_height/transfer.py")
        assert a["trial_hash"]==meta["reference"]==digest(original/"summary.json")
        for k in ("experiment.json","scene.json","settings.json","ground.npy"):
            assert digest(original/k)==digest(p/k)
        log=meta["history"]
        assert len(log)>0 and all(r["sequence"]==r["seq"] and r["sigma"]>0 for r in log)
        assert all(r["edited"]>=r["tape_rows_edited"]>0 for r in log)
        assert all(0<=r["removed"]<=r["candidates"] for r in log)
        b=score(job)
        assert b["file"]==a["file"] and b["variant"]==a["variant"]=="bend4"
        for k in ("seed","model","case","mass","leg_ms","arm_ms","yaw_deg","offset_m","road_key","actor_hash"):
            assert a[k]==b[k]
        assert b["stopped"]=="prone_hold"
        active=[r for r in log if r["floor"]=="frozen"]
        records.append(dict(seed=b["seed"],model=b["model"],images=len(log),verified=len(active),
            degraded_depth=sum(bool(r["removed"]) for r in log),candidates=sum(r["candidates"] for r in log),
            removed=sum(r["removed"] for r in log),after_registration_invalid=sum(not r["visible"] for r in active),
            clean=a["done"],disturbed=b["done"],old_pass=a["pass80"],new_pass=b["pass80"],
            old_active=a["active_pct"],new_active=b["active_pct"],old_height=a["height_45_10_pct"],
            new_height=b["height_45_10_pct"],contact=b["contact"],min_mm=b["gap_min"],stop=b["stop_time"],
            reason=b["trip"] or b["reason"],sigmas_min=min(r["sigma"] for r in log),
            sigmas_max=max(r["sigma"] for r in log),recovery=len(read(p/"lower.json")),
            ref=a["trial_hash"],test=b["trial_hash"],trace=digest(p/"sensor.json")))
        clean.append(a)
        b["test"]="blur_entire_rear_and_drop_sleeve_depth"
        disturbed.append(b)
    total={name:sum(r[name] for r in records) for name in ("images","degraded_depth","candidates","removed",
                            "verified","after_registration_invalid","recovery")}
    joint=[(a,b) for a,b in zip(clean,disturbed) if a["done"] and b["done"]]
    by_pair={"n":len(joint)}
    if joint:
        for k in ("height_45_10_pct","p95_mm","active_pct","simultaneous_pct","slip_mm_per_m"):
            by_pair[k]=[float(np.median([r[k] for r in block])) for block in zip(*joint)]
    data=dict(clean=summary(clean),disturbed=summary(disturbed),counts=total,pair=by_pair,
        stop_by_reason=Counter(str(r["reason"]) for r in records if not r["disturbed"]),
        lost=[r["seed"] for r in records if r["clean"] and not r["disturbed"]],
        recovered=[r["seed"] for r in records if not r["clean"] and r["disturbed"]],
        sigma=[min(r["sigmas_min"] for r in records),max(r["sigmas_max"] for r in records)])
    print(total,by_pair,data["lost"],data["recovered"])
    if count==60:
        dest=OUT/"results"
        save(dest/"sensor_summary.json",data)
        table(dest/"sensor_pairs.csv",records)
        save(dest/"rear_optics.json",disturbed)
        table(dest/"rear_optics.csv",disturbed)
        export("rear","optics")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser()
    parser.add_argument("--limit",type=int,default=60)
    args=parser.parse_args()
    assert 1<=args.limit<=60
    analyse(args.limit)
