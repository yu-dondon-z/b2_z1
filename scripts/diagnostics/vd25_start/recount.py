"""Recount frame-level statistics from the exported CSVs using only Python's standard library.

No neural networks, simulator modules, original experiment directory or trusted
aggregate rates are needed for the recomputation. Runs must use Python assertions.
"""
from pathlib import Path
from collections import defaultdict
from statistics import median
from math import isfinite
import csv
import gzip
import hashlib
import json
import argparse

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[2]/"outputs/vd25_start_20261223"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def recount(source, label):
    desc=read(source/"samples"/(label+".json"))
    p=source/"samples"/desc["file"]
    assert hashlib.sha256(p.read_bytes()).hexdigest()==desc["sha256"]
    rows=read(source/"results"/(label+".json"))
    meta=desc["trials"]
    assert len(rows)==len(meta)
    last=-1
    ticks=[0]*len(rows)
    names="lat5 lat10 lat15 lat20 z5 z10 speed triple high low early_n early_hit steady_n steady_hit".split()
    counts=[dict.fromkeys(names,0) for _ in rows]
    with gzip.open(p,"rt",encoding="ascii") as f:
        inp=csv.reader(f)
        assert next(inp)==["id","t_ms","gap_mm","lateral_mm","tangent_m_s"]
        for j,t,g,y,v in inp:
            i=int(j)
            assert last<=i<=last+1 and 0<=i<len(rows)
            last=i
            ms=int(t)
            assert ms==2400+ticks[i]*10
            assert ms/1000 < min(rows[i]["stop_time"],rows[i]["horizon"])-.01+1e-9
            ticks[i]+=1
            mm,lat,vel=float(g),abs(float(y)),float(v)
            assert isfinite(mm) and isfinite(lat) and isfinite(vel)
            h=35<=mm<=55
            lateral=lat<=20.
            speed=.15<=vel<=.25
            early=ms<8000
            c=counts[i]
            c["lat5"]+=lat<=5
            c["lat10"]+=lat<=10
            c["lat15"]+=lat<=15
            c["lat20"]+=lateral
            c["z5"]+=40<=mm<=50
            c["z10"]+=h
            c["speed"]+=speed
            c["triple"]+=h and lateral and speed
            c["high"]+=mm>55.
            c["low"]+=mm<35.
            c["early_n"]+=early
            c["early_hit"]+=early and h
            c["steady_n"]+=not early
            c["steady_hit"]+=not early and h
    totals=defaultdict(list)
    for i,(d,r,c,n) in enumerate(zip(meta,rows,counts,ticks)):
        assert d["id"]==i and d["seed"]==r["seed"] and d["file"]==r["file"]
        assert n==r["tcp_samples"] and n>0
        assert c==d["counts"], (label,i,{k:(c[k],d["counts"][k]) for k in c if c[k]!=d["counts"][k]})
        assert c["z10"]+c["high"]+c["low"]==n
        assert c["z10"]==r["height_hits"] and c["triple"]==r["joint_hits"]
        assert abs(r["height_45_10_pct"]-100*c["z10"]/n)<1.e-7
        assert abs(r["simultaneous_pct"]-100*c["triple"]/n)<1.e-7
        assert abs(r["first8_pct"]-100*c["early_hit"]/c["early_n"])<1.e-7
        if c["steady_n"]>50:
            assert abs(r["steady_height_pct"]-100*c["steady_hit"]/c["steady_n"])<1.e-7
        assert r["pass80"]==(r["done"] and 5*c["z10"]>=4*n)
        if r["done"]:
            assert r["reason"]=="X" and r["stop_time"]>=r["horizon"]-.002
            assert r["stopped"]=="prone_hold" and not r["contact"] and not r["trip"]
        totals[r["variant"]].append(dict(frames=n,**c,done=r["done"]))
    report={}
    for tag,part in totals.items():
        good=[r for r in part if r["done"]]
        n=sum(r["frames"] for r in part)
        report[tag]=dict(runs=len(part),done=len(good),frames=n,
            pass80=sum(5*r["z10"]>=4*r["frames"] for r in good),
            median_height=median(100*r["z10"]/r["frames"] for r in good) if good else None,
            counts={k:sum(r[k] for r in part) for k in names})
    return report


def run(source, labels):
    if not __debug__:
        raise RuntimeError("Assertions required. Run without -O.")
    assert labels and len(set(labels))==len(labels)
    report={}
    for l in labels:
        report[l]=recount(source,l)
        print(l, *(f'{k} {v["frames"]} samples' for k,v in report[l].items()),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels",nargs="*")
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--save",action="store_true")
    args=parser.parse_args()
    labels=args.labels or sorted(p.stem for p in (args.output/"samples").glob("bend4_*.json"))
    if not args.labels:
        labels.extend(p.stem for p in sorted((args.output/"samples").glob("rear_*.json")))
    report=run(args.output,labels)
    if args.save:
        (args.output/"recount.json").write_text(json.dumps(report,indent=1,allow_nan=False)+"\n")
    print("All exported samples and threshold counts agree.")
