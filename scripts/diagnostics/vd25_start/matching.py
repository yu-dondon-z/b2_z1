"""Audit the incremental rear change without deciding success on predicted errors.

Both sets contain full closed-loop trials. Compare all unmodified traces,
including scheduled stops, negative camera checks and gait protection.
For changed cases compare the trajectories up to the first different input.
"""
from collections import Counter
import argparse
import numpy as np

from study import OUT,TRIALS,HERE,folder,jobs,other,digest,read,save,table
from sweep import finished
from export_samples import SETS

OLD="bend3"
NEW="bend4"


def pair(j):
    a=other(j,OLD)
    assert finished(a) and finished(j)
    p,q=folder(a),folder(j)
    entries=read(q/"lower.json")
    record=dict(group=j[4].rsplit("_",1)[0],scene=j[1],index=j[2],offset=j[3],
                attempted=len(entries),applied=sum(r["status"]=="measured" for r in entries))
    if not record["applied"]:
        # Group identity differs only in experiment.json and lower.json.
        files={f.name for f in p.iterdir() if f.is_file()}-{"experiment.json","error.txt"}
        checked={f.name for f in q.iterdir() if f.is_file()}-{"experiment.json","lower.json","error.txt"}
        assert files==checked,(p,files-checked,checked-files)
        count=0
        for file in files:
            assert digest(p/file)==digest(q/file),(p,file)
            count+=1
        assert count>=4
        record.update(identical=True,identical_files=count)
        if (q/"summary.json").exists():
            record["summary"]=digest(q/"summary.json")
        else:
            assert (p/"error.txt").read_text()==(q/"error.txt").read_text()
            record["summary"]=digest(q/"error.txt")
    else:
        x=read(p/"summary.json")
        y=read(q/"summary.json")
        assert x["case"]==y["case"] and digest(p/"scene.json")==digest(q/"scene.json")
        old=read(p/"rear.json")
        new=read(q/"rear.json")
        index=next(i for i,(s,t) in enumerate(zip(old,new)) if s!=t)
        first,last=old[index],new[index]
        assert first["seq"]==last["seq"] and first["front"] and last["front"]
        assert not first["valid"] and last["valid"] and last["path"]>.12
        assert first["why"]=="rear path lacks near-body longitudinal evidence"
        assert x["stop_reason"]=="vision_or_original_stop" and y["stop_reason"]=="X"
        assert len(entries)==1 and entries[0]["rows"]==376 and not y["all_contacts"]
        with np.load(p/"contacts.npz") as left,np.load(q/"contacts.npz") as right:
            n=int((left["t"]<x["stop_s"]-1.e-7).sum())
            for key in left.files:
                np.testing.assert_array_equal(left[key][:n],right[key][:n])
        for name,k in (("feet","t"),("velocity","time")):
            with np.load(p/(name+".npz")) as left,np.load(q/(name+".npz")) as right:
                m=len(left[k])
                assert left[k][-1]<x["stop_s"]
                for key in left.files:
                    np.testing.assert_array_equal(left[key],right[key][:m])
        record.update(identical=False,summary=digest(q/"summary.json"),prior_summary=digest(p/"summary.json"),
                      seed=y["case"]["seed"],seq=last["seq"],support=last["path"],
                      before_s=x["stop_s"],after_s=y["stop_s"],identical_100hz=n,
                      identical_controls=m,details=entries[0])
    return record


def check(suites):
    data=[]
    for suite in suites:
        part=[dict(suite=suite,**pair(j)) for j in jobs(NEW,suite)]
        data.extend(part)
        print(suite,len(part),sum(r["identical"] for r in part),"identical",flush=True)
    if set(suites)==set(SETS)|{"faults"}:
        assert len(data)==698
        different=[r for r in data if not r["identical"]]
        assert {r["suite"] for r in different}=={"edges"} and len(different)==2
        summary=dict(n=len(data),identical=sum(r["identical"] for r in data),
                     identical_files=sum(r.get("identical_files",0) for r in data),
                     attempts=sum(r["attempted"] for r in data),changed=different,
                     code=digest(HERE/"near_strip.py"))
        save(OUT/"results/matching.json",summary)
        table(OUT/"results/matching.csv",data)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("suites",nargs="*")
    a=p.parse_args()
    check(a.suites or list(SETS)+["faults"])
