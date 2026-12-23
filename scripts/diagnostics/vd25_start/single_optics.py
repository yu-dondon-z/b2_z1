"""Separate sensor effects on the same 60 frozen routes, before any perception.
No command changes or replacement of missing height measurements.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import argparse
import os
import subprocess
import sys

from rear_optics import ALL,measure,FILE
from study import HERE,OUT,TRIALS,read,save,folder,digest

MODES=("holes","blur")
SELF=Path(__file__).resolve()


def one(mode,n):
    import rollout
    import vd24_mount
    from transfer import Transfer,META
    assert TRIALS.name=="sensor_"+mode and mode in MODES
    job=ALL[n]
    p=folder(job)
    ref=folder(job,TRIALS.parent)
    assert not p.exists() and (ref/"summary.json").is_file()
    trace=Transfer(job[2])
    base=vd24_mount.HoverCamera.capture

    def camera(instance,packet_fn,fm,fi,rm,ri,z,sensor,since):
        rgb,depth=measure(ri,z,rm,trace)
        h=trace.history[-1]
        if mode=="holes":
            rgb=ri
            h.update(edited=0,tape_rows_edited=0,sigma=0.)
        else:
            depth=z
            h.update(removed=0)
        assert (rgb is ri)==(mode=="holes")
        assert (depth is z)==(mode=="blur")
        packet,meta=base(instance,packet_fn,fm,fi,rm,rgb,depth,sensor,since)
        rear=packet["rear"]
        h.update(visible=bool(rear.get("valid")),why=rear.get("reason"),
                 sequence=rm["sequence"],floor=packet["r5s_floor"]["state"])
        return packet,meta
    os.environ["R5S_NEW_ROADS"]=str(job[-1])
    with patch.object(vd24_mount.HoverCamera,"capture",camera):
        rollout.one(job)
    for f in ("experiment.json","settings.json","ground.npy","scene.json"):
        assert digest(p/f)==digest(ref/f),f
    save(p/"sensor.json",dict(mode=mode,code=digest(SELF),source=digest(FILE),optics=digest(META),
        reference=digest(ref/"summary.json"),pattern_code=digest(HERE.parent/"vd25_height/transfer.py"),
        history=trace.history))


def run(pair):
    mode,n=pair
    p=folder(ALL[n],TRIALS/("sensor_"+mode))
    if p.exists():
        assert read(p/"sensor.json")["code"]==digest(SELF),p
        return "verified"
    log=OUT/"logs"/f"{mode}_{n:02d}.txt"
    log.parent.mkdir(exist_ok=True,parents=True)
    env=dict(os.environ,VD25_TRIALS=str(TRIALS/("sensor_"+mode)),R5S_CONTACTS="1",
             PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
             MKL_NUM_THREADS="1",LP_NUM_THREADS="2")
    for attempt in range(2):
        with log.open("w") as f:
            result=subprocess.run([sys.executable,"-u",str(SELF),"--child",mode,str(n)],
                                  cwd=HERE,env=env,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode==0 or attempt or p.exists() or "getCount is non-monotonic" not in log.read_text():
            break
        log.rename(log.with_suffix(".clock-error"))
    if result.returncode:
        raise RuntimeError(str(log)+"\n"+log.read_text()[-710:])
    assert read(p/"sensor.json")["code"]==digest(SELF)
    return read(p/"summary.json")["stop_reason"] if (p/"summary.json").is_file() else "static rejection"


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child",nargs=2,help=argparse.SUPPRESS)
    parser.add_argument("-j",type=int,default=2)
    args=parser.parse_args()
    if args.child:
        one(args.child[0],int(args.child[1]))
    else:
        assert len(ALL)==60
        order=[46,20]+[i for i in range(60) if i not in (20,46)]
        work=[(m,i) for i in order for m in MODES]
        with ThreadPoolExecutor(max_workers=args.j) as queue:
            futures=[queue.submit(run,key) for key in work]
            for i,f in enumerate(futures):
                try:
                    print(i+1,len(work),*work[i],f.result(),flush=True)
                except Exception:
                    for item in futures:item.cancel()
                    raise
