"""Extra sensor-level holdout on bend4. Only the rear RGB and aligned depth are disturbed.

Use the exact 60 fresh road specifications. Render from the current pose each
step. Perturb the original rear pair before registration, segmentation and
auxiliary height estimation. The front camera and both control networks stay
unchanged. No recorded field frame or robot command is supplied to the simulator.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import argparse
import os
import subprocess
import sys

from study import HERE,OUT,TRIALS,read,save,folder,jobs,digest

LABEL="sensor_optics"
FILE=Path(__file__).resolve()
ALL=list(jobs("bend4","fresh"))


def measure(image,z,rm,trace):
    import cv2
    import numpy as np
    assert z.shape==(480,640) and image.shape==(480,640,3)
    # Warp the observed dropout pattern only onto the detected white sleeve.
    # Apply the observed blur to *all* RGB rows, including the tape.
    d,_,_=trace.apply("pattern",int(rm["sequence"]),z[:190,120:520],
                      image[:190,120:520],rm)
    rec=trace.history[-1]
    rec["sigma"]=trace.sigmas[str(rec["pattern"])]
    assert rec["sigma"]>0
    color=cv2.GaussianBlur(image,(0,0),rec["sigma"])
    depth=z.copy()
    depth[:190,120:520]=d
    assert np.array_equal(np.isnan(z),np.isnan(depth))
    assert int(np.count_nonzero((z>0)&(depth==0)))==rec["removed"]
    rec["edited"]=int(np.count_nonzero((image!=color).any(axis=2)))
    rec["tape_rows_edited"]=int(np.count_nonzero((image[240:]!=color[240:]).any(axis=2)))
    return color,depth


def child(n):
    import rollout
    import vd24_mount
    from transfer import Transfer,META
    assert TRIALS.name==LABEL
    job=ALL[n]
    p=folder(job)
    ref=folder(job,TRIALS.parent)
    assert not p.exists() and (ref/"summary.json").is_file()
    transfer=Transfer(job[2])
    original=vd24_mount.HoverCamera.capture
    def camera(instance,packet_fn,fm,fi,rm,ri,z,sensor,since):
        image,depth=measure(ri,z,rm,transfer)
        packet,meta=original(instance,packet_fn,fm,fi,rm,image,depth,sensor,since)
        rear=packet["rear"]
        transfer.history[-1].update(visible=bool(rear.get("valid")),why=rear.get("reason"),
                                      sequence=rm["sequence"],floor=packet["r5s_floor"]["state"])
        return packet,meta
    os.environ["R5S_NEW_ROADS"]=str(job[-1])
    with patch.object(vd24_mount.HoverCamera,"capture",camera):
        rollout.one(job)
    assert transfer.history and any(q["tape_rows_edited"] for q in transfer.history)
    spec=read(p/"experiment.json")
    assert spec==read(ref/"experiment.json")
    for file in ("settings.json","ground.npy","scene.json"):
        assert digest(p/file)==digest(ref/file)
    save(p/"sensor.json",dict(code=digest(FILE),optics=digest(META),reference=digest(ref/"summary.json"),
         pattern_code=digest(HERE.parent/"vd25_height/transfer.py"),
         history=transfer.history))


def run(n):
    a=ALL[n]
    p=folder(a,TRIALS/LABEL)
    if p.exists():
        assert read(p/"sensor.json")["code"]==digest(FILE),p
        return "verified"
    out=OUT/"logs"/f"sensor_{n:02d}.txt"
    out.parent.mkdir(exist_ok=True,parents=True)
    env=dict(os.environ,VD25_TRIALS=str(TRIALS/LABEL),R5S_CONTACTS="1",PYTHONDONTWRITEBYTECODE="1",
             OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",LP_NUM_THREADS="2")
    for attempt in range(2):
        with out.open("w") as f:
            result=subprocess.run([sys.executable,"-u",str(FILE),"--child",str(n)],cwd=HERE,env=env,
                                   stdout=f,stderr=subprocess.STDOUT)
        if not result.returncode or attempt or p.exists() or "getCount is non-monotonic" not in out.read_text():
            break
        out.rename(out.with_suffix(".clock-error"))
    if result.returncode:
        raise RuntimeError(str(out)+"\n"+out.read_text()[-730:])
    assert read(p/"sensor.json")["code"]==digest(FILE)
    return read(p/"summary.json")["stop_reason"] if (p/"summary.json").exists() else "static rejection"


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child",type=int,help=argparse.SUPPRESS)
    parser.add_argument("-j",type=int,default=2)
    args=parser.parse_args()
    if args.child is not None:
        child(args.child)
    else:
        assert len(ALL)==60
        with ThreadPoolExecutor(max_workers=args.j) as queue:
            futures=[queue.submit(run,i) for i in range(len(ALL))]
            for i,f in enumerate(futures):
                try:
                    print(i+1,len(ALL),*ALL[i][1:3],f.result(),flush=True)
                except Exception:
                    for item in futures:item.cancel()
                    raise
