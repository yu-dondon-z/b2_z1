"""Optional audit of an independently encoded seven-video set against published files."""
from pathlib import Path
import argparse
import json
import cv2
import numpy as np
from verify_release import OUT,MOVIES,read,digest


def compare(media,root):
    result=[]
    for k,n in MOVIES.items():
        file="vd25_"+k+".mp4"
        a=OUT/"media"/file
        b=media/file
        m,r=(read(p.with_suffix(".json")) for p in [a,b])
        for key in ("frames","trials","fps","width","height","seconds"):
            assert m[key]==r[key],(file,key)
        assert m["sha256"]==digest(a) and r["sha256"]==digest(b)
        left=cv2.VideoCapture(str(a))
        right=cv2.VideoCapture(str(b))
        diff=[]
        try:
            for i in range(n):
                ok,u=left.read()
                ready,v=right.read()
                assert ok and ready and u.shape==v.shape==(900,1600,3),(file,i)
                delta=cv2.absdiff(u,v)
                diff.append(float(sum(cv2.mean(delta)[:3])/3.))
            assert not left.read()[0] and not right.read()[0],file
        finally:
            left.release()
            right.release()
        row=dict(file=file,frames=n,same_trajectory_metadata=True,published=m["sha256"],repeat=r["sha256"],
                 mean_abs_8bit=float(np.mean(diff)),max_frame_mean_abs_8bit=float(max(diff)),
                 worst_frame=int(np.argmax(diff)))
        print(file,n,round(row["mean_abs_8bit"],4),round(row["max_frame_mean_abs_8bit"],4),flush=True)
        result.append(row)
    root.write_text(json.dumps(result,indent=1)+"\n",encoding="utf8")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Do not use -O")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media",type=Path)
    parser.add_argument("--out",type=Path,default=OUT/"logs/encoding_compare.json")
    args=parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    compare(args.media,args.out)
