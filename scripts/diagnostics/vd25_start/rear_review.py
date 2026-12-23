"""Observe existing rear path decisions during a repeated simulation. No policy input changes."""
import os
import sys
from unittest.mock import patch

import cv2
import numpy as np

from study import BASE, OUT, TRIALS, read, save, table, jobs, folder
import rollout


def describe(mask):
    import rear_near
    vertical=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((13,1),np.uint8))
    _,labels,stats,_=cv2.connectedComponentsWithStats(vertical,connectivity=8)
    items=[]
    for i,row in enumerate(stats[1:],1):
        x,y,w,h,n=map(int,row)
        if h<12:continue
        part=labels[y:y+h,x:x+w]==i
        left=part.argmax(1)
        right=w-1-part[:,::-1].argmax(1)
        width=right-left+1
        median=np.median(width)
        mid=np.rint(.5*(left+right)+x).astype(int)-x
        valid=((width>=.60*median)&(width<=1.55*median)&(part.sum(1)>=.78*width)
               &part[np.arange(h),mid])
        strip=rear_near._strip(labels,i,row)
        anchor=strip is not None and strip[-1,1]>=.80*mask.shape[0] and np.ptp(strip[:,1])>=55
        items.append(dict(x=x,y=y,w=w,h=h,pixels=n,good=int(valid.sum()),width=median,
                          strip=strip is not None,anchor=bool(anchor)))
    return sorted(items,key=lambda a:a["pixels"],reverse=True)


def collect(tag,kind):
    import vd24_mount

    name,index=("mid_up",44) if kind=="noisy" else ("longer",60)
    group="edge_"+kind+"_"+tag
    j=next(j for j in jobs(tag,"edges") if j[4]==group and j[1]==name and j[2]==4)
    dest=TRIALS/"rear_samples"
    out=folder(j,dest)
    ref=folder(j)
    if not ref.exists() and tag=="trim2":ref=folder(j,BASE)
    assert ref.exists() and not out.exists()
    current={}
    rows=[]
    old=vd24_mount.FloorSession.process
    media=OUT/"results/rear"
    media.mkdir(parents=True,exist_ok=True)

    def snapshot(instance,packet_fn,fm,fi,rm,ri,depth,sensor):
        # The fixture imports the detector from the selected package at runtime.
        import rear_hold,front_geometry
        cls=front_geometry.BoardRearPerception
        original=cls._centerline
        def monitor(owner,*args,**kwargs):
            if getattr(owner,"_rear_geometry_context",None) is None:
                return original(owner,*args,**kwargs)
            extract=owner._extract_centerline
            def inspect(mask,*a,**kw):
                current["masks"].append(mask.copy())
                current["segments"].append(describe(mask))
                if seq==index and len(current["masks"])==1 and tag=="bend4":
                    ctx=owner._rear_geometry_context
                    keys=("gray","depth_m","raw_mask","allowed_pixels","blocked")
                    np.savez_compressed(media/(tag+"_"+kind+".npz"),mask=mask,
                                        **{k:ctx[k] for k in keys})
                res=extract(mask,*a,**kw)
                if res is not None:current["line"]=res.waypoints_uv.copy()
                return res
            with patch.object(owner,"_extract_centerline",inspect):
                return original(owner,*args,**kwargs)
        seq=int(rm["sequence"])
        current.update(watch=abs(seq-index)<=1,masks=[],segments=[],line=None)
        if not current["watch"]:
            return old(instance,packet_fn,fm,fi,rm,ri,depth,sensor)
        with patch.object(cls,"_centerline",monitor):
            result,meta=old(instance,packet_fn,fm,fi,rm,ri,depth,sensor)
        if current["watch"]:
            rear=result["rear"]
            raw=ri.copy()
            focus=ri.copy()
            why=rear.get("reason")
            if current["masks"]:
                mask=np.maximum.reduce(current["masks"])
                focus=np.rint(focus*.48).astype(np.uint8)
                focus[mask>0]=[0,185,255]
                if current["line"] is not None:
                    for u,v in current["line"]:
                        cv2.circle(focus,(int(round(u)),int(round(v))),3,(130,255,36),-1)
            else:
                raise AssertionError("capture missed rear perception")
            filename=f"{tag}_{kind}_{seq}.png"
            assert cv2.imwrite(str(media/filename),np.hstack((raw,focus)))
            rows.append(dict(seq=seq,tag=tag,kind=kind,ok=rear.get("valid"),why=why,
                 front=result["front"].get("valid"),pause_eligible=rear_hold.can_pause(rear),
                 support_m=rear.get("path_length_m"),depth_ratio=rear.get("rear_direct_depth_ratio"),
                 mask_area=int(np.count_nonzero(mask)),near_area=int(np.count_nonzero(mask[int(.8*len(mask)):])),
                 components=current["segments"],file=filename))
        return result,meta

    os.environ["R5S_NEW_ROADS"]=str(j[-1])
    with patch.object(rollout,"TRIALS",dest), \
            patch.object(vd24_mount.FloorSession,"process",snapshot):
        rollout.one(j)
    assert [r["seq"] for r in rows]==list(range(index-1,index+2))
    for name in ("contacts","feet","velocity","velocity_gt"):
        with np.load(out/(name+".npz")) as a,np.load(ref/(name+".npz")) as b:
            for key in a.files:np.testing.assert_array_equal(a[key],b[key])
    assert read(ref/"summary.json")["events"]==read(out/"summary.json")["events"]
    save(media/f"{tag}_{kind}.json",rows)
    for row in rows:
        print(row["seq"],row["ok"],row["why"],row["near_area"],row["components"][0][:2])


if __name__=="__main__":
    collect(*sys.argv[1:])
