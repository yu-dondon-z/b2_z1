"""Deterministic rejection probes for the measured rear fallback, isolated from motion.

This checks the actual rescue code on the two recorded simulated camera inputs
on which it activated. The corruptions are applied to the post-segmentation
arrays. The test cannot assess segmentation recall or closed-loop safety.
"""
from collections import Counter
import numpy as np

from study import OUT, read, save, table, digest
from near_strip import lower

ROOT = OUT / "results/rear"


def probe(kind):
    path = ROOT / ("bend4_"+kind+".npz")
    with np.load(path,allow_pickle=False) as observed:
        sensor={k:observed[k] for k in observed.files}
    mask=sensor.pop("mask")
    info={}
    base=lower(mask,sensor,info)
    assert base is not None
    assert not base[:96].any() and np.array_equal(base[96:],mask[96:])
    observed=read(path.with_suffix(".json"))[1]
    assert observed["ok"] and observed["depth_ratio"]>=.25 and observed["front"]
    assert observed["support_m"]>.12 and observed["mask_area"]==int(np.count_nonzero(mask))
    top,bottom=info["first"],info["last"]
    assert top==96 and bottom>=447
    xs=np.argmax(mask!=0,axis=1)
    assert xs[top:bottom+1].min()>30
    rows=[]
    scenarios=("depth_missing","depth_nan","roi_lost","blocked","raw_missing",
               "no_contrast","cross","parallel","blank","real_gap","split","bottom_lost")
    for corruption in scenarios:
        for k,anchor in enumerate(np.linspace(top+12,bottom-18,10).astype(int)):
            context={k:v.copy() for k,v in sensor.items()}
            x=mask.copy()
            band=slice(anchor,anchor+4+k)
            if corruption=="depth_missing":context["depth_m"][band,:]=0.
            if corruption=="depth_nan":context["depth_m"][band,:]=np.nan
            if corruption=="roi_lost":context["allowed_pixels"][band,:]=False
            if corruption=="blocked":context["blocked"][band,:]=True
            if corruption=="raw_missing":context["raw_mask"][band,:]=0
            if corruption=="no_contrast":context["gray"][band,:]=74
            if corruption=="cross":x[band,60:540]=255
            if corruption=="parallel":x[100:455,70+18*k:85+18*k]=255
            if corruption=="blank":x[0:bottom+1,5*k:640-5*k]=0
            if corruption=="real_gap":x[band,:]=0
            if corruption=="split":
                center=int(xs[anchor])+10
                x[anchor:anchor+18,center-3:center+3]=0
            if corruption=="bottom_lost":x[305+k*11:,:]=0
            result={}
            selected=lower(x,context,result)
            rows.append(dict(kind=kind,change=corruption,case=k,status=result["status"],selected=selected is not None))
    # Make every near-edge break span the full mask. This checks different
    # fragment heights and sizes of the image opening, including a 1-row gap.
    border=0
    for width in (1,2,4,6,9,12,13,17,21,24,32):
        for offset in range(0,64):
            x=mask.copy()
            end=bottom+1-offset
            x[end-width:end]=0
            detail={}
            assert lower(x,sensor,detail) is None,(kind,width,offset,detail)
            border+=1
    stat=dict(kind=kind,base=info,measured_m=observed["support_m"],depth_ratio=observed["depth_ratio"],
              extra_bottom_rejected=border,
              sha256=digest(path),n=len(rows),selected=sum(r["selected"] for r in rows),
              counts=Counter(r["status"] for r in rows))
    return stat,rows


def main():
    items=[probe(k) for k in ("noisy","interrupted")]
    stats=[a for a,b in items]
    samples=[q for a,b in items for q in b]
    assert len(samples)==240 and not any(r["selected"] for r in samples)
    assert sum(r["extra_bottom_rejected"] for r in stats)==1408
    save(OUT/"results/rear_cases.json",stats)
    table(OUT/"results/rear_cases.csv",samples)
    for s in stats:print(s["kind"],s["selected"],"/",s["n"],s["counts"])


if __name__=="__main__":
    main()
