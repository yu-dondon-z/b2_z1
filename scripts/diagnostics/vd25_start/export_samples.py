"""Export anonymous, full-rate physical samples and decision traces for offline review."""
import argparse
import gzip
from pathlib import Path
import numpy as np
from study import OUT,TRIALS,BASE,read,save,digest,table
from quality import trajectory,m

SETS=("primary","geometry","reserved","fresh","heldout","duration","front","legdelay",
      "rim","hard","edges","bias","transfer")
KEYS=["lat5","lat10","lat15","lat20","z5","z10","speed","triple","high","low","early_n","early_hit",
      "steady_n","steady_hit"]


def samples(row):
    p=TRIALS/row["file"]
    if not p.is_dir():
        assert row["variant"]=="trim2"
        p=BASE/row["file"]
    assert digest(p/"summary.json")==row["trial_hash"]
    t,v,_,c=trajectory(p)
    ground=p/"ground.npy"
    if not ground.exists():
        ground=m.OUT/"arm_observation/closed/plus"/p.name/"ground.npy"
    assert digest(ground)==row["road_key"]
    stations=np.load(ground)
    use=(t>=2.4)&(t<min(row["horizon"],row["stop_time"])-.01)
    x,y=c["tip"][use,:2].T
    y0=np.interp(x,*stations.T)
    gap=c["gap"][use]*1000
    lat=(y-y0)*1000
    speed=v[use]
    ms=np.rint(t[use]*1.e3).astype(np.int32)
    np.testing.assert_array_equal(ms,2400+np.arange(len(ms))*10)
    assert len(ms)==row["tcp_samples"]
    hit=abs(gap-45.)<=10.
    ok=abs(speed-.2)<=.05
    triple=hit&ok&(abs(lat)<=20)
    early=ms<8000
    assert int(hit.sum())==row["height_hits"] and int(triple.sum())==row["joint_hits"]
    counts=dict(zip(KEYS,[int(v.sum()) for v in [
        *(abs(lat)<=d for d in (5,10,15,20)),abs(gap-45)<=5,hit,ok,triple,
        (gap>55),(gap<35),early,early&hit,~early,~early&hit]]))
    # A simple independent distance check. Only count the first visit to a new
    # maximum x in a trial. Idle and reverse frames add no progress.
    dx=np.diff(np.maximum.accumulate(x),prepend=x[0])
    weight=dx*np.hypot(1.,np.interp(x,*np.stack((stations[:,0],np.gradient(stations[:,1],stations[:,0])))))
    onset=np.flatnonzero((t>=0)&(t<min(row["stop_time"],row["horizon"])))
    summary=read(p/"summary.json")
    rec=dict(counts=counts,forward_m=float(weight.sum()),
             within_m=float(weight[hit].sum()),all3_m=float(weight[triple].sum()),
             tracking_low_mm=float(c["gap"][onset].min()*1000),
             curve_peak=float(summary.get("curve_peak") or 0),
             short_returns=summary["short_returns"],min_interval_s=summary.get("min_period_s"))
    # Distinguish measurements from target actuation. No historical path
    # samples are drawn as current observations.
    inputs=read(p/"inputs.json")
    rec["extended_frames"]=sum(bool((r.get("diag") or {}).get("extra_current_pixels")) for r in inputs)
    rec["extended_valid"]=sum(bool((r.get("diag") or {}).get("extra_current_pixels")) and r["valid"] for r in inputs)
    grid=np.column_stack((ms,gap,lat,speed))
    assert np.isfinite(grid).all()
    return p,grid,rec


def compact(p,row,out):
    """Local-only evidence, organized by trial. No recordings from physical hardware."""
    out=out/row["file"]
    out.mkdir(parents=True,exist_ok=True)
    # Preserve all original guard and camera decisions. No images of the lab.
    import tarfile
    names=("experiment.json","summary.json","scene.json","inputs.json","events.json","motion.json",
           "rim.json","rear.json","settings.json","latency.json","guard.json","registration.json",
           "transfer.json","disturbance.json","ground.npy","qpos.npz","contacts.npz","feet.npz",
           "velocity.npz","velocity_gt.npz")
    target=out/"evidence.tar.gz"
    if target.exists():
        with tarfile.open(target) as f:
            assert f.extractfile("summary.json").read()==(p/"summary.json").read_bytes()
        return
    tmp=out/"staging.tar.gz"
    with tarfile.open(tmp,"w:gz",compresslevel=2) as f:
        for name in names:
            path=p/name
            if path.is_file():
                f.add(path,arcname=name,recursive=False)
    tmp.replace(target)


def export(tag,suite,retain=False):
    rows=read(OUT/"results"/(tag+"_"+suite+".json"))
    work=OUT/"samples"
    work.mkdir(parents=True,exist_ok=True)
    dest=work/(tag+"_"+suite+".csv.gz")
    view=[]
    detail=[]
    with gzip.GzipFile(str(dest),"wb",compresslevel=5,mtime=0) as fh:
        fh.write(b"id,t_ms,gap_mm,lateral_mm,tangent_m_s\n")
        for i,r in enumerate(rows):
            p,g,a=samples(r)
            # 1 nm distance and 1 nm/s velocity resolution. The independent
            # reader checks every threshold count after text conversion.
            np.savetxt(fh,g,delimiter=",",fmt=[str(i)+",%d","%.7f","%.7f","%.9f"])
            detail.append(dict(id=i,file=r["file"],seed=r["seed"],**a))
            if suite in ("primary","fresh","duration","reserved","geometry","heldout"):
                stride=5 if r["horizon"]<30 else 10
                phys=np.rint(g[::stride]*np.array([1,10,10,1000])).astype(int)
                view.append(dict(id=i,data=phys))
            if retain and r["variant"]==tag:
                compact(p,r,OUT/"retained")
    save(dest.with_suffix("").with_suffix(".json"),dict(file=dest.name,sha256=digest(dest),trials=detail))
    if view:
        save(TRIALS/"view"/(tag+"_"+suite+".json"),view)
    print(suite,len(rows),sum(r["tcp_samples"] for r in rows),dest.stat().st_size,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("suites",nargs="+")
    parser.add_argument("--retain",action="store_true",help="Also keep full simulation traces locally.")
    a=parser.parse_args()
    for suite in (SETS if a.suites==["all"] else a.suites):
        export(a.tag,suite,a.retain)
