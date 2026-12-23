"""Cross-check simulator height and lateral error at the available 25 Hz poses.

Only uses saved generalized positions, the rigid fixture and roadmap. Derive
the end from link06 in a fresh model and sample both ends of the cylinder.
The original evaluation uses the 100 Hz tip trajectory and reported gap.
"""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import numpy as np
import mujoco as mj

from study import OUT,TRIALS,read,save,table,folder,jobs,digest
from legacy import directory,cases
from export_samples import SETS
import experiment as ex

ANGLES=np.arange(1024)*2.*np.pi/1024
CIRCLE=.028*np.array((np.cos(ANGLES),np.sin(ANGLES)))


def verify(model,state,p):
    spec=read(p/"scene.json")
    info=read(p/"summary.json")
    tip_local=np.array(spec["tip_m"])
    axis=np.array(spec["axis"])
    assert abs(np.linalg.norm(axis)-1)<1.e-8
    normal=np.cross([0.,1.,0.],axis)
    normal/=np.linalg.norm(normal)
    tangents=np.column_stack([normal,np.cross(normal,axis)])
    with np.load(p/"qpos.npz") as f:
        assert f["fps"]==25
        poses=f["qpos"]
    with np.load(p/"contacts.npz") as f:
        t,gap,tip=(f[name][::4] for name in ("t","gap","tip"))
    assert len(poses)==len(gap)==len(t)==len(tip)
    use=(t>=0)&(t<info["stop_s"])
    body=state.body("link06")
    centers=np.zeros((use.sum(),3))
    vertical=np.zeros_like(centers)
    for i,q in enumerate(poses[use]):
        state.qpos[:]=q
        mj.mj_kinematics(model,state)
        rotation=body.xmat.reshape(3,3)
        centers[i]=body.xpos+rotation@tip_local
        vertical[i]=rotation[2]
    assert len(centers)>1
    center_error=1.e3*np.max(abs(centers-tip[use]))
    lower=np.minimum(0.,-1.1*(vertical@axis))
    assert np.all(lower==0.)
    ring=(vertical@tangents)@CIRCLE
    recomputed=centers[:,2]+ring.min(axis=1)+lower
    error=1.e3*np.max(abs(recomputed-gap[use]))
    assert center_error<.001 and error<.0002,(p,center_error,error)
    road=p/"ground.npy"
    if not road.is_file():
        from quality import m
        road=m.OUT/"arm_observation/closed/plus"/p.name/"ground.npy"
    line=np.load(road)
    assert np.all(np.diff(line[:,0])>0)
    def signed(q):
        return (q[:,1]-np.interp(q[:,0],*line.T))*1.e3
    lat_error=np.max(abs(signed(centers)-signed(tip[use])))
    assert lat_error<.002
    score=(t[use]>=2.4)&(t[use]<min(info["stop_s"],info["case"]["stop_s"])-.01)
    def valid(z):
        return abs(1000*z[score]-45)<=10
    return dict(seed=info["case"]["seed"],poses=len(centers),scored=int(score.sum()),
                classification_changes=int(np.sum(valid(recomputed)!=valid(gap[use]))),
                below_mm=float(1.e3*min(recomputed)),touched_25hz=bool(min(recomputed)<0),
                center_diff_mm=float(center_error),lateral_diff_mm=float(lat_error),
                gap_diff_mm=float(error),pose_sha256=digest(p/"qpos.npz"))


def sample(suites):
    for s in suites:
        if s=="legacy":
            for job in cases():
                yield s,"R5R",directory(job)
        else:
            for job in jobs("bend4",s):
                yield s,"bend4",folder(job)


def all_suites(suites):
    rows=[]
    with TemporaryDirectory() as tmp:
        # Link06 kinematics are independent of the fixture mass and direction.
        model=ex.physical.kit.physical(ex.physical.scene("end"),Path(tmp))
        np.testing.assert_allclose(model.geom(ex.physical.kit.TUBE).size[:2],[.028,.55])
        state=mj.MjData(model)
        for s,tag,p in sample(suites):
            assert (p/"summary.json").exists(),p
            if not (p/"qpos.npz").is_file():
                continue
            row=verify(model,state,p)
            rows.append(dict(suite=s,tag=tag,file=str(p.relative_to(TRIALS)),**row))
    assert rows
    stat=dict(trials=len(rows),per_group=Counter(r["suite"] for r in rows),circle_points=1024,
              maximum={k:max(r[k] for r in rows) for k in ("center_diff_mm","lateral_diff_mm","gap_diff_mm")},
              **{k:sum(r[k] for r in rows) for k in ("poses","scored","classification_changes")})
    if set(suites)==set(SETS)|{"legacy"}:
        assert stat["per_group"]["primary"]==24 and stat["per_group"]["legacy"]==3
        save(OUT/"results/clearance.json",stat)
        table(OUT/"results/clearance.csv",rows)
    print(stat)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Do not use -O")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites",nargs="*")
    args=parser.parse_args()
    all_suites(args.suites or list(SETS)+["legacy"])
