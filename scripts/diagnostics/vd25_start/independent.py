"""Causal checks on the real inference inputs of these offline episodes."""
import argparse
from collections import defaultdict
import numpy as np
import torch
from study import BASE,OUT,TRIALS,POLICY,EXPECTED,digest,read,save,table,jobs,folder,other
from policy import LEGS,ARM
from sweep import finished


def base_path(j):
    p=folder(j)
    if not p.is_dir():
        assert j[0]=="trim2"
        p=folder(j,BASE)
    return p


def compare(a,b,kinds):
    for k in kinds:
        with np.load(a/(k+".npz")) as x,np.load(b/(k+".npz")) as y:
            assert set(x.files)==set(y.files)
            for key in x.files:
                np.testing.assert_array_equal(x[key],y[key],err_msg=f"{a.name} vs {b.name} {k} {key}")


def blocked():
    control=list(jobs("bend4","rim"))
    packet={}
    tr=[]
    for j in control+list(jobs("bend4","hard")):
        if j[5] in ("noisy","interrupted"):
            continue
        a=folder(j)
        b=base_path(other(j,"trim2"))
        assert finished(j)
        with np.load(a/"velocity.npz") as v:
            ticks=len(v["time"])
            assert np.all(v["input"][:,77:]==0.)
        compare(a,b,("contacts","velocity","feet","velocity_gt"))
        if j[2] not in packet:
            packet[j[2]]=a
        else:
            compare(a,packet[j[2]],("contacts","velocity","feet","velocity_gt"))
        tr.append(dict(mode=j[5],index=j[2],seed=read(a/"summary.json")["case"]["seed"],
                       calls=ticks,identical_to_baseline=True,identical_to_missing=True))
    assert len(tr)==80
    table(OUT/"results"/"fallback.csv",tr)
    return dict(n=len(tr),ticks=sum(r["calls"] for r in tr))


def guard():
    # In the affected scenario verify all the data to the instant of the stop.
    nominal=next(j for j in jobs("bend4","fresh") if j[1:3]==("med_left",0))
    older=other(nominal,"trim2")
    x=folder(nominal)
    compare(x,base_path(older),("contacts","velocity","feet","velocity_gt"))
    refs=list(jobs("bend4","legdelay"))
    matched=0
    for i in range(10):
        f=folder(next(j for j in jobs("bend4","fresh") if j[1:3]==("med_left",i)))
        base=read(f/"settings.json")
        replicate=next(j for j in refs if j[2]==i and
                      f'lag{base["delay_ms"]:02d}' in j[4])
        compare(f,folder(replicate),("contacts","velocity","feet","velocity_gt"))
        matched+=1
        for j in (x for x in refs if x[2]==i):
            p=folder(j)
            assert finished(j)
            settings=read(p/"settings.json")
            assert dict(settings,delay_ms=base["delay_ms"])==base
            assert read(p/"scene.json")==read(f/"scene.json")
            assert digest(p/"ground.npy")==digest(f/"ground.npy")
    lag=folder(refs[0])
    values=read(lag/"guard.json")
    events=[s for s in values if s["triggered"]]
    assert len(events)==1
    event=events[0]
    assert event["reason"]=="target_jump" and event["axis"]=="RL_calf_joint"
    assert abs(event["request_rad"])>.66 and abs(event["actual_rad"])<=.130001
    # For a paired zero-delay episode and the triggering episode, confirm
    # the 12 previous leg actions are the actually submitted targets.
    rows=[]
    for j in (refs[0],refs[10]):
        p=folder(j)
        with np.load(p/"velocity.npz") as data, np.load(p/"feet.npz") as logs:
            u=data["input"]
            cmd=logs["cmd"]
            n=min(len(u)-1,len(cmd))
            q0=np.array([.1,-.1,.1,-.1,.8,.8,1.,1.,-1.5,-1.5,-1.5,-1.5])
            np.testing.assert_allclose(u[1:n+1,52:70][:,LEGS]*.25+q0,
                                       cmd[:n,LEGS],atol=1.e-6,rtol=0.)
        r=read(p/"guard.json")
        for z in r:
            if z["braking"]:continue
            rows.append(dict(delay_ms=read(p/"settings.json")["delay_ms"],
                         elapsed=round(z["t"]-r[0]["t"],5),axis=z["axis"],requested=z["request_rad"],
                         applied=z["actual_rad"],limit=z["limit_rad"],event=z["reason"]))
    table(OUT/"results"/"request_96330.csv",rows)
    return dict(replicates=matched,same_before_trip=True,seed=96330,
                trigger=dict(event,elapsed=round(event["t"]-values[0]["t"],5)))


def independence():
    # Intervene on *inputs*, not rendered ground truth, with common recurrent
    # states. This tests computational isolation for a single inference; it
    # cannot rule out a mechanical effect on the body over multiple steps.
    assert digest(POLICY/"policy.pt")==EXPECTED
    model=torch.jit.load(str(POLICY/"policy.pt"),map_location="cpu").eval()
    torch.set_num_threads(1)
    modelinfo=read(POLICY/"model.json")
    assert modelinfo["simulation_only"] and not modelinfo["live_entry_available"]
    count=changed=0
    rng=np.random.default_rng(350293)
    with torch.inference_mode(),torch.jit.optimized_execution(False):
        for j in jobs("bend4","primary"):
            with np.load(folder(j)/"velocity.npz") as v:
                u=torch.from_numpy(v["input"][::10].copy())
            # Do not claim sampled states are the continuous inference trace.
            # Use non-zero random *common* history to expose hidden coupling.
            h=torch.tensor(rng.normal(0.,.03,size=(len(u),modelinfo["state_dim"])),dtype=u.dtype)
            raw=model(u,h)[0]
            for name in ("pose","aux","both","masked"):
                q=u.clone()
                if name in ("pose","both"):
                    q[:,3:10]=torch.flip(q[:,3:10],(0,))
                if name in ("aux","both"):
                    q[:,77]=1.-q[:,77]
                    q[:,78]=torch.clamp(.16-q[:,78],-.32,.32)
                if name=="masked":
                    for k in (16,34,52):
                        idx=[k+t for t in (8,16,17)]
                        q[:,idx]=torch.roll(q[:,idx],3,0)+.01
                alt=model(q,h)[0]
                assert torch.isfinite(alt).all()
                assert torch.equal(raw[:,:,LEGS],alt[:,:,LEGS]),name
                count+=len(u)
                changed+=int(((raw[:,:,ARM]-alt[:,:,ARM]).abs().amax((1,2))>1.e-6).sum())
    assert changed>0
    return dict(observations=count//4,comparisons=count,leg_differences=0,arm_responses=changed)


def front():
    result=[]
    for j in jobs("bend4","front"):
        p=folder(j)
        s=read(p/"summary.json")
        obs=read(p/"disturbance.json")
        ref=read(folder(next(a for a in jobs("bend4","primary") if a[2]==j[2] and a[-1]==2))/"inputs.json")
        name=j[4][7:-6]
        changed=[r for r in obs if r["changed"]]
        assert changed and not s["all_contacts"] and s["final_mode"]=="prone_hold"
        for r in obs[:47]:
            assert r["seq"]==ref[r["seq"]-1]["sequence"]
            np.testing.assert_array_equal(r["uv"],ref[r["seq"]-1]["uv"])
        if name in ("brief","near_blank","blank"):
            assert all(not r["valid"] and r["added"]==0 for r in changed)
            assert s["stop_reason"]!="X"
        # Compare at two observed rows, with no extrapolation beyond either
        # detected line. Same sequence is not the same pose after feedback.
        errors=[]
        for r in changed:
            z=ref[r["seq"]-1]
            if not r["valid"] or not z["valid"]:continue
            def compare_rows(v):
                x,y=np.array(v["uv"]).T
                if y[0]>y[-1]:x,y=x[::-1],y[::-1]
                if y[0]>300 or y[-1]<340 or (np.diff(y)<=0).any():return None
                return np.interp([300,340],y,x)
            a,b=compare_rows(z),compare_rows(r)
            if a is not None and b is not None:
                errors.append(np.abs(a-b))
        result.append(dict(seed=s["case"]["seed"],mode=name,changed=len(changed),
            accepted=sum(bool(r["valid"]) for r in changed),compared=len(errors),
            max_near_difference_px=float(np.max(np.array(errors)[:,1])) if errors else None,
            max_far_difference_px=float(np.max(np.array(errors)[:,0])) if errors else None,
            stop_s=s["stop_s"],reason=s["stop_reason"]))
    table(OUT/"results"/"front_rows.csv",result)
    return result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Do not run with -O")
    report=dict(fallback=blocked(),guard=guard(),front=front(),branches=independence())
    save(OUT/"results"/"independent.json",report)
    print(report["fallback"],report["branches"],report["guard"])
