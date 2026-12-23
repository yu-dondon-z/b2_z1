"""Passive R5R clock sensitivity. Estimates consistency, never an SDK time correction."""
import json
import numpy as np
import cv2
from rigid_audit import archives, assess, pose, project, Extended, percentile
from study import BASE, OUT, read, save, table

IDS = [8, 13, 14, 15, 16, 17]


def controls():
    path = BASE.parent/"vd24_board/r5r/live_gemec5ff_full/control.jsonl"
    rows = []
    for raw in path.read_bytes().splitlines():
        try:
            x = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            break
        if x.get("z1_receipt") is not None and x.get("q") and x.get("z1_connected"):
            rows.append((x["z1_receipt"],x["q"]))
    ts, q = np.array([t for t,_ in rows]), np.array([a for _,a in rows])[:, IDS]
    assert np.isfinite(q).all()
    ts, indices = np.unique(ts, return_index=True)
    return ts, q[indices]


def frames():
    ts, q = controls()
    reader = Extended()
    output = []
    for name,m,plane,im,z,_ in archives():
        if name!="R5R":
            continue
        assert m["arm_joint_names"] == ["joint%d"%i for i in range(1,7)]
        result,view = assess(reader,m,plane,im,z,False)
        h = m["capture_timestamp"]
        k = np.argmin(abs(ts - m["arm_encoder_timestamp"]))
        row = dict(seq=m["sequence"],time=h,device=m["device_timestamp_ms"]*.001,
                   host_arm_ms=1000*(m["arm_encoder_timestamp"]-h),
                   sample_ms=1000*(ts[k]-m["arm_encoder_timestamp"]),
                   joint_delta=float(np.max(abs(q[k]-m["arm_joint_positions_rad"]))),
                   encoder=m["arm_joint_positions_rad"],valid=result["valid"])
        if result["valid"]:
            row.update(tip=view["origin"]+view["rotation"]@view["center"],
                       axis=view["rotation"]@view["shaft"],base=view)
        output.append(row)
    return output


def scan(items):
    """Use the first half to fit the offset. Compare the second half without refitting."""
    ts, q = controls()
    h = np.array([x["time"] for x in items])
    device = np.array([x["device"] for x in items])
    assert np.all(np.diff(device)>0) and np.all(np.diff(h)>0)
    anchored = device + np.median((h-device)[:len(items)//2])
    records = []
    lookup = {}
    for basis in ("metadata","host","device"):
        for shift in ([0] if basis=="metadata" else range(-400,201,5)):
            trial = []
            for i,row in enumerate(items):
                if not row["valid"]:
                    continue
                if basis=="metadata":
                    r = row["encoder"]
                else:
                    stamp = (h if basis=="host" else anchored)[i] + shift*.001
                    k = np.searchsorted(ts, stamp)
                    if k<=0 or k>=len(ts) or ts[k]-ts[k-1]>.050:
                        raise ValueError("Missing synchronized Z1 samples")
                    r = q[k-1] + (stamp-ts[k-1])/(ts[k]-ts[k-1])*(q[k]-q[k-1])
                p,R = pose(r)
                v = dict(row["base"],rotation=R,origin=p,center=R.T @ (row["tip"]-p),
                         shaft=R.T @ row["axis"])
                trial.append((i, row["seq"], v))
            fit = [x for i,_,x in trial if i<len(items)//2]
            center = np.median([f["center"] for f in fit],axis=0)
            axis = np.median([f["shaft"] for f in fit],axis=0)
            axis /= np.linalg.norm(axis)
            state = dict(basis=basis, shift=shift)
            checks = []
            for i,seq,v in trial:
                checks.append(dict(split="fit" if i<len(items)//2 else "later",seq=seq,
                                   **project(v,center,axis)))
            for group in ("fit","later"):
                group_rows=[y for y in checks if y["split"]==group]
                values=[w["flange_drift"] for w in group_rows]
                state.update({group+"_mm":percentile(values),group+"_95":percentile(values,95),
                              group+"_mean":round(float(np.mean(values)),6),group+"_n":len(values),
                              group+"_arc":percentile([x["predicted_arc90"] for x in group_rows
                                                        if "predicted_arc90" in x])})
            lookup[basis,shift]=checks
            records.append(state)
    chosen=[records[0]] + [min((r for r in records if r['basis']==b),key=lambda r:r['fit_mean'])
                           for b in ("host","device")]
    selected = [dict(row, basis=k["basis"],shift=k["shift"])
                for k in chosen for row in lookup[k["basis"],k["shift"]]]
    return records,selected,dict(
        frames=len(items),matched=sum(x["valid"] for x in items),chosen=chosen,
        ts_note="Host reception and Z1 reply, neither is an independently measured exposure time.",
        host_to_z1_ms95=percentile(np.abs([x["host_arm_ms"] for x in items]),95),
        nearest_sample_ms95=percentile(np.abs([x["sample_ms"] for x in items]),95),
        joint_abs95_rad=percentile(np.abs([x["joint_delta"] for x in items]),95),
        host_device_jitter95_ms=percentile(np.abs(h-anchored)*1000,95))


if __name__=="__main__":
    cv2.setNumThreads(1)
    records,selected,summary=scan(frames())
    table(OUT/"results/time_shift.csv",records)
    table(OUT/"results/time_checks.csv",selected)
    save(OUT/"results/time_alignment.json",summary)
    print(summary)
