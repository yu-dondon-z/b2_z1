"""Passive geometry test. No actor, transport, simulation labels in the estimator or control outputs."""
from collections import defaultdict, Counter
from unittest.mock import patch
import json
import cv2
import numpy as np
import torch

from study import BASE, OUT, save, table, read
from paths import BASE as SPLIT
from assist import reject
from arc import EarlySensor
from outline import Extended
from sleeve import contour, RADIUS
from rim_sensor import paper
from local_mask import correct
from entry import EntryGate
from stabilized import Settled
from check_rim import observed
import sleeve


def pose(angles):
    """Analytic Z1 final link pose using the same chain as Velocity.arm_kinematics."""
    a1, a2, q3, q4, a5, a6 = angles
    a3, a4 = a2 + q3, a2 + q3 + q4
    c, s = np.cos, np.sin
    x1 = np.array([-c(a1), -s(a1), 0.])
    y1 = np.array([s(a1), -c(a1), 0.])
    z1 = np.array([0., 0., 1.])
    x2 = x1 * c(a2) - z1 * s(a2)
    x3, z3 = x1 * c(a3) - z1 * s(a3), x1 * s(a3) + z1 * c(a3)
    x4, z4 = x1 * c(a4) - z1 * s(a4), x1 * s(a4) + z1 * c(a4)
    x5, y5 = x4 * c(a5) + y1 * s(a5), y1 * c(a5) - x4 * s(a5)
    y6, z6 = y5 * c(a6) + z4 * s(a6), z4 * c(a6) - y5 * s(a6)
    origin = .1935*z1 - .35*x2 + .218*x3 + .057*z3 + .070*x4 + .0492*x5
    return origin, np.stack([x5, y6, z6], axis=1)


def assess(reader, meta, plane, image, z, local):
    """Record the fitted end in the last joint frame. No fit is promoted to a command."""
    q = np.asarray(meta["arm_joint_positions_rad"])
    origin, rot = pose(q)
    axis = []
    original = sleeve.fit_cylinder

    def track(points, prior):
        v = original(points, prior)
        axis.append(v[1].copy())
        return v

    with patch.object(sleeve, "fit_cylinder", track):
        result = observed(reader, meta, plane, image, z)
    result.update(t=meta["capture_timestamp"], generation=meta["capture_generation"])
    result["reject"] = reject(result)
    view = dict(origin=origin, rotation=rot, camera=np.asarray(meta["T_base_camera"]),
                intrinsic=np.asarray(meta["intrinsic_matrix"]), plane=np.asarray(plane))
    try:
        view["mask"] = paper(correct(image)[0] if local else image)[0]
    except ValueError:
        pass
    if result["valid"]:
        tip, prior = reader.pose(meta)
        np.testing.assert_allclose(tip, origin + rot @ [.774,.025,-.262], atol=3e-8)
        end = tip + .001*np.asarray(result["vector_mm"])
        direction = view["camera"][:3,:3] @ axis[-1] if axis else prior
        view.update(center=rot.T @ (end-origin), shaft=rot.T @ direction)
    return result, view


def project(view, center, axis):
    """Predict the end at a later pose without its depth fit."""
    R = view["rotation"]
    H = view["camera"]
    plane = view["plane"]
    p = view["origin"] + R @ center
    d = R @ axis
    h = (plane[:3] @ p + plane[3] - RADIUS*np.sqrt(max(0.,1.-(plane[:3] @ d)**2)))*1e3
    result = dict(projected_mm=float(h))
    if "mask" in view:
        try:
            v = contour(view["intrinsic"], H[:3,:3].T @ (p-H[:3,3]), H[:3,:3].T @ d, view["mask"])
            result["predicted_arc90"] = float(v[0])
        except ValueError:
            pass
    if "center" in view:
        result["flange_drift"] = float(np.linalg.norm(view["center"]-center)*1e3)
    return result


def simulation():
    lookup = {(r["scene"],r["seq"]):r["true_mm"] for r in read(BASE/"observation.json")["checks"]}
    for name in ("end", "longer", "recent", "shorter"):
        for p in sorted((SPLIT/"probes"/name/"0").glob("*.npz")):
            with np.load(p) as packet:
                a = json.loads(str(packet["meta"]))
                m = a["meta"]
                yield name, m, a["plane"], packet["image"], packet["z"], lookup[name,m["sequence"]]


def archives():
    from sensitivity import captures
    for r,m,g,im,z in captures():
        yield r["release"],m,g,im,z,None


def percentile(values, q=50):
    return round(float(np.percentile(values,q)),4) if len(values) else None


def audit(samples, source):
    out, summary = [], []
    groups = defaultdict(list)
    for name, meta, plane, im, z, truth in samples:
        groups[name].append((meta, plane, im, z, truth))
    for name, captures in groups.items():
        for tag,sensor,ctrl in [("trim2",Extended(),Settled()), ("start2",EarlySensor(),EntryGate()),
                                ("start3",EarlySensor(True),EntryGate())]:
            train_count = len(captures)//2
            fit, frozen, rows = [], None, []
            for i,(meta, plane, im, z, truth) in enumerate(captures):
                if i == train_count and len(fit) >= 6:
                    center, axis = (np.median(x,axis=0) for x in zip(*fit))
                    frozen = center, axis / np.linalg.norm(axis)
                r,view = assess(sensor,meta,plane,im,z,tag=="start3")
                ctrl.sample(r)
                full = r.get("method","full") == "full" and r["valid"]
                if i<train_count and full:
                    # Include even rejected geometric fits for *diagnostics* only.
                    fit.append((view["center"],view["shaft"]))
                row = dict(source=source,group=name,tag=tag,seq=r["seq"],time=r["t"],
                           split="fit" if i<train_count else "later",valid=r["valid"],
                           full=full,eligible=not r["reject"],reason=r["reject"],
                           active=ctrl.target>0 or ctrl.want!=0,independent_mm=truth)
                if r["valid"]:
                    for key in ("rim_mm","bias_mm","arc90","fraction","pixel","fit_mm","width_mm"):
                        row[key] = r.get(key)
                    if truth is not None:
                        row["image_error"]=float(abs(r["rim_mm"]-truth))
                if frozen is not None:
                    row.update(project(view,*frozen))
                    if truth is not None:
                        row["projection_error"]=float(abs(truth-row["projected_mm"]))
                rows.append(row)
            later = rows[train_count:]
            def p(data,key,n=50):
                return percentile([r[key] for r in data if r.get(key) is not None],n)
            summary.append(dict(
                source=source,group=name,tag=tag,n=len(rows),raw=sum(r["valid"] for r in rows),
                eligible=sum(r["eligible"] for r in rows), active=sum(r["active"] for r in rows),
                train_fits=len(fit),later=len(later), later_mask=sum("predicted_arc90" in r for r in later),
                later_center_n=sum("flange_drift" in r for r in later), arc90=p(later,"predicted_arc90"),
                center_mm=p(later,"flange_drift"),center95_mm=p(later,"flange_drift",95),
                later_projection_error95=p(later,"projection_error",95),image95=p(rows,"image_error",95),
                reasons=dict(Counter(r["reason"] for r in rows if r["reason"]))))
            out.extend(rows)
    return summary,out


if __name__ == "__main__":
    import sys
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    for name,fn in (("simulation",simulation),("field",archives)):
        if name=="field" and "--field" not in sys.argv:
            continue
        summary,rows = audit(fn(), name)
        d = OUT/"results"
        table(d/(name+"_geometry.csv"),summary)
        table(d/(name+"_passive.csv"),rows)
        save(d/(name+"_geometry.json"),summary)
        for r in summary:
            print(r["group"],r["tag"],*[r[k] for k in ("n","raw","eligible","active","train_fits",
                  "center_mm","center95_mm","arc90","later_projection_error95","image95")])
