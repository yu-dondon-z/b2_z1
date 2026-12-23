"""Vary the leg-command transport delay only. Record the guard before and after clipping."""
from contextlib import contextmanager
from unittest.mock import patch
from functools import partial
import numpy as np
from study import read, save, folder
from validation import fresh


def delay_jobs(tag):
    for ms in (18,0,8,14,16,2,4,6,10,12):
        for i in range(10):
            yield tag,"med_left",i,0,f"reserved_lag{ms:02d}_"+tag,"normal",0


def spec(group, label, index):
    ms = int(group.split("_")[1][3:])
    assert label=="med_left" and ms in range(0,19,2)
    return dict(fresh(label,index),delay_ms=ms)


@contextmanager
def observe(job):
    from vd24_step_guard import Supervisor
    from control import LEGS, JOINTS
    base=Supervisor.apply
    checks=[]
    def observe_guard(owner, now, prior, requested, braking, **kwargs):
        diff=np.asarray(requested)-np.asarray(prior)
        k=int(np.argmax(abs(diff)))
        result=base(owner,now,prior,requested,braking,**kwargs)
        assert abs(owner.innovation-abs(diff[k]))<1.e-9
        assert abs(owner.cfg.hard_innovation-.66)<1.e-9
        checks.append(dict(t=float(now),braking=bool(braking),axis=JOINTS[LEGS[k]],
                         request_rad=float(diff[k]),actual_rad=float(result[k]-prior[k]),
                         limit_rad=float(owner.bound),peak_speed=float(owner.speed),
                         reason=owner.reason,triggered=owner.tripped==now))
        return result
    with patch.object(Supervisor,"apply",observe_guard):
        yield
    assert checks
    p=folder(job)
    s=read(p/"summary.json")
    assert s["case"]["delay_ms"]==spec(job[4],job[1],job[2])["delay_ms"]
    save(p/"guard.json",checks)


def verify(p,row):
    checks=read(p/"guard.json")
    assert all(abs(r["actual_rad"])<=r["limit_rad"]+1.e-8 for r in checks)
    trig=next((r for r in checks if r["triggered"]),None)
    peak=max((r for r in checks if not r["braking"]),key=lambda r:abs(r["request_rad"]))
    assert (trig["reason"] if trig is not None else None)==row["trip"]
    if row["trip"]=="target_jump":
        assert abs(trig["request_rad"])>=.66
        assert abs(trig["actual_rad"])<=.130001
    assert abs(checks[0]["t"]-checks[-1]["t"])>row["stop_time"]
    row.update(request_peak=abs(peak["request_rad"]),request_axis=peak["axis"],
               peak_s=peak["t"]-checks[0]["t"],request_signed=peak["request_rad"],
               applied_signed=peak["actual_rad"],limit_signed=peak["limit_rad"],
               request_trip=trig["request_rad"] if trig else None,
               trigger_axis=trig["axis"] if trig else None)
