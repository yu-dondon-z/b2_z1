"""Score 100 Hz physics, every control tick and fresh auxiliary camera evidence."""
from functools import lru_cache
from contextlib import ExitStack
from unittest.mock import patch
from collections import Counter
import argparse

import numpy as np
from study import TRIALS, BASE, OUT, read, save, digest, table, jobs, folder, other
from sweep import finished
import measure


def replay(p, row, t, gap):
    from entry import EntryGate
    data = read(p / "rim.json")
    seen = {r["seq"]: r for r in data["records"]}
    used = data["used"]
    assert len(seen) == len(data["records"])
    gate = EntryGate(fast=row["variant"] != "short")
    with np.load(p / "velocity.npz") as a:
        x, report, time, seq = a["input"], a["speed"], a["time"], a["seq"]
    assert x.shape == (len(used), 79) and report.shape == (len(x), 28)
    assert len(x) == row["calls"] and np.isfinite(x).all() and np.isfinite(report).all()
    assert (report[report[:, 15] <= .5, 16:27] == 0).all()
    starts = used[0]["t"]
    np.testing.assert_allclose([a["t"]-starts for a in used], time, atol=1e-7)
    np.testing.assert_array_equal([a["seq"] for a in used], seq)
    np.testing.assert_allclose([a["dt"] for a in used], x[:, 75], atol=1e-7)
    np.testing.assert_allclose([[a["gain"],a["trim"]] for a in used], x[:,77:], atol=1e-6)
    assert np.max(abs(x[:, 78])) <= .320001
    assert np.min(x[:,77]) >= 0 and np.max(x[:,77]) <= 1.0
    applied = set()
    partial = set()
    for tick, u in enumerate(used):
        k = u["seq"]
        old = gate.gain
        if u["accepted"]:
            r = seen[k]
            assert x[tick,76] == 1.0
            assert abs(r["t"] - u["capture"]) < 1e-6 and 0 <= u["t"] - r["t"] <= .8
            if gate.last is None or k != gate.last["seq"]:
                gate.sample(r)
                applied.add(k)
        else:
            gate.lost()
        rate = gate.advance(u["dt"])
        assert abs(rate - u["gain"]) < 1e-9 and abs(gate.target - u["target"]) < 1e-9
        assert abs(gate.trim - u["trim"]) < 1e-9 and abs(gate.want - u["want"]) < 1e-9
        assert gate.accelerate == u["fast"] and len(gate.recent) == u["evidence"]
        assert rate - old <= (2.1 if u["fast"] else 1.05)*u["dt"] + 1e-8
        if u["target"] > 0 or u["want"] != 0:
            n = u["evidence"]
            assert 3 <= n <= 6 and u["accepted"]
            seqs = [seen[j] for j in range(k-n+1,k+1)]
            assert len({a["generation"] for a in seqs}) == 1
            assert all(a["valid"] and not a["reject"] and 22 <= a["rim_mm"] <= 125 for a in seqs)
            assert np.ptp([a["bias_mm"] for a in seqs]) <= 7.
            assert all(.12 <= y["t"] - z["t"] <= .46 for z,y in zip(seqs,seqs[1:]))
            if u["want"]:
                assert n == 6 and not any(a.get("method") == "anchored" for a in seqs)
            if u["target"] > 0:
                w = [a["width_mm"] for a in seqs if a.get("width_mm") is not None]
                assert len(w) >= (1 if n == 3 else 2)
                assert -.50 <= np.median(w) <= .89 and np.max(np.abs(w)) <= 1.18
                assert u["bias"] > -22. and seqs[-1]["rim_mm"] >= 26
                if n < 6:
                    assert u["target"] <= ((.72,.93,1.) if u["fast"] else (.34,.58,.80))[n-3]
                anchored = [a for a in seqs if a.get("method") == "anchored"]
                if anchored:
                    assert sum(a.get("method") == "full" for a in seqs[-3:]) >= 2
                    partial.update(a["seq"] for a in anchored)
    active = (x[:,77] > .01) | (abs(x[:,78]) > .01)
    front = [a for a in seen.values() if 0 <= a["t"] - starts <= row["stop_time"]]
    valid = [a for a in front if not a["reject"]]
    err = [a["rim_mm"]-np.interp(a["t"]-starts,t,gap) for a in valid]
    row.update(
        first_s=float(time[active][0]) if active.any() else None,
        active_pct=float(100*active.mean()),
        fast_ticks=sum(r["fast"] for r in used), partial_support=len(partial),
        valid_observations=len(valid), applied_frames=len(applied),
        partial_seen=sum(a.get("method")=="anchored" for a in valid),
        optical95=float(np.percentile(np.abs(err),95)) if err else None,
        peak_optical=float(np.max(abs(np.asarray(err)))) if err else None,
        gain_peak=float(x[:,77].max()), trim_down=float(x[:,78].max()), trim_up=float(x[:,78].min()))


def short_window(p):
    """Keep even a few samples before a stop in the pooled denominator.

    The old speed summary omits windows under 20 ticks. These episodes
    cannot count as completed, and never contribute to completed medians.
    """
    s = read(p/"summary.json")
    t,v,_,c = measure.trajectory(p)
    use = (t>=2.4)&(t<min(s["case"]["stop_s"],s["stop_s"])-.01)
    assert 0 < use.sum() <= 21 and s["stop_reason"]!="X"
    x,y=c["tip"][use,:2].T
    road=p/"ground.npy"
    if not road.exists():
        road=measure.m.OUT/"arm_observation/closed/plus"/p.name/"ground.npy"
    ok=abs(1000.*c["gap"][use]-45)<=10
    pair=ok&(abs(v[use]-.2)<=.05)&(abs(y-np.interp(x,*np.load(road).T))<=.02)
    return dict(tcp_samples=int(use.sum()),height_45_10_pct=float(ok.mean()*100),
                simultaneous_pct=float(pair.mean()*100),short_window=True)


def score(job):
    tag, scene, i, off, group, mode, roads = job
    baseline = tag == "trim2"
    # Use a local paired re-run in preference to the physical archive.
    base = BASE if baseline and not folder(job).exists() else TRIALS
    p = folder(job, base)
    if base == BASE:
        assert measure.complete(job), p
    else:
        assert finished(job), p
    if mode.startswith("fault_"):
        r = read(p / "registration.json")
        a = dict(variant=tag, model=scene, mode=mode, calls=r["calls"], file=str(p.relative_to(base)))
        if (p / "summary.json").exists():
            s = read(p / "summary.json")
            a.update(stop=s["stop_s"], reason=s["stop_reason"], end=s["final_mode"],
                     guarded=0 < s["stop_s"] < 6 and s["stop_reason"] != "X" and s["stop_completed"]
                     and s["final_mode"] == "prone_hold" and not s["all_contacts"])
        else:
            a.update(reason=r["frames"][-1]["reason"], end="rejected",
                     guarded=not r["calls"] and all(x["state"] != "frozen" for x in r["frames"]))
        return a
    with patch.object(measure.m, "WORK", base), patch.object(measure.evidence, "peak_low", measure.peak_low):
        row = measure.m.closed(p, group)
    row.update(source=base.name, mode=mode, routes=roads, actor_hash=read(p/"experiment.json")["actor"])
    assert row["variant"] == tag
    with ExitStack() as stack:
        if group.startswith("reserved_fresh_"):
            import reserved
            from validation import fresh
            stack.enter_context(patch.object(reserved,"specification",fresh))
        if group.startswith("reserved_lag"):
            import reserved,delay_probe
            from functools import partial
            stack.enter_context(patch.object(reserved,"specification",partial(delay_probe.spec,group)))
        stack.enter_context(patch.object(measure,"verify_gate",measure.verify_gate if baseline else replay))
        if row["stop_time"]<2.61:
            # Avoid changing any other metric or the original speed function.
            stack.enter_context(patch.object(measure,"speed_metrics",short_window))
        measure.motion(p, row)
    if group.startswith("attack_"):
        sequence=read(p/"disturbance.json")
        active=[r for r in sequence if r["changed"]]
        assert active, (job,len(sequence))
        row.update(attack=group[7:-(len(tag)+1)],changed=len(active),
                   accepted_changed=sum(a["valid"] for a in active),
                   extension_changed=sum(a["added"]>0 for a in active))
    if group.startswith("reserved_lag"):
        import delay_probe
        delay_probe.verify(p,row)
    row["pass80"] = row["done"] and row["height_45_10_pct"] >= 80
    row["early_min"] = None
    with np.load(p/"contacts.npz") as c:
        t = c["t"]
        z = c["gap"] * 1e3
        start = (t>=2.4) & (t<min(row["stop_time"]-.01,8))
        if start.any():
            row["early_min"] = float(z[start].min())
        row["early_stdev"] = float(z[start].std())
        row["settle"] = next((float(t[k]) for k in np.flatnonzero(start)
                              if k+100<=len(t) and (abs(z[k:k+100]-45)<=10).mean()>=.8),None)
    row["subset"] = ("new" if roads==1 else "start" if roads==2 else
                     "offset_%+d" % off if off else scene)
    return row


def summary(rows):
    def median(k):
        v=[r[k] for r in done if r.get(k) is not None]
        return round(float(np.median(v)),4) if v else None
    done = [r for r in rows if r["done"]]
    result = dict(n=len(rows), done=len(done), pass80=sum(bool(r["pass80"]) for r in rows),
                  contact=sum(bool(r["contact"]) for r in rows), rapid=sum(bool(r["rapid"]) for r in rows),
                  minimum=round(min(r["gap_min"] for r in rows),4),
                  hits=sum(r["height_hits"] for r in rows), frames=sum(r["tcp_samples"] for r in rows),
                  partial=sum(bool(r.get("partial_support")) for r in rows),
                  fast=sum(bool(r.get("fast_ticks")) for r in rows))
    result.update({k:median(k) for k in ("height_45_10_pct first8_pct steady_height_pct simultaneous_pct "
        "steady_std p95_mm body_p95_mm tcp_mean slip_mm_per_m brake_pitch_pp active_pct first_s "
        "peak_request_rad long_low early_stdev optical95").split()})
    return result


def compare(tag, suite):
    jobs1 = list(jobs(tag,suite))
    if suite=="legdelay":
        rows=[score(j) for j in jobs1]
        path=OUT/"results"/(tag+"_"+suite)
        save(path.with_suffix(".json"),rows)
        table(path.with_suffix(".csv"),rows)
        for i in range(0,19,2):
            print(i,summary([r for r in rows if r["leg_ms"]==i]))
        return rows
    groups = []
    for label in ("trim2", tag):
        r = [score(other(j, label)) for j in jobs1]
        groups.append(r)
    rows = []
    for a,b in zip(*groups):
        if suite == "faults":
            assert a["mode"] == b["mode"]
        else:
            for key in ("seed","model","case","yaw_deg","offset_m","mass","leg_ms","arm_ms","horizon",
                        "road_key","actor_hash","mode"):
                assert a[key]==b[key],(key,a[key],b[key])
        rows.extend([a,b])
    path = OUT / "results" / (tag+"_"+suite)
    save(path.with_suffix(".json"), rows)
    table(path.with_suffix(".csv"), rows)
    for label,gr in zip(("trim2",tag),groups):
        if suite=="faults":
            print(label,suite,"protected",sum(x["guarded"] for x in gr),"/",len(gr))
        else:
            print(label,suite,summary(gr))
    return groups


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("suites",nargs="+")
    args=parser.parse_args()
    for mode in args.suites:
        compare(args.tag,mode)
