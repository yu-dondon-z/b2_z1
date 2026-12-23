"""Generate the offline Chinese comparison from paired scores and independently checked counts."""
import csv
from collections import Counter
from pathlib import Path
import json
from statistics import median
import numpy as np
from study import OUT,TRIALS,HERE,read,save,digest,table
from export_samples import SETS,KEYS
from evaluate import summary

TAG="bend4"
OLD="trim2"
GROUPS={
 "primary":"主测试","geometry":"安装位置变化","reserved":"载荷与安装组合","fresh":"新增左右弯",
 "heldout":"机械臂指令延迟","duration":"60 秒长测","legdelay":"腿部指令延迟",
 "front":"前摄遮挡与岔线","rim":"高度深度异常","hard":"深度与配准干扰",
 "bias":"低位安装与测距偏差","edges":"高低位与深度干扰","transfer":"纸套深度空洞与模糊"
}
NAMES={
 "end":"常规安装","longer":"偏低安装","recent":"近期安装","shorter":"高位盲区","heavier":"负载加重",
 "lighter":"负载减轻","offset_-90":"初始偏移 −90 mm","offset_+90":"初始偏移 +90 mm",
 "start":"急弯大偏移","new":"另一组起点","shift_down":"下移","mid_down":"轻度偏低","mid_up":"轻度偏高",
 "upper_field":"偏高组合","center_field":"中位组合","lower_field":"偏低组合",
 "low_left":"缓左弯","low_right":"缓右弯","med_left":"中左弯","med_right":"中右弯",
 "tight_left":"急左弯","tight_right":"急右弯","blank":"持续全遮挡","near_blank":"近处遮挡",
 "brief":"单帧空白","adjacent":"平行线","branch":"岔线","missing":"无深度","noisy":"深度噪声",
 "stale":"时间戳过期","interrupted":"中断 13 帧","near":"偏近 20 mm","far":"偏远 20 mm",
 "holes":"60% 空洞","shift":"横移 16 px","cut":"遮去下缘","old_encoder":"编码器滞后",
 "minus10":"偏近 10 mm","plus10":"偏远 10 mm","pattern":"实测空洞形状","permuted":"等量随机空洞",
 "defocus":"边缘模糊","combined":"空洞与模糊"
}
FAULTS=["静态缺帧","静态移动","手臂未稳","静态过期","验证帧深度异常","运动中缺帧","配准错位","相机重置"]


def category(s,r):
    if s=="primary": return NAMES[r["subset"]]
    if s in ("reserved","geometry","fresh"): return NAMES[r["model"]]
    if s=="front": return NAMES[r["attack"]]
    if s in ("heldout","legdelay"): return str(r["arm_ms" if s=="heldout" else "leg_ms"])+" ms"
    if s=="duration":return {"left":"左弯","right":"右弯","straight":"直行"}[r["road"]]
    prefix=NAMES[r["model"]]+" · " if s in ("edges","bias") else ""
    return prefix+NAMES[r["mode"]]


def why(r):
    if r["done"]:return "定时停车"
    if r["trip"]=="target_jump":return "腿部目标跳变"
    if r["trip"]:return "步态保护 "+str(r["trip"])
    if r["contact"]:return "管体触地"
    if "'front': {'valid': False" in r["reason"]:return "前摄未通过"
    if "'rear': {'valid': False" in r["reason"]:return "后摄未通过"
    return "提前停车"


def short(r):
    return dict(seed=r["seed"],id=r["id"],case=r["case"],condition=r["condition"],
         reason=why(r),done=r["done"],pass80=r["pass80"],leg=r["leg_ms"],arm=r["arm_ms"],
         road=r["road"],mass=round(r["mass"],3),gap=round(r["gap_min"],3),n=r["tcp_samples"],
         h=round(r["height_45_10_pct"],4),p95=round(r["p95_mm"],4) if r["p95_mm"] is not None else None,
         t=round(r["stop_time"],3),sim=round(r["simultaneous_pct"],4),c=r["counts"],
         fast=r.get("fast_ticks",0)>0,ext=r["extended_valid"],s=r["short_returns"],
         peak=round(r.get("request_peak",r.get("peak_request_rad") or 0),4))


def assess(rows):
    if not rows: return None
    t=summary(rows)
    t.update(chain=sum(r["rapid_count"]>=2 for r in rows),
        extra=sum(r["extended_valid"]>0 for r in rows),
        ext_frames=sum(r["extended_valid"] for r in rows),
        interval=sum(r["short_returns"] for r in rows),
        all_sim=sum(r["joint_hits"] for r in rows),
        plan=sum(int(round(r["horizon"]*100))-241 for r in rows),
        active=sum(r["active_pct"]>0 for r in rows),
        count={k:sum(r["counts"][k] for r in rows) for k in KEYS},
        fwd=sum(r["forward_m"] for r in rows),good_fwd=sum(r["within_m"] for r in rows),
        pmax=max(r.get("request_peak",r.get("peak_request_rad") or 0) for r in rows),
        failures=dict(Counter(why(r) for r in rows if not r["done"])))
    t.update(pool=100.*t["hits"]/t["frames"],plan_pct=100.*t["hits"]/t["plan"],
        pool_sim=100.*t["all_sim"]/t["frames"],dist=100*t["good_fwd"]/t["fwd"] if t["fwd"] else None)
    return t


def pairs(data):
    shared=[(a,b) for a,b in zip(*data) if a["done"] and b["done"]]
    x=[b["height_45_10_pct"]-a["height_45_10_pct"] for a,b in shared]
    return dict(n=len(shared),better=sum(v>1.e-7 for v in x),worse=sum(v< -1.e-7 for v in x),
                same=sum(abs(v)<=1.e-7 for v in x),delta=median(x) if x else None,
                old_height=median(a["height_45_10_pct"] for a,b in shared) if x else None,
                new_height=median(b["height_45_10_pct"] for a,b in shared) if x else None,
                fixed=[a["seed"] for a,b in zip(*data) if not a["done"] and b["done"]],
                lost=[b["seed"] for a,b in zip(*data) if a["done"] and not b["done"]])


def group(suite,verified=None):
    label=TAG+"_"+suite
    rows=read(OUT/"results"/(label+".json"))
    audit=read(OUT/"samples"/(label+".json"))
    assert audit["sha256"]==digest(OUT/"samples"/(label+".csv.gz"))
    assert len(audit["trials"])==len(rows)
    for a,r in zip(audit["trials"],rows):
        assert a["file"]==r["file"]
        r.update(a,condition=category(suite,r))
    sets=[[r for r in rows if r["variant"]==tag] for tag in (OLD,TAG)]
    if suite!="legdelay":
        for a,b in zip(*sets):
            assert a["condition"]==b["condition"] and a["road_key"]==b["road_key"]
    labels=list(dict.fromkeys(r["condition"] for r in rows))
    if suite in ("legdelay","heldout"):
        labels.sort(key=lambda t:int(t.split()[0]))
    result=dict(name=GROUPS[suite],stats=list(map(assess,sets)),pairs=pairs(sets),
         categories=[dict(title=label0,stats=[assess([r for r in block if r["condition"]==label0])
                                       for block in sets]) for label0 in labels])
    if verified:
        for k,v in zip((OLD,TAG),result["stats"]):
            if not v:continue
            w=verified[label][k]
            for name in ("done","frames","pass80"):
                assert w[name]==v[name]
            assert w["counts"]==v["count"]
    return result,rows


def build(preview=False):
    checked=read(OUT/"recount.json") if not preview else None
    entry={}
    detail=[]
    trace={}
    comments=[]
    for suite in SETS:
        label=TAG+"_"+suite
        if preview and not (OUT/"samples"/(label+".json")).is_file(): continue
        v,rows=group(suite,checked)
        if suite=="primary":v["height_groups"]=height_breakdown(rows)
        entry[suite]=v
        trace[suite]=[short(r) for r in rows]
        for r in rows:
            if not r["done"] or r["short_returns"]:
                comments.append(dict(suite=suite,condition=r["condition"],variant=r["variant"],
                    seed=r["seed"],stop_s=r["stop_time"],reason=why(r),raw=r["reason"],
                    leg_ms=r["leg_ms"],short_returns=r["short_returns"],chain=r["rapid_count"],
                    record_id=r["id"]))
        for group0 in [dict(title="全部",stats=v["stats"]),*v["categories"]]:
            for key,item in zip((OLD,TAG),group0["stats"]):
                if item:
                    detail.append(dict(suite=suite,group=group0["title"],label=key,
                       **{k:a for k,a in item.items() if k!="count"}))
    save(OUT/"overview.json",entry)
    table(OUT/"conditions.csv",detail)
    table(OUT/"exceptions.csv",comments)
    page(entry,trace,checked)
    return entry


def series(s,rows):
    """Use the published 100 Hz samples even on a checkout without any campaign cache."""
    p=OUT/"samples"/(TAG+"_"+s+".csv.gz")
    a=np.loadtxt(p,delimiter=",",skiprows=1)
    edges=np.cumsum([0]+[r["n"] for r in rows])
    assert a.shape==(edges[-1],5)
    curves={}
    for r,start,stop in zip(rows,edges,edges[1:]):
        assert np.all(a[start:stop,0]==r["id"])
        stride=10 if s=="duration" else 5
        data=a[start:stop:stride,1:]
        curves[r["id"]]=np.rint(data*[1,10,10,1000]).astype(int).tolist()
    return curves


def height_breakdown(rows):
    """Classify the primary runs from full-rate counts, preserving the overall denominator."""
    data=[]
    for r in rows:
        if r["variant"]!=TAG:
            continue
        c=r["counts"]
        assert r["done"] and c["early_n"]==560 and c["steady_n"]==999
        assert c["early_hit"]+c["steady_hit"]==r["height_hits"]
        if r["pass80"]:
            reason="通过"
        elif not r["active_pct"]:
            assert not r["height_hits"] and r["subset"]=="shorter"
            reason="高度反馈未启用"
        elif 5*c["steady_hit"]>=4*c["steady_n"]:
            reason="起步不足"
        else:
            assert 5*c["early_hit"]<4*c["early_n"]
            reason="两段均不足"
        data.append(dict(id=r["id"],condition=r["condition"],seed=r["seed"],case=r["case"],
                         label=reason,height_pct=r["height_45_10_pct"],
                         early_pct=100*c["early_hit"]/c["early_n"],
                         steady_pct=100*c["steady_hit"]/c["steady_n"],
                         early_missed=c["early_n"]-c["early_hit"],steady_missed=c["steady_n"]-c["steady_hit"],
                         high=c["high"],low=c["low"],active_pct=r["active_pct"]))
    assert Counter(r["label"] for r in data)=={"通过":49,"起步不足":35,"两段均不足":6,"高度反馈未启用":10}
    order=list(dict.fromkeys(r["condition"] for r in data))
    data.sort(key=lambda r:(order.index(r["condition"]),r["case"]))
    assert len(order)==10
    assert [r["case"] for r in data]==list(range(10))*10
    table(OUT/"height_groups.csv",data)
    return data


def page(entry,trace,checked):
    curves={s:series(s,trace[s]) for s in
            ("primary","fresh","duration","reserved","geometry","heldout") if s in trace}
    feet=[]
    for p in sorted((OUT/"results/feet").glob("bend4_*.csv")):
        with p.open(encoding="utf-8-sig") as f:
            a=list(csv.DictReader(f))
        v=read(p.with_suffix(".json"))
        assert v["matched_100hz"] and len(v["returns"])==1
        titles={"reserved_bend4":"载荷组合","geometry_bend4":"安装位置",
                "edge_interrupted_bend4":"深度中断","edge_noisy_bend4":"深度噪声",
                "reserved_lag18_bend4":"腿延迟 18 ms"}
        feet.append(dict(seed=v["seed"],foot=a[0]["foot"],when=round(v["stop_s"]*1000),
                     title=titles[v["group"]],item=v["returns"][0],
                     samples=[[int(q["ms"]),round(float(q["height_mm"]),3),round(float(q["load_n"]),1)]
                              for q in a]))
    projection=OUT/"results/projection.json"
    legacy=OUT/"results/legacy.json"
    request=[]
    q=OUT/"results/request_96330.csv"
    if q.is_file():
        with q.open(encoding="utf-8-sig") as f:
            rows=[r for r in csv.DictReader(f) if 1.80<=float(r["elapsed"])<=2.80]
        for i in (0,18):
            a=[(int(round(1.e3*float(r["elapsed"]))),round(abs(float(r["requested"])),5),
                round(abs(float(r["applied"])),5),bool(r["event"])) for r in rows if int(r["delay_ms"])==i]
            assert a and sum(x[3] for x in a)==int(i==18)
            request.append(a)
    sensor=OUT/"results/sensor_summary.json"
    if sensor.is_file() and checked is not None:
        x=read(sensor)["disturbed"]
        y=checked["rear_optics"]["bend4"]
        assert x["hits"]==y["counts"]["z10"] and x["frames"]==y["frames"]
    matrix=OUT/"results/sensor_matrix.json"
    factors=read(matrix) if matrix.exists() else None
    if factors and checked:
        for r in factors["treatments"]:
            label="bend4_fresh" if r["mode"]=="clean" else "rear_"+r["mode"]
            y=checked[label][TAG]
            assert y["frames"]==r["frames"] and y["counts"]["z10"]==r["hits"]
            assert y["pass80"]==r["pass80"] and y["done"]==r["done"]
    data=dict(factors=factors,sensor=read(sensor) if sensor.exists() else None,summary=entry,rows=trace,series=curves,feet=feet,request=request,
              legacy=read(legacy) if legacy.exists() else None,
              projection=read(projection) if projection.exists() else [])
    script=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("</","<\\/")
    html=(HERE/"viewer.html").read_text(encoding="utf8").replace("__TEST_DATA__",script)
    (OUT/"index.html").write_text(html,encoding="utf8")


if __name__=="__main__":
    import sys
    report=build("--preview" in sys.argv)
    for s,v in report.items():
        r=v["stats"][1]
        print(s,r["done"],"/",r["n"],r["pass80"],round(r["pool"],1))
