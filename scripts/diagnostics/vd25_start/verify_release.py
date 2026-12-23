"""Standard-library verification of the VD25 simulation publication, without camera or network access."""
from hashlib import sha256
from html.parser import HTMLParser
import argparse
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/"outputs/vd25_start_20261223"
POLICY=ROOT/"outputs/vd25_height_20261222/models/trim1/policy.pt"
ACTOR="dbdf49030fc82e0641d2e51a18296b05f5ec5f588ebc5d4acd344596d41fad2e"
SUITES=dict(primary=100,fresh=60,heldout=30,geometry=30,reserved=30,duration=10,
            edges=80,rim=40,hard=60,bias=20,transfer=120,legdelay=100,front=10)
MOVIES=dict(long=2343,full=1292,comparison=550,nozzle=450,rear=500,legacy=575,optics=525)
MANIFEST=OUT/"manifest.json"


def digest(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing or non-regular file {path.name}")
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def files():
    """Whitelist only the simulated captures and selected statistical products."""
    yield from sorted(HERE.glob("*.py"))
    yield HERE/"viewer.html"
    yield HERE/"README.md"
    yield POLICY
    yield POLICY.with_name("model.json")
    for name in ("REPORT.md","index.html","overview.json","recount.json","height_groups.csv",
                 "exceptions.csv","conditions.csv","validation_plan.json"):
        yield OUT/name
    for name in MOVIES:
        for ext in ("mp4","jpg","json"):
            yield OUT/"media"/f"vd25_{name}.{ext}"
    for name in [*("bend4_"+s for s in SUITES),"rear_optics","rear_holes","rear_blur"]:
        yield OUT/"samples"/(name+".csv.gz")
        yield OUT/"samples"/(name+".json")
    d=OUT/"results"
    for stem in [*("bend4_"+s for s in SUITES),"bend4_faults","legacy","matching","projection",
                 "rear_cases","clearance","rear_optics","rear_holes","rear_blur"]:
        for suf in ("csv","json"):
            yield d/(stem+"."+suf)
    yield d/"encoding_compare.json"
    yield d/"rear/paired_96356.jpg"
    yield d/"rear/paired_96356.json"
    yield d/"sensor_matrix.csv"
    yield d/"sensor_matrix.json"
    for stem in ("capture_hashes","independent","field_geometry","simulation_geometry",
                 "field_rear","time_alignment","sensor_summary"):
        yield d/(stem+".json")
    for name in ("fallback","front_rows","request_96330","sensor_pairs"):
        yield d/(name+".csv")
    for ext in ("csv","json"):
        group=sorted((d/"feet").glob("bend4_*."+ext))
        assert len(group)==5
        yield from group
    for tag in ("bend3","bend4","trim2"):
        for case,center in (("noisy",44),("interrupted",60)):
            stem=tag+"_"+case
            yield d/"rear"/(stem+".json")
            if tag=="bend4":
                yield d/"rear"/(stem+".npz")
            for i in range(center-1,center+2):
                yield d/"rear"/f"{stem}_{i}.png"


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids=set()
        self.urls=set()

    def handle_starttag(self,tag,attrs):
        for k,value in attrs:
            if k=="id":
                assert value not in self.ids,value
                self.ids.add(value)
            if k in ("href","src","poster"):
                self.urls.add(value)


def validate():
    expected=list(files())
    assert len(expected)==len(set(expected))
    sums={str(p.relative_to(ROOT)):digest(p) for p in expected}
    assert digest(POLICY)==ACTOR
    model=read(POLICY.with_name("model.json"))
    assert model["sha256"]==ACTOR and model["simulation_only"] and model["live_entry_available"] is False
    plan=read(OUT/"validation_plan.json")
    assert set(plan["actors"].values())=={ACTOR}
    for file,value in plan["code"].items():
        assert digest(HERE/file)==value
    assert len(plan["tests"])==60
    d=OUT/"results"
    for name,n in MOVIES.items():
        movie=OUT/"media"/f"vd25_{name}.mp4"
        m=read(movie.with_suffix(".json"))
        assert (m["width"],m["height"],m["fps"])==(1600,900,25)
        assert m["frames"]==n and m["seconds"]==n/25 and m["bytes"]==movie.stat().st_size
        assert m["file"]==movie.name and m["sha256"]==digest(movie)
        assert all(r.get("identical",r.get("same_initial")) for r in m["trials"])
    encoded=read(d/"encoding_compare.json")
    assert len(encoded)==len(MOVIES)
    for r in encoded:
        assert r["same_trajectory_metadata"] and r["published"]==digest(OUT/"media"/r["file"])
        assert r["max_frame_mean_abs_8bit"]<.24
    assert len(read(d/"capture_hashes.json"))==148
    overview=read(OUT/"overview.json")
    counts=read(OUT/"recount.json")
    assert set(overview)==set(SUITES) and len(counts)==len(SUITES)+3
    total=0
    for name,n in SUITES.items():
        label="bend4_"+name
        stats=overview[name]["stats"][1]
        check=counts[label]["bend4"]
        assert stats["n"]==check["runs"]==n
        total+=n
        for k in ("done","pass80","frames"):
            assert stats[k]==check[k]
        assert stats["hits"]==check["counts"]["z10"] and stats["all_sim"]==check["counts"]["triple"]
        info=read(OUT/f"samples/{label}.json")
        assert digest(OUT/"samples"/info["file"])==info["sha256"]
        rows=read(d/(label+".json"))
        assert len(rows)==len(info["trials"])==n*(1 if name=="legdelay" else 2)
        assert all(r["actor_hash"]==ACTOR for r in rows)
    assert total==690
    primary=overview["primary"]["stats"][1]
    assert [primary[k] for k in ("done","pass80","hits","frames","all_sim")]==[100,49,112458,155900,77204]
    assert len(overview["primary"]["height_groups"])==100
    assert len([r for r in read(d/"bend4_faults.json") if r["variant"]=="bend4" and r["guarded"]])==8
    m=read(d/"matching.json")
    assert m["code"]==digest(HERE/"near_strip.py") and (m["n"],m["identical"],len(m["changed"]))==(698,696,2)
    assert read(d/"independent.json")["branches"]["leg_differences"]==0
    assert len(read(d/"rear_cases.json"))==2 and all(not v["selected"] for v in read(d/"rear_cases.json"))
    assert read(d/"clearance.json")["classification_changes"]==0
    s=read(d/"sensor_summary.json")["disturbed"]
    assert s["n"]==counts["rear_optics"]["bend4"]["runs"]==60
    assert s["hits"]==counts["rear_optics"]["bend4"]["counts"]["z10"]
    matrix=read(d/"sensor_matrix.json")
    assert len(matrix["treatments"])==4
    for treatment in matrix["treatments"]:
        mode=treatment["mode"]
        label="bend4_fresh" if mode=="clean" else "rear_"+mode
        group=counts[label]["bend4"]
        assert group["runs"]==60 and group["frames"]==treatment["frames"]
        assert group["counts"]["z10"]==treatment["hits"] and group["pass80"]==treatment["pass80"]
        assert group["done"]==treatment["done"]
    for r in ("noisy","interrupted"):
        assert digest(d/f"rear/bend4_{r}.npz")==next(v["sha256"] for v in read(d/"rear_cases.json") if v["kind"]==r)
    html=(OUT/"index.html").read_text(encoding="utf8")
    matcher=re.search(r'<script id="measurements" type="application/json">(.*?)</script>',html,re.S)
    data=json.loads(matcher.group(1))
    assert data["summary"]==overview and data["sensor"]==read(d/"sensor_summary.json")
    assert data["factors"]==matrix
    assert data["legacy"]==read(d/"legacy.json") and len(data["feet"])==5
    assert all(k in data["series"] for k in ("primary","fresh","heldout","duration","reserved","geometry"))
    links=Links()
    links.feed(html)
    assert set(MOVIES)<=links.ids
    urls=links.urls|set(re.findall(r'\]\(([^)]+)\)',(OUT/"REPORT.md").read_text(encoding="utf8")))
    for ref in urls:
        if ref.startswith("#"):
            assert ref=="#" or ref[1:] in links.ids
        elif not ref.startswith("https://"):
            file=(OUT/ref.split("#")[0]).resolve()
            assert file in expected or file==MANIFEST,ref
    return dict(variant="bend4",simulation_only=True,actor_sha256=ACTOR,sha256=dict(sorted(sums.items())))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Do not use -O")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-manifest",action="store_true",help="For publication only. Record checked hashes.")
    args=parser.parse_args()
    result=validate()
    if args.publish_manifest:
        MANIFEST.write_text(json.dumps(result,indent=1)+"\n",encoding="utf8")
    assert read(MANIFEST)==result
    print("Verified",len(result["sha256"]),"files, 7 videos, 690 scenarios, 8 fault cases and 180 rear challenges.")
