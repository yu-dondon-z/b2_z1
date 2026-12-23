"""Self-contained review archive with no board software, credentials or policy."""

import csv
import hashlib
from html.parser import HTMLParser
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
from PIL import Image
from paths import OUT, HERE, save, read, digest
from evidence import src, m
from field_view import FFMPEG
from dashboard import MOVIES


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = set()
        self.anchors = set()

    def handle_starttag(self, tag, attrs):
        for key, val in attrs:
            if key in ("src", "poster", "href"):
                self.links.add(val)
            if key == "id":
                assert val not in self.anchors
                self.anchors.add(val)


def verify_movies():
    meta = {}
    for name, *_ in MOVIES:
        p = OUT / f"media/{name}.mp4"
        info = read(p.with_suffix(".json"))
        args = [
            str(FFMPEG),
            "-hide_banner",
            "-nostats",
            "-loglevel",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            str(p),
            "-map",
            "0:v:0",
            "-progress",
            "pipe:1",
            "-f",
            "null",
            "-",
        ]
        logs = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, text=True)
        progress = dict(t.split("=", 1) for t in logs.stdout.splitlines() if "=" in t)
        assert progress["progress"] == "end" and not logs.stderr
        assert int(progress["frame"]) == info["frames"]
        assert info["fps"] == 25
        with Image.open(p.with_suffix(".jpg")) as img:
            size = img.size
            img.verify()
        meta[name] = dict(size=size, frames=int(progress["frame"]), fps=info["fps"], sha256=digest(p))
    assert len(meta) == 6
    assert read(OUT / "repeat_trim/end/trim2/offset_+0/long_04/match.json")["identical"]
    save(OUT / "media_checks.json", meta)
    print("decoded", sum(v["frames"] for v in meta.values()), "frames from", len(meta), "videos")


def assets():
    names = """REPORT.md index.html tracking_height_dashboard.html report.html
    audit.json results.csv results.json conditions.csv identical.csv fixed_replay.csv fault_checks.csv
    segments.csv segments.json field_trim2.csv field_trim2.json replay_summary.json geometry_check.csv geometry_check.json
    early_stops.csv reserved_plan.json framing.json framing.csv surface.json surface.csv
    trim_challenges.csv trim_challenges.json optical_pairs.csv optics.csv optics_review.json
    sensitivity.csv sensitivity_frames.csv sensitivity.json contour_checks.csv contour_checks.json
    media_checks.json samples.csv sample_audit.json""".split()
    for stem in ("trials", "tracking_thresholds", "framing", "rear_examples", "surface", "contours"):
        names.append(f"media/{stem}.png")
    for name, *_ in MOVIES:
        names.extend(f"media/{name}.{suffix}" for suffix in ("jpg", "mp4", "json"))
    with (OUT / "samples.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            name = r["file"]
            assert name.startswith("raw_samples/") and digest(OUT / name) == r["sha256"]
            names.append(name)
    provided = {n: OUT / n for n in names}
    for name in ("steady1", "hold1"):
        for part in ("recipe.json", "choice.json"):
            key = f"training/{name}/{part}"
            provided[key] = OUT / key
    provided["tests.txt"] = OUT / "logs/unit"
    provided["verify_samples.py"] = HERE / "verify_samples.py"
    provided["video_match.json"] = OUT / "repeat_trim/end/trim2/offset_+0/long_04/match.json"
    for row in read(OUT / "results.json")["rows"]:
        p = src(row) / "summary.json"
        key = "trial_summaries/" + row["file"] + "/summary.json"
        assert key not in provided and digest(p) == row["trial_hash"]
        provided[key] = p
    for k, p in provided.items():
        assert not Path(k).is_absolute() and ".." not in Path(k).parts
        assert p.is_file() and p.stat().st_size
        assert (
            k == "verify_samples.py"
            or p.suffix in (".txt", ".md", ".csv", ".json", ".jpg", ".png", ".mp4", ".html")
            or k == "tests.txt"
        )
        if p.suffix in (".png", ".jpg"):
            with Image.open(p) as im:
                im.verify()
    assert digest(provided["index.html"]) == digest(provided["tracking_height_dashboard.html"])
    for name in ("index.html", "report.html", "REPORT.md"):
        s = provided[name].read_text()
        if name.endswith(".html"):
            parser = Assets()
            parser.feed(s)
            links = parser.links
            for link in links:
                if link.startswith("#"):
                    assert link[1:] in parser.anchors, (name, link)
        else:
            links = re.findall(r"\[[^\]]*\]\(([^)]+)\)", s)
        missing = [v for v in links if not v.startswith("#") and v not in provided]
        assert not missing, (name, missing)
    return provided


def archive(verify_browser=False):
    verify_movies()
    files = assets()
    audit = read(OUT / "audit.json")
    assert m.verify() == audit["archive"]
    scores = read(OUT / "sample_audit.json")
    assert scores["records"] == len([k for k in files if k.startswith("trial_summaries/")]) == 1460
    assert scores["main"] == 154806
    name = "VD25_height_review"
    tip = """VD25 高度闭环离线复核

请先解压完整目录。用浏览器打开 index.html，可切换六段录像、按种子查看轨迹。
report.html 是可打印的文字报告，REPORT.md 可在编辑器中查阅。
主测试 100 次的定义见报告，测量数据按相同条件重复运行，各版本不合并估算通过概率。
raw_samples 按测试组和版本存放工作时段的 100 Hz 采样，samples.csv 是索引。
trial_summaries 下按 results.csv 的 file 字段存放仿真原始摘要。
可选复算，在解压目录中执行 python3 verify_samples.py ，仅用 Python 标准库读取表格。
SHA256SUMS.txt 记录其他文件的校验值。
文件含实机旧录像的后摄和深度片段，仅供本地复核。未包含控制器、策略权重或部署入口。
"""
    extra = {"说明.txt": tip.encode("utf-8")}
    hashes = {k: digest(p) for k, p in files.items()}
    hashes.update({k: hashlib.sha256(b).hexdigest() for k, b in extra.items()})
    extra["SHA256SUMS.txt"] = "".join(f"{v}  {k}\n" for k, v in sorted(hashes.items())).encode()
    output = OUT / (name + ".zip")
    temp = output.with_suffix(".zip.part")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=4) as z:
        for k, p in sorted(files.items()):
            compression = ZIP_STORED if p.suffix in (".jpg", ".png", ".mp4") else ZIP_DEFLATED
            z.write(p, name + "/" + k, compress_type=compression)
        for k, b in extra.items():
            z.writestr(name + "/" + k, b)
    with ZipFile(temp) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(files) + len(extra)
        assert len(z.namelist()) == len(set(z.namelist()))
        for k, h in hashes.items():
            assert hashlib.sha256(z.read(name + "/" + k)).hexdigest() == h
        if verify_browser:
            with tempfile.TemporaryDirectory(dir=OUT / "check") as work:
                z.extractall(work)
                root = Path(work) / name
                subprocess.run(
                    [sys.executable, str(HERE / "check_page.py"), str(root / "index.html")], check=True
                )
                subprocess.run([sys.executable, str(root / "verify_samples.py")], check=True)
    temp.replace(output)
    h = digest(output)
    output.with_suffix(".sha256").write_text(h + "  " + output.name + "\n")
    print("validated", output, len(files) + len(extra), output.stat().st_size, h)


if __name__ == "__main__":
    archive("--browser" in sys.argv)
