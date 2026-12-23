"""Prepare an offline, read-only viewer archive without weights or device software."""

from hashlib import sha256
from pathlib import Path
import json
import re
from zipfile import ZIP_DEFLATED, ZipFile
from review import WORK, MOVIES
from scores import read


def main():
    top = Path("VD25_review")
    path = WORK / "VD25_review.zip"
    html = (WORK / "index.html").read_text()
    old = "../vd24_board/r5s_20261222/"
    new = "baseline/"
    report = (WORK / "REPORT.md").read_text()
    # Keep the review archive local and self-contained.
    report = re.sub(r" · \[原始基准目录\]\([^)]*\)", "", report)
    report = report.replace(
        "[运行说明与参数](../../scripts/diagnostics/vd25_split/README.md)",
        "详细训练设置见上表与归档的 settings.json。源代码保留在原工作区。",
    )
    html = html.replace(old, new).replace(
        "新策略标识和权重校验见同目录的 experiment.json。",
        "新策略标识和校验值见同目录的 experiment.json。压缩包未附带策略权重。",
    )
    report = report.replace(old, new)
    files = {"index.html": html.encode(), "REPORT.md": report.encode()}
    for name in re.findall(r'href="([^"#]+)"', html.split("<script")[0]) + re.findall(
        r"\]\(([^)]+)\)", report
    ):
        if name in files:
            continue
        src = WORK / name.replace(new, old)
        assert src.is_file(), src
        if src.suffix in (".csv", ".json"):
            files[name] = src.read_text().replace(old, new).encode()
        else:
            files[name] = src.read_bytes()
    for key, *_ in MOVIES:
        for suffix in ("mp4", "jpg"):
            name = "review/" + key + "." + suffix
            files[name] = (WORK / name).read_bytes()
    data = json.loads(
        re.search(r'<script type="application/json" id="db">(.*?)</script>', html, re.DOTALL)[1]
    )
    for key, rows in data["data"].items():
        assert len(rows) == 100
        for r in rows:
            folder = r["file"]
            for f in ["summary.json"] if key == "r5s" else ["summary.json", "experiment.json"]:
                name = folder + "/" + f
                files[name] = (WORK / name.replace(new, old)).read_bytes()
    for k in ["line1", "depth1"]:
        meta = read(WORK / "models" / k / "model.json")
        assert meta["simulation_only"] and not meta["live_entry_available"]
    files["说明.txt"] = (
        "解压整个目录，再用浏览器打开 index.html。视频和逐局原始摘要使用相对路径。\n"
        "仅供复核 MuJoCo 结果。未附带控制程序、模型权重、实机相机帧或板端配置。\n"
        "CSV 中的 file 表示原始记录目录。便携版保留三版主测试共 300 个原始摘要，其余场景仅有统计表。\n"
    ).encode()
    files["SHA256SUMS.txt"] = "".join(
        sha256(content).hexdigest() + "  " + name + "\n" for name, content in sorted(files.items())
    ).encode()
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=5) as z:
        for name, content in sorted(files.items()):
            assert not (Path(name).is_absolute() or ".." in Path(name).parts)
            assert Path(name).suffix in (".md", ".txt", ".html", ".mp4", ".jpg", ".csv", ".json")
            z.writestr(str(top / name), content)
    with ZipFile(path) as z:
        assert z.testzip() is None
        assert sum(name.endswith("/summary.json") for name in z.namelist()) == 300
        assert sum(name.endswith(".mp4") for name in z.namelist()) == 4
        for name, content in files.items():
            assert z.read(str(top / name)) == content
    print(path, len(files), path.stat().st_size)


if __name__ == "__main__":
    main()
