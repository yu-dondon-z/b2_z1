"""Build a local HTML viewer. Loading charts never needs a server or fetch()."""

import argparse
import base64
import json
import numpy as np
from paths import HERE, OUT, read
from evidence import src
from measure import trajectory


GROUPS = dict(
    end="常规安装",
    recent="近期安装估计",
    longer="偏低安装",
    shorter="高位近乎不可见",
    heavier="重枪 1.2 kg",
    lighter="轻枪 0.8 kg",
    new="新路线",
    start="急弯大偏角",
    mid_up="稍高安装",
    mid_down="稍低安装",
    shift_down="向下偏移",
    upper_field="偏高组合",
    center_field="近期组合",
    lower_field="偏低组合",
    missing="辅助深度全缺",
    stale="时间戳错 310 ms",
    noisy="噪声及 15% 缺测",
    interrupted="中断 13 帧",
    near="辅助深度 −20 mm",
    far="辅助深度 +20 mm",
    shift="横错位 16 像素",
    holes="缺测 60%",
    cut="遮住第 32 行以下",
    old_encoder="编码器滞后 80 ms",
)
GROUPS.update({"offset_-90": "横移 −90 mm", "offset_+90": "横移 +90 mm"})
GROUPS.update({str(lag): str(lag) + " ms" for lag in (80, 120, 160)})
for scene in ("longer", "mid_up"):
    for mode, description in [
        ("interrupted", "中断"),
        ("noisy", "噪声"),
        ("minus10", "−10 mm"),
        ("plus10", "+10 mm"),
    ]:
        GROUPS[scene + "_" + mode] = GROUPS[scene] + " · " + description
for scene in ("end", "recent", "longer"):
    for mode, desc in [
        ("normal", "清晰"),
        ("pattern", "原形空洞"),
        ("permuted", "等量打乱"),
        ("defocus", "模糊"),
        ("combined", "模糊与空洞"),
    ]:
        GROUPS[scene + "_" + mode] = GROUPS[scene] + " · " + desc
ORDER = (
    "end",
    "recent",
    "longer",
    "shorter",
    "lighter",
    "heavier",
    "offset_-90",
    "offset_+90",
    "new",
    "start",
)
LABELS = dict(
    line1="双闭环基准", depth1="原后摄辅助", hold1="仅抑制起伏", steady1="改进高度反馈", trim2="双向微调"
)
SUITES = dict(
    primary="主测试",
    reserved="新增组合",
    geometry="安装变化",
    edges="安装与深度组合",
    view15="后摄取景 +1.5°",
    view30="后摄取景 +3°",
    heldout="Z1 延迟",
    duration="60 秒长测",
    rim="缺帧与噪声",
    hard="测量异常",
    bias="低位深度偏差",
    transfer="旧录像光学扰动",
    refine="局部亮度对照",
)
MOVIES = [
    (
        "trim2_cycle",
        "完整流程",
        "趴姿起步，约 16.2 秒进入视觉行走，34.2 秒按计划刹停。相机小窗按采集时刻显示。",
        "end",
        4,
        "trim2",
    ),
    (
        "trim2_lift_04",
        "偏低安装",
        "左侧是原后摄辅助，右侧是双向微调。抬升修正 24% 指两组高度参数差的比例。",
        "longer",
        4,
        "trim2",
    ),
    (
        "trim2_04",
        "左弯对照",
        "常规安装，左弯 2568。对照同一条路分别闭环运行后的枪口离地、横偏和速度。",
        "end",
        4,
        "trim2",
    ),
    ("trim2_00", "直线对照", "常规安装，直线 2564。注意最初的观测积累和下降时段。", "end", 0, "trim2"),
    ("hold1_04", "仅抑制起伏", "两版都不使用纸套辅助高度。主视觉仍需后摄深度。", "end", 4, "hold1"),
    (
        "rear_replay",
        "旧实机回放",
        "R5R 旧录像的 46 对图像。颜色表示光轴方向的深度，黑色代表无有效深度。没有喷嘴净空真值。",
        None,
        None,
        None,
    ),
]


def clipseries(r):
    p = src(r)
    t, v, _, c = trajectory(p)
    ground = p / "ground.npy"
    if not ground.exists():
        from measure import m

        ground = m.OUT / "arm_observation/closed/plus" / p.name / "ground.npy"
    x, y = c["tip"][:, :2].T
    delta = (y - np.interp(x, *np.load(ground).T)) * 1000.0
    # Keep 25 Hz for display. Metrics always use original samples.
    mask = t <= min(r["horizon"], r["stop_time"])
    h = c["gap"][mask][::4] * 1000.0
    a = np.stack([h, delta[mask][::4], v[mask][::4] * 1000], axis=1)
    assert np.all(np.isfinite(a))
    return base64.b64encode(np.rint(a * 10.0).clip(-32768, 32767).astype("<i2").tobytes()).decode("ascii")


def prepare(source):
    data = read(source)
    d = data["summary"]
    columns = (
        "suite",
        "variant",
        "subset",
        "seed",
        "case",
        "model",
        "mode",
        "group",
        "road",
        "arm_ms",
        "leg_ms",
        "mass",
        "offset_m",
        "yaw_deg",
        "done",
        "contact",
        "gap_min",
        "p95_mm",
        "simultaneous_pct",
        "height_45_10_pct",
        "height_by_x_pct",
        "steady_height_pct",
        "steady_height",
        "steady_std",
        "tcp_mean",
        "tcp_std",
        "frames",
        "gain_peak",
        "active_pct",
        "trim_up",
        "trim_down",
        "stop_time",
        "horizon",
        "first_s",
        "reason",
        "file",
        "height_hits",
        "joint_hits",
        "z5",
        "z10",
        "z15",
        "y5",
        "y10",
        "y15",
        "y20",
        "v50",
        "v20",
    )
    rows = []
    curves = {}
    for row in data["rows"]:
        item = {k: (round(row[k], 6) if type(row[k]) is float else row[k]) for k in columns if k in row}
        assert item["file"] not in curves
        curves[item["file"]] = clipseries(row)
        rows.append(item)
    movies = []
    for name, title, note, sub, i, tag in MOVIES:
        desc = read(OUT / f"media/{name}.json")
        f = dict(file=name, title=title, note=note, duration=desc["frames"] / desc["fps"], tag=tag)
        if sub:
            f["id"] = next(
                n
                for n, item in enumerate(rows)
                if item["variant"] == tag
                and item["suite"] == "primary"
                and item["subset"] == sub
                and item["case"] == i
            )
        if "events" in desc:
            f["events"] = desc["events"]
        movies.append(f)
    return dict(
        studies=d["studies"],
        pairs=d["pairs"],
        checks=d["reference_checks"],
        rows=rows,
        labels=LABELS,
        suites=SUITES,
        groups=GROUPS,
        order=ORDER,
        tags=list(LABELS),
        movies=movies,
        curves=curves,
        views=read(OUT / "framing.json")["groups"] if (OUT / "framing.json").exists() else {},
        field=read(OUT / "field_trim2.json"),
        surface=read(OUT / "surface.json")["summary"],
        contour=read(OUT / "contour_checks.json") if (OUT / "contour_checks.json").exists() else {},
        optics=read(OUT / "optics_review.json") if (OUT / "optics_review.json").exists() else {},
        geometry=read(OUT / "geometry_check.json"),
        protections=[f for f in d["faults"] if f["tag"] == "trim2"],
    )


def build(draft=False):
    data = prepare(OUT / ("logs/interim_results.json" if draft else "results.json"))
    result = (HERE / "page.html").read_text()
    assert result.count("/*EVIDENCE*/") == 1
    result = result.replace(
        "/*EVIDENCE*/",
        json.dumps(data, separators=(",", ":"), allow_nan=False, ensure_ascii=False).replace("</", "<\\/"),
    )
    pages = ["preview.html"] if draft else ["index.html", "tracking_height_dashboard.html"]
    for name in pages:
        (OUT / name).write_text(result, encoding="utf-8")
    print(pages, len(data["rows"]), len(data["curves"]), len(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--draft", action="store_true")
    build(p.parse_args().draft)
