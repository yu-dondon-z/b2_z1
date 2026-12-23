"""Compact stand-alone results for local viewing and markdown."""

from PIL import Image, ImageDraw
import numpy as np
from paths import OUT, read
from field_view import label, DARK, PANEL, TEXT, MUTED, GOLD, BLUE, MINT, RED
from dashboard import ORDER, GROUPS


def bars(data):
    a = data["studies"]["primary"]["depth1"]["all"]
    b = data["studies"]["primary"]["trim2"]["all"]
    old, latest = a["thresholds"], b["thresholds"]
    canvas = Image.new("RGB", (1240, 926), DARK)
    d = ImageDraw.Draw(canvas)
    label(d, (39, 43), "VD25    /    管口跟踪达标帧", 30, TEXT, True)
    label(d, (1201, 43), "主测试 100 次    ·    100 Hz 仿真真值", 19, BLUE, True, "rm")
    label(
        d,
        (39, 93),
        f'含提前停止前的采样，共 {b["frames"]:,} 帧。白线为原后摄辅助 depth1，彩条为双向微调 trim2。',
        18,
        MUTED,
    )
    names = [
        ("y5", "横向误差 ≤ 5 mm", "#66adfe"),
        ("y10", "横向误差 ≤ 10 mm", "#8ed586"),
        ("y15", "横向误差 ≤ 15 mm", "#e4bd52"),
        ("y20", "横向误差 ≤ 20 mm", "#94caff"),
        ("z5", "高度误差 ≤ 5 mm", "#bc9be5"),
        ("z10", "高度误差 ≤ 10 mm", MINT),
        ("v50", "沿线速度在 0.15–0.25 m/s 内", "#8bc9de"),
        ("joint", "横向、高度、速度同时达标", GOLD),
    ]
    d.rounded_rectangle((25, 131, 1215, 781), radius=14, fill=PANEL)
    for i, (key, txt, col) in enumerate(names):
        y = 166 + 79 * i
        label(d, (54, y), txt, 20, TEXT, False)
        label(d, (1020, y), f"原版  {old[key]:.1f}%", 17, MUTED, False, "rm")
        label(d, (1182, y), f"{latest[key]:.1f}%", 22, col, True, "rm")
        d.rounded_rectangle((54, y + 22, 1182, y + 34), radius=6, fill="#2f4357")
        d.rounded_rectangle((54, y + 22, 54 + 11.28 * latest[key], y + 34), radius=6, fill=col)
        x = 54 + 11.28 * old[key]
        d.line((x, y + 18, x, y + 38), fill=TEXT, width=3)
    label(
        d,
        (38, 823),
        "高度目标为管口下缘离地 45 mm。三项同时达标使用横向 ≤20 mm、高度 35–55 mm、速度 0.15–0.25 m/s。",
        18,
        TEXT,
    )
    label(
        d,
        (38, 873),
        f'逐局先算再取完成局中位数时，高度为 {b["height_45_10_pct"]:.1f}%，三项同时达标为 {b["simultaneous_pct"]:.1f}%。帧占比不能替代整局成功率。',
        18,
        MUTED,
    )
    canvas.save(OUT / "media/tracking_thresholds.png")


def scorecard(rows):
    colors = ["#304257", "#635e52", "#91794e", "#d6ac6a", "#45898b", "#229286", "#1b7368"]
    canvas = Image.new("RGB", (1450, 843), DARK)
    d = ImageDraw.Draw(canvas)
    label(d, (35, 43), "100 次主测试    /    每局高度达标帧占比", 30, TEXT, True)
    label(d, (1416, 43), "MuJoCo     ·     trim2", 19, BLUE, True, "rm")
    label(
        d,
        (36, 91),
        "每格显示一局的百分比，红框表示提前停车。最后一列为完成局中位数。高位组 10 局都完成了流程，高度全程超差。",
        19,
        MUTED,
    )
    label(d, (35, 154), "安装与起点", 17, MUTED)
    for i in range(10):
        label(d, (271 + i * 107, 151), f"{i+1:02d}", 17, MUTED, True, "mm")
    label(d, (1364, 151), "中位数", 17, MUTED, False, "mm")
    for n, scene in enumerate(ORDER):
        part = sorted([r for r in rows if r["subset"] == scene], key=lambda r: r["case"])
        assert len(part) == 10
        center = 201 + n * 54
        label(d, (35, center), GROUPS[scene], 19, TEXT, True)
        for i, r in enumerate(part):
            value = r["height_45_10_pct"]
            x = 271 + i * 107
            color = colors[np.searchsorted([0.001, 45, 55, 65, 75, 85], value)]
            d.rounded_rectangle(
                (x - 49, center - 22, x + 49, center + 22),
                8,
                fill=color,
                outline=None if r["done"] else RED,
                width=4,
            )
            label(d, (x, center), f"{value:.1f}", 18, "#132233" if color == "#d6ac6a" else TEXT, True, "mm")
        med = np.median([r["height_45_10_pct"] for r in part if r["done"]])
        label(d, (1364, center), f"{med:.1f}%", 20, MINT if med >= 75.0 else GOLD, True, "mm")
    label(
        d,
        (35, 758),
        "横向编号为组内序号。前 8 组依次为种子 2564–2573，新路线为 7140–7149，急弯大偏角为 8210–8219。",
        17,
        MUTED,
    )
    label(
        d,
        (35, 802),
        "全部使用 2.4 秒至停止前的仿真真值。提前停车的两格只计已走部分，未计入组中位数。",
        17,
        MUTED,
    )
    canvas.save(OUT / "media/trials.png")


if __name__ == "__main__":
    import sys

    data = read(OUT / ("logs/interim_results.json" if "--draft" in sys.argv else "results.json"))
    bars(data["summary"])
    scorecard([r for r in data["rows"] if r["variant"] == "trim2" and r["suite"] == "primary"])
