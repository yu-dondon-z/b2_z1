"""Compare rear-camera framing on fully paired MuJoCo trials."""

import cv2
import numpy as np
from PIL import Image, ImageDraw
from paths import OUT, read, table, save
from campaign import cases, folder
from evidence import src, load_scores, pair_stats, label_for
from measure import aggregate
from field_view import DARK, TEXT, PANEL, BLUE, GOLD, MUTED, MINT, label
from archives import component


def diagram():
    canvas = Image.new("RGB", (1440, 968), DARK)
    d = ImageDraw.Draw(canvas)
    label(d, (35, 43), "把后摄朝原画面上方调整，能多看到多少纸套？", 31, TEXT, True)
    label(d, (1409, 44), "MuJoCo　/　双向微调 trim2", 18, BLUE, True, "rm")
    label(
        d,
        (36, 90),
        "三个角度独立闭环仿真。每格取第 21 帧同一裁剪区域，接管后约 3 秒。数字为白色区域的可见高度。",
        19,
        MUTED,
    )
    for row, (case, suite, name, subtitle) in enumerate(
        [
            ("upper_field", "reserved", "偏高组合", "种子 65710"),
            ("shorter", "primary", "高位近乎不可见", "种子 2564"),
        ]
    ):
        y = 122 + row * 346
        label(d, (36, y + 23), name, 22, TEXT, True)
        label(d, (252, y + 24), subtitle, 17, MUTED)
        for i, s in enumerate([suite, "view15", "view30"]):
            j = next(j for j in cases("trim2", s) if j[1] == case)
            path = folder(j)
            log = read(path / "rim.json")
            data = next(r for r in log["records"] if r["seq"] == 21)
            assert abs(data["t"] - log["used"][0]["t"] - 3) < 0.025
            img = cv2.imread(str(path / "rear_21.png"))
            region = img[:190, 120:520]
            desc, mask = component(region)
            height = desc["visible"]
            x = 32 + i * 464
            d.rounded_rectangle((x, y + 51, x + 447, y + 339), radius=10, fill=PANEL)
            label(d, (x + 16, y + 77), ["原角度", "向上 1.5°", "向上 3°"][i], 19, BLUE, True)
            label(d, (x + 432, y + 77), f"{height} px", 19, MINT if height >= 27 else GOLD, True, "rm")
            canvas.paste(Image.fromarray(region[:, :, ::-1]), (x + 24, y + 102))
            if height:
                left = x + 24 + int(np.min(np.where(mask)[1])) - 18
                d.line((left, y + 102, left, y + 102 + height), MINT, width=2)
                for b in (y + 103, y + 102 + height):
                    d.line((left - 6, b, left + 5, b), MINT, width=2)
            if case == "upper_field":
                first = next(f["t"] for f in log["used"] if f["gain"] > 0) - log["used"][0]["t"]
                text = f"整局首次修正    +{first:.2f} 秒"
            else:
                assert not any(f["gain"] or f["trim"] for f in log["used"])
                text = (
                    "纸套可见部分不足"
                    if not data["valid"]
                    else f'位置偏差 +{data["bias_mm"]:.1f} mm，超出范围'
                )
            label(d, (x + 24, y + 315), text, 17, TEXT)
    d.rounded_rectangle((32, 834, 1408, 937), radius=11, fill=PANEL)
    label(d, (50, 864), "能看见管口，还得核对它与机械臂模型是否一致。", 21, GOLD, True)
    label(
        d,
        (50, 907),
        "高位安装的三个角度都没有启用辅助修正。此处的角度相对于仿真中估计的安装方向，不能直接用作实机安装指令。",
        18,
        MUTED,
    )
    canvas.save(OUT / "media/framing.png")
    canvas.resize((890, 599)).save(OUT / "logs/framing_check.png")


def usable(rows):
    values = []
    for r in rows:
        p = src(r)
        packets = read(p / "rear.json")
        z = read(p / "rim.json")
        assert len(packets) == len(z["records"])
        zero = z["used"][0]["t"]
        v = []
        for k, t in zip(packets, z["records"]):
            assert k["seq"] == t["seq"]
            if 2.4 <= t["t"] - zero < r["stop_time"]:
                v.append(k)
        good = [k for k in v if k["valid"] and k["path"] is not None]
        values.append(
            dict(
                tag=r["variant"],
                seed=r["seed"],
                model=r["model"],
                source=r["file"],
                done=r["done"],
                rear_seen=len(v),
                rear_valid=len(good),
                rear_fraction=len(good) / len(v),
                path_p50=float(np.median([k["path"] for k in good])) if good else None,
                fit_percent=100.0 * r["fits"] / r["captures"] if r["captures"] else None,
                first=r["first_s"],
                height=r["height_45_10_pct"],
                lateral=r["p95_mm"],
                enabled=r["active"],
                minimum=r["gap_min"],
            )
        )
    return values


def compare():
    views = {s: load_scores("trim2", s) for s in ("view15", "view30")}
    refs = load_scores("trim2", "primary") + load_scores("trim2", "reserved")
    base = [
        next(c for c in refs if c["file"] == read(src(r) / "mount_check.json")["pair"])
        for r in views["view15"]
    ]
    assert len({r["file"] for r in base}) == len(base)
    stats, pairs, full = {}, {}, []
    rows = {"same": base, **views}
    for key, obs in rows.items():
        if key != "same":
            pairs[key] = pair_stats(base, obs)
        for k in dict.fromkeys(label_for(row, "view15") for row in obs):
            group = [r for r in obs if label_for(r, "view15") == k]
            assert len(group) == 10
            vals = usable(group)
            full.extend(dict(view=key, condition=k, **v) for v in vals)
            s = aggregate(group)
            s.update(
                path_p50=float(np.median([r["path_p50"] for r in vals if r["path_p50"] is not None])),
                rear_valid=sum(r["rear_valid"] for r in vals),
                rear_seen=sum(r["rear_seen"] for r in vals),
                fit_percent=float(np.median([r["fit_percent"] for r in vals])),
            )
            stats.setdefault(k, {})[key] = s
    save(OUT / "framing.json", dict(groups=stats, pairs=pairs))
    table(OUT / "framing.csv", full)
    for k, d in stats.items():
        print(
            k,
            [
                (
                    s["done"],
                    s["enabled"],
                    round(s["height_45_10_pct"], 1),
                    round(s["path_p50"], 2),
                    s["contact"],
                )
                for s in d.values()
            ],
        )


if __name__ == "__main__":
    import sys

    cv2.setNumThreads(1)
    diagram()
    if "--preview" not in sys.argv:
        compare()
