"""Illustrate the distinction between sampled surface depth and the actual outlet."""

from PIL import Image, ImageDraw
import cv2
import numpy as np
from paths import OUT, read
from field_view import label, DARK, PANEL, MINT, MUTED, TEXT, BLUE, GOLD
from surface import field_data


def draw():
    picture = Image.new("RGB", (1440, 938), DARK)
    d = ImageDraw.Draw(picture)
    result = read(OUT / "surface.json")
    rows = [r for r in result["archive"] if r["release"] == "R5R"]
    s = result["summary"]["r5r_all"]
    label(d, (32, 44), "旧实机录像    /    白纸下缘离地有多近", 30, TEXT, True)
    label(d, (1406, 44), "R5R    ·    后摄深度    ·    33 帧行走画面", 18, BLUE, False, "rm")
    label(
        d,
        (32, 91),
        f'{s["n"]} 帧有足够的表面深度，其中 {s["below35_both"]} 帧用两种取样范围得到的低位读数都小于 35 mm。',
        21,
        TEXT,
    )
    label(
        d,
        (32, 128),
        "只取纸套末端附近能看到的表面点，分别向内缩 4 像素与 7 像素。每帧使用有效点高度的第 10 百分位。",
        18,
        MUTED,
    )
    for i, seq in enumerate([164, 172, 177, 189]):
        row = next(r for r in rows if r["seq"] == seq)
        fields, layers, im = field_data(dict(run=row["fixture"], release=row["release"], seq=seq))
        for k in ("p10_4", "p10_7"):
            assert abs(fields[k] - row[k]) < 0.0001
        rgb = im[:, :, ::-1].copy()
        w = layers["mask"]
        roi = layers["area"]
        border = cv2.dilate(roi, np.ones((3, 3), np.uint8)) > roi
        rgb[border] = [157, 187, 208]
        rgb[w] = [93, 226, 206]
        rgb[w & (layers["height"] <= fields["p10_4"])] = [255, 156, 95]
        cy, cx = [int(np.median(x)) for x in np.where(w)]
        im = (
            Image.fromarray(rgb)
            .crop((cx - 90, 0, cx + 90, 150))
            .resize((302, 252), Image.Resampling.NEAREST)
        )
        x = 32 + 348 * i
        d.rounded_rectangle((x, 168, x + 330, 518), radius=13, fill=PANEL)
        picture.paste(im, (x + 14, 214))
        label(d, (x + 14, 191), f"第 {seq} 帧", 17, TEXT, True)
        label(d, (x + 316, 191), f'+{row["phase_s"]:.2f} 秒', 17, MUTED, False, "rm")
        label(d, (x + 16, 489), f'内缩 4 px    {fields["p10_4"]:.1f}', 18, MINT, True)
        label(d, (x + 314, 489), f'7 px    {fields["p10_7"]:.1f} mm', 18, GOLD, True, "rm")
    label(
        d,
        (34, 546),
        "画面内绿色为内缩 4 像素后参与统计的深度点，橙色是其中最低的一成。画面按同一比例裁切。",
        17,
        MUTED,
    )
    label(d, (32, 594), "白纸表面低位读数   /   mm", 18, TEXT, True)
    label(d, (1404, 594), "同一帧取样范围稍有变化，读数就会变化。缺测帧留空。", 16, MUTED, False, "rm")
    xx = lambda n: 98 + (n - 159) * 40.0
    yy = lambda z: 794 - z * 1.20
    for y in [0, 35, 70, 105, 140]:
        d.line((85, yy(y), 1394, yy(y)), fill="#637891" if y == 35 else "#2d4359", width=1)
        label(d, (68, yy(y)), str(y), 15, MUTED, False, "rm")
    for key, col in (("p10_7", GOLD), ("p10_4", MINT)):
        prev = None
        for r in rows:
            x = xx(r["seq"])
            if key in r:
                y = yy(r[key])
                if prev:
                    d.line((*prev, x, y), col, 3)
                d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=col)
                prev = (x, y)
            else:
                prev = None
            if r["seq"] % 4 == 3:
                label(d, (x, 816), str(r["seq"]), 15, MUTED, False, "mm")
    label(d, (1402, 816), "帧", 15, MUTED)
    d.rounded_rectangle((32, 847, 1408, 916), radius=10, fill=PANEL)
    label(d, (49, 870), "这些数不能直接用作喷嘴净空。", 19, GOLD, True)
    label(
        d,
        (331, 870),
        "相机看不到纸套背侧最低点，出料口也可能伸出纸套。旧记录没有独立的离地测量。",
        18,
        TEXT,
    )
    label(
        d,
        (49, 898),
        f'在 {result["summary"]["sim"]["n"]} 帧有对应真值的仿真图中，内缩 4 像素读数比管口最低点高约 {result["summary"]["sim"]["difference"][1]:.1f} mm（中位数）。这个差值不能直接套用到实机。',
        16,
        MUTED,
    )
    picture.save(OUT / "media/surface.png", optimize=True)
    picture.resize((960, 625)).save(OUT / "logs/surface_small.png")


if __name__ == "__main__":
    draw()
