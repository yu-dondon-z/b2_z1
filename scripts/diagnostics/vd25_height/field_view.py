"""Offline R5R evidence. The coloured depth is optical-axis range, not ground clearance."""

from functools import lru_cache
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2
from paths import S, OUT, read, save
from archives import component

import os

FFMPEG = Path(os.environ.get("R5S_FFMPEG", "ffmpeg"))
DARK = "#0d1927"
PANEL = "#17293c"
TEXT = "#eef6ff"
MUTED = "#b4c6d7"
GOLD = "#ffcc70"
BLUE = "#82bfff"
MINT = "#56dcc3"
RED = "#ff9178"


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc",
        size,
        index=2,
    )


def label(d, xy, body, size=18, c=TEXT, b=False, anchor="lm"):
    d.text(xy, body, font=font(size, b), fill=c, anchor=anchor)


def movie(dest, frames, w=1280, h=720, fps=25):
    cmd = [
        str(FFMPEG),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{w}x{h}",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "18",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    count = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        for image in frames:
            assert image.size == (w, h) and image.mode == "RGB"
            ff.stdin.write(image.tobytes())
            count += 1
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("encoding failed")
    return count


def colour(z):
    # Same colour scale in all frames. Mark holes before scaling.
    bad = ~np.isfinite(z) | (z <= 0.0)
    ramps = np.clip((0.86 - np.nan_to_num(z, nan=0.86)) / (0.86 - 0.38) * 255.0, 0.0, 255.0).astype("uint8")
    col = cv2.applyColorMap(ramps, cv2.COLORMAP_TURBO)
    col[bad] = [14, 10, 6]
    return col


def recordings():
    rows = read(OUT / "observation.json")["frames"]
    return [r for r in rows if r["release"] == "R5R" and r["phase"] in ("ready", "tracking")]


def title(row):
    return {
        "ambiguous or incomplete sleeve": "可见长度不足或轮廓不完整",
        "depth holes": "有效深度不足",
        "axis and encoder disagree": "轴线与编码器角度不一致",
        "end outline mismatch": "拟合圆口与图像轮廓不一致",
    }.get(row["new_reject"], "未通过完整检查")


def load(row):
    root = S.parent / "r5r" / row["run"] / f"vision/pairs/{row['seq']:08d}"
    im = cv2.imread(str(root / "rear_raw.png"))
    z = np.load(root / "depth_m.npy")
    _, mask = component(im[:190, 120:520])
    assert im.shape == (480, 640, 3) and z.shape == im.shape[:2]
    return im, z, mask


def picture(row):
    im, z, mask = load(row)
    canvas = Image.new("RGB", (1280, 720), DARK)
    d = ImageDraw.Draw(canvas)
    label(d, (28, 36), "旧实机后摄    /    白色纸套的可见范围", 28, TEXT, True)
    label(
        d,
        (1250, 37),
        "R5R     ·     画面 %03d     ·     接管 %+.2f s" % (row["seq"], row["t"]),
        20,
        BLUE,
        True,
        "rm",
    )
    for j, (source, caption) in enumerate(
        [(im, "彩色画面    ·    黄色线标出纸套候选区域"), (colour(z), "对齐深度    ·    黑色为缺失")]
    ):
        x = 28 + 620 * j
        rgb = source.copy()
        if not j:
            boundary = cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8))
            rgb[:190, 120:520][boundary > 0] = (79, 213, 255)
        rgb = rgb[:396, :]
        canvas.paste(
            Image.fromarray(cv2.resize(rgb, (604, 374), interpolation=cv2.INTER_NEAREST)[:, :, ::-1]),
            (x, 102),
        )
        label(d, (x, 78), caption, 18, MUTED)
    d.rounded_rectangle((28, 489, 1252, 620), 12, fill=PANEL)
    label(d, (46, 517), "已展臂" if row["phase"] == "ready" else "视觉行走", 19, BLUE, True)
    label(d, (187, 517), f'候选区域高度   {row["visible"]} px', 18)
    frac = row.get("depth_fraction")
    if frac is not None:
        label(d, (459, 517), f"区域有效深度   {100*frac:.0f}%", 18)
    label(d, (46, 562), "不启用额外下调", 24, GOLD, True)
    label(d, (254, 562), title(row), 21, TEXT, True)
    if row.get("arc90") is not None:
        label(d, (46, 598), f'圆口边缘差 P90 为 {row["arc90"]:.1f} 像素，允许值为 2.5 像素。', 17, MUTED)
    else:
        label(d, (46, 598), "保留基准策略，跳过这次辅助测量。", 17, MUTED)
    strip = colour(np.tile(np.linspace(0.38, 0.86, 322), (13, 1)))
    canvas.paste(Image.fromarray(strip[:, :, ::-1]), (885, 555))
    label(d, (883, 528), "相机光轴方向的距离", 16, MUTED)
    for v, w in [(0, "0.38 m"), (322, "0.86 m")]:
        label(d, (885 + v, 590), w, 16, TEXT, False, "rm" if v else "lm")
    label(
        d,
        (28, 653),
        "固定图像回放，保留原始画面间隔。画面只覆盖后摄上部，辅助判定使用原始 400 × 190 区域。",
        17,
        MUTED,
    )
    label(d, (28, 686), "旧记录没有枪口真实离地数据，不能通过这张深度图确认是否碰地。", 18, TEXT, True)
    return canvas


def plate(rows):
    canvas = Image.new("RGB", (1416, 978), DARK)
    d = ImageDraw.Draw(canvas)
    label(d, (36, 40), "为什么旧实机画面没有触发高度修正", 31, TEXT, True)
    label(d, (1376, 40), "R5R   /   旧录像复核", 20, BLUE, True, "rm")
    for x, txt in [(40, "后摄原图局部"), (481, "同位置深度图"), (928, "判定依据")]:
        label(d, (x, 96), txt, 20, MUTED, True)
    for j, (seq, title0, hint, detail) in enumerate(
        [
            (146, "展臂时只露出一小段", "可见 18 像素，至少需要 27 像素。", "看不清完整轮廓，跳过测量。"),
            (169, "行走时深度出现空洞", "管口边缘附近有大片黑色区域。", "内部可用深度不足，跳过测量。"),
            (
                172,
                "有深度也需要核对圆口",
                "彩色轮廓和拟合的圆口对不上。",
                "边缘差 P90 为 4.4 像素，限值 2.5。",
            ),
        ]
    ):
        row = next(r for r in rows if r["seq"] == seq)
        im, z, mask = load(row)
        y = 123 + j * 245
        d.rounded_rectangle((24, y, 1392, y + 229), radius=14, fill=PANEL)
        for i, m in enumerate([im, colour(z)]):
            crop = m[:190, 120:520]
            canvas.paste(
                Image.fromarray(cv2.resize(crop, (426, 202), interpolation=cv2.INTER_NEAREST)[:, :, ::-1]),
                (38 + i * 440, y + 13),
            )
        label(d, (934, y + 35), f'第 {seq} 帧    /    接管 {row["t"]:+.2f} 秒', 17, BLUE, True)
        label(d, (934, y + 83), title0, 24, TEXT, True)
        label(d, (934, y + 136), hint, 19, MUTED)
        label(d, (934, y + 178), detail, 19, GOLD)
    label(d, (36, 887), "同一色标    ·    光轴距离", 18, MUTED)
    strip = colour(np.tile(np.linspace(0.38, 0.86, 278), (14, 1)))
    canvas.paste(Image.fromarray(strip[:, :, ::-1]), (333, 881))
    label(d, (318, 888), "0.38 m", 16, TEXT, False, "rm")
    label(d, (627, 888), "0.86 m", 16, TEXT)
    label(d, (797, 888), "黑色表示缺失。颜色表示到相机的距离。", 18, MUTED)
    label(
        d,
        (36, 939),
        "旧记录没有真实离地标签。这里测量的是白色纸套，实际出料口是否伸出仍需独立核实。",
        20,
        TEXT,
        True,
    )
    return canvas


if __name__ == "__main__":
    cv2.setNumThreads(1)
    dest = OUT / "media"
    dest.mkdir(parents=True, exist_ok=True)
    rows = recordings()
    plate(rows).save(dest / "rear_examples.png")
    active = [r for r in rows if r["seq"] >= 146]
    ts = np.asarray([r["t"] for r in active])
    assert np.all(np.diff(ts) > 0)

    def frames():
        last = -1
        for t in np.arange(ts[0], ts[-1] + 0.28, 0.04):
            i = int(np.searchsorted(ts, t, side="right") - 1)
            if i != last:
                frame = picture(active[i])
                last = i
            yield frame

    count = movie(dest / "rear_replay.mp4", frames())
    picture(next(r for r in rows if r["seq"] == 172)).save(dest / "rear_replay.jpg", quality=94)
    save(
        dest / "rear_replay.json",
        dict(
            frames=count,
            fps=25,
            input_frames=len(active),
            sequences=[r["seq"] for r in active],
            origin=ts[0],
        ),
    )
    print(count)
