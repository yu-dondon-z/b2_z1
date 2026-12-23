"""Render the paired offline traces at their recorded speed. No interpolated robot poses."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image, ImageDraw
from experiment import WORK, S
import film
import mujoco as mj
from quality import trajectory
from film import INK, CARD, LINE, WHITE, MUTED, OLD, NEW, RISK, label, FPS, FFMPEG


def prepare(tag, index, root, baseline=False):
    name = f"long_{index:02d}"
    paths = [WORK / root / "end" / v / "offset_+0" / name for v in (tag + "_off", tag)]
    if baseline:
        paths[0] = S / "validation/end/r5s/offset_+0" / name
    elif tag == "depth1":
        paths[0] = WORK / "pair_line1/end/line1/offset_+0" / name
    data = [film.Data(p) for p in paths]
    stations = np.load(film.OUT / "arm_observation/closed/plus" / name / "ground.npy")
    assert data[0].info["case"] == data[1].info["case"]
    assert data[0].info["case"]["road"] == ("left" if index == 4 else "straight")
    for item in data:
        t, v, tan, c = trajectory(item.path)
        item.vertical = tag == "depth1" and not baseline
        item.height_pct = 100.0 * np.mean(abs(item.gap[(t >= 2.4) & (t < 17.99)] - 45.0) <= 10.0)
        if item.vertical and item == data[1]:
            evidence = json.loads((item.path / "rim.json").read_text())["used"]
            times = np.array([e["t"] for e in evidence])
            indices = np.clip(np.searchsorted(times, times[0] + t, side="right") - 1, 0, len(times) - 1)
            item.rim = [evidence[i] for i in indices]
        selfinfo = item.info
        assert selfinfo["stop_completed"] and selfinfo["final_mode"] == "prone_hold"
        item.speed = v
        item.lat = (item.c["tip"][:, 1] - np.interp(item.c["tip"][:, 0], *stations.T)) * 1e3
        item.sd = v[(t >= 2.4) & (t < 17.99)].std()
    return data, stations


def base(data, index, tag, baseline=False):
    canvas = Image.new("RGB", (1280, 780), INK)
    d = ImageDraw.Draw(canvas)
    height = data[0].vertical
    label(
        d,
        (22, 33),
        "VD25    后摄高度修正" if height else ("双分支与喷嘴闭环" if baseline else "VD25    喷嘴速度闭环"),
        27,
        WHITE,
        True,
    )
    title = "直线" if index == 0 or index == 9 else "左弯"
    delay = data[0].info["case"]["delay_ms"]
    label(
        d,
        (360, 34),
        f"MuJoCo    ·    {title}    ·    1.0 kg    ·    腿部延迟 {delay} ms    ·    目标 0.20 m/s",
        18,
        MUTED,
    )
    for j, item in enumerate(data):
        col = [OLD, NEW][j]
        x = 20 + j * 628
        d.rounded_rectangle((x, 69, x + 611, 695), radius=13, fill=CARD)
        names = ("VD24   ·   R5S", "VD25   ·   双闭环") if baseline else ("关闭速度反馈", "开启速度反馈")
        if height:
            names = ("仅按关节估算高度", "后摄辅助校正高度")
        label(d, (x + 16, 94), names[j], 20, col, True)
        legend = f"45 ± 10 mm    {item.height_pct:.1f}%" if height else f"速度标准差   {item.sd:.3f} m/s"
        label(d, (x + 592, 94), legend, 17, WHITE, True, "rm")
        label(d, (x + 14, 435), "沿线速度", 16, MUTED)
        label(d, (x + 292, 435), "离地", 16, MUTED)
        label(d, (x + 454, 435), "横偏", 16, MUTED)
        label(d, (x + 14, 471), "管口下缘离地   mm" if height else "喷嘴瞬时速度   m/s", 15, WHITE)
        label(d, (x + 592, 471), "最近 4 秒", 14, MUTED, False, "rm")
        if height:
            d.rectangle((x + 79, 486 + 65, x + 590, 486 + 85), fill="#17433f")
            for gap in [100, 75, 45, 15]:
                y = 486 + 120 - gap
                label(d, (x + 66, y), str(gap), 14, MUTED, False, "rm")
                if gap == 45:
                    for xx in range(x + 79, x + 590, 11):
                        d.line((xx, y, xx + 5, y), WHITE)
                else:
                    d.line((x + 79, y, x + 590, y), LINE)
            continue
        for val in (0.60, 0.20, 0.0, -0.20):
            y = 486 + (0.70 - val) * 128.0
            label(d, (x + 66, y), f"{val:.2f}", 14, MUTED, False, "rm")
            if val == 0.2:
                for k in range(x + 79, x + 590, 11):
                    d.line((k, y, k + 5, y), WHITE)
            else:
                d.line((x + 79, y, x + 590, y), LINE)
        label(d, (x + 14, 642), "对角两脚离地   mm", 15, MUTED)
        for leg, col2 in [(1, "#84c1ff"), (2, "#ecbd74")]:
            yy = 654 + (leg - 1) * 21
            label(d, (x + 63, yy + 5), ("右前", "左后")[leg - 1], 14, col2, False, "rm")
            d.line((x + 79, yy + 11, x + 590, yy + 11), LINE)
    note = (
        "绿色区间为 35–55 mm。百分比从 2.4 秒起统计。后摄测量为仿真纸套末端，实物仍需标定。"
        if height
        else "虚线为目标速度。橙色管按估计的夹具姿态建模。数值来自仿真，未做实机测试。"
    )
    label(d, (20, 750), note, 16, MUTED)
    label(d, (1258, 750), f"B2 + Z1    /    {tag}    /    原速", 16, MUTED, False, "rm")
    return canvas


def frame(template, data, k, model, state, render, opt, cam):
    pic = template.copy()
    d = ImageDraw.Draw(pic)
    t = k / FPS
    label(d, (1256, 33), f"{t:05.2f}  /  18.00 s", 20, WHITE, True, "rm")
    d.rounded_rectangle((20, 714, 1260, 719), radius=2, fill=LINE)
    if t > 0:
        d.rounded_rectangle((20, 714, 20 + 1240 * t / 18.0, 719), radius=2, fill=NEW)
    for j, item in enumerate(data):
        x = 20 + j * 628
        col = [OLD, NEW][j]
        q = item.q[k]
        idx = 4 * k
        state.qpos[:] = q
        mj.mj_forward(model, state)
        np.testing.assert_allclose(state.site("tool_tcp").xpos, item.c["tip"][idx], atol=1.0e-6)
        cam.lookat[:] = q[:3] + [-0.35, 0.0, 0.005]
        cam.distance = 2.07
        cam.azimuth = 70.0
        cam.elevation = -10.0
        render.update_scene(state, camera=cam, scene_option=opt)
        pic.paste(Image.fromarray(render.render()), (x, 117))
        label(d, (x + 102, 435), f"{item.speed[idx]:.3f} m/s", 21, col, True)
        gap = item.gap[idx]
        label(d, (x + 338, 435), f"{gap:.1f}", 19, WHITE if gap >= 10.0 else RISK, True)
        label(d, (x + 499, 435), f"{abs(item.lat[idx]):.1f}", 19, WHITE, True)
        label(d, (x + 591, 435), "mm", 15, MUTED, False, "rm")
        left = max(0, idx - 400)
        xx = x + 590 + (np.arange(left, idx + 1) - idx) * (511.0 / 400.0)
        y = 486 + (0.7 - np.clip(item.speed[left : idx + 1], -0.3, 0.7)) * 128.0
        if item.vertical:
            y = 606.0 - np.clip(item.gap[left : idx + 1], 0.0, 120.0)
        if len(xx) > 1:
            d.line(list(zip(xx, y)), fill=col, width=2)
        d.ellipse((x + 587, y[-1] - 3, x + 593, y[-1] + 3), fill=col)
        if item.vertical:
            g = item.rim[idx] if j else None
            rate = g["gain"] if g else 0.0
            message = (
                f"连续观测  {g['evidence']}/6     高度修正权重  {100*rate:.0f}%"
                if g
                else "固定夹具参数    ·    双闭环基准"
            )
            label(d, (x + 14, 642), message, 16, MUTED)
            d.rounded_rectangle((x + 14, 666, x + 590, 675), 4, fill=LINE)
            if rate > 0.02:
                d.rounded_rectangle((x + 14, 666, x + 14 + 576 * rate, 675), 4, fill=NEW)
            continue
        for leg, col2 in [(1, "#84c1ff"), (2, "#ecbd74")]:
            sy = 654 + 11 + (leg - 1) * 21 - np.minimum(item.z[left : idx + 1, leg], 75.0) * (17.0 / 75.0)
            if len(xx) > 1:
                d.line(list(zip(xx, sy)), fill=col2, width=2)
        if t < 2.40:
            d.rounded_rectangle((x + 14, 129, x + 132, 160), 6, fill=INK)
            label(d, (x + 73, 144), "起步过渡", 16, WHITE, True, "mm")
    return pic


def render(tag, index, preview=False, baseline=False):
    out = WORK / "review"
    out.mkdir(exist_ok=True)
    data, stations = prepare(tag, index, "pair_" + tag, baseline)
    dest = out / f"{'compare' if baseline else tag}_{index:02d}.mp4"
    with TemporaryDirectory() as tmp:
        model = film.model(Path(tmp), stations)
        state = mj.MjData(model)
        options = mj.MjvOption()
        options.geomgroup[3:] = 0
        cam = mj.MjvCamera()
        template = base(data, index, tag, baseline)
        with mj.Renderer(model, 292, 612) as renderer:

            def draw(k):
                return frame(template, data, k, model, state, renderer, options, cam)

            draw(264).save(dest.with_suffix(".jpg"), quality=95)
            if preview:
                return
            cmd = [
                FFMPEG,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "1280x780",
                "-framerate",
                str(FPS),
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
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
                for k in range(18 * FPS):
                    proc.stdin.write(draw(k).tobytes())
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("ffmpeg failed")
    subprocess.run([FFMPEG, "-v", "error", "-xerror", "-i", str(dest), "-f", "null", "-"], check=True)
    print(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--index", type=int, default=4)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--baseline", action="store_true")
    args = p.parse_args()
    render(args.tag, args.index, args.preview, args.baseline)
