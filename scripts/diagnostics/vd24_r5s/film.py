"""Render synchronized recorded MuJoCo joint poses from the R5S collision-model experiments."""

from functools import lru_cache
from pathlib import Path
import argparse
import json
import os
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import mujoco as mj

from physical import WORK, scene, kit, vt
from screen import OUT

WHITE = "#eff5fa"
INK = "#0b1421"
CARD = "#152337"
LINE = "#293e55"
MUTED = "#9db0c5"
NEW = "#50dcbd"
OLD = "#ffad7f"
RISK = "#ff746d"
VALUES = ("#80c4ff", "#f0bd69", "#a0dfb8", "#e5a8ec")
FPS = 25
FFMPEG = os.environ.get(
    "R5S_FFMPEG",
    "ffmpeg",
)


@lru_cache(None)
def font(size, bold):
    style = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{style}.ttc", size, index=2)


def label(draw, xy, s, n=17, c=WHITE, b=False, anchor="lm"):
    draw.text(xy, s, font=font(n, b), anchor=anchor, fill=c)


class Data:
    def __init__(self, path):
        self.path = path
        self.info = json.loads((path / "summary.json").read_text())
        self.q = np.load(path / "qpos.npz")["qpos"]
        self.c = dict(np.load(path / "contacts.npz"))
        self.fixed = "dispatch" in self.info
        self.duration = 9.36 if self.fixed else 18.0
        assert len(self.q) >= int(FPS * self.duration)
        assert self.info["count"] == 468 if self.fixed else self.info["stop_reason"] == "X"
        self.t = self.c["t"]
        self.z = np.maximum(0.0, self.c["foot_height"] * 1.0e3)
        self.gap = self.c["gap"] * 1.0e3
        self.p95 = self.info.get("gt_p95_mm")


def model(tmp, stations):
    m, _ = vt.sim.render_scene(tmp, stations, 0.0)
    config = scene("end")
    kit.RenderPose(m).put(config)
    m.camera(kit.CAM).pos[2] += config.camera_shift
    m.vis.global_.offwidth = 768
    m.vis.global_.offheight = 480
    m.vis.quality.offsamples = 4
    m.vis.headlight.diffuse[:] = [0.35, 0.38, 0.41]
    m.vis.headlight.ambient[:] = [0.30, 0.31, 0.33]
    m.vis.headlight.specular[:] = [0.06, 0.06, 0.06]
    m.light_diffuse[:] = 0.42
    m.light_ambient[:] = 0.04
    m.light_specular[:] = 0.06
    m.light_castshadow[:] = True
    for i in range(m.ngeom):
        name = m.geom(i).name
        if "visual" in name:
            m.geom(i).rgba[:3] = [0.74, 0.80, 0.86] if "link0" not in name else [0.88, 0.94, 0.99]
        if "_calf_" in name:
            m.geom(i).rgba[:3] = [0.39, 0.49, 0.62]
        if "_foot_" in name:
            m.geom(i).rgba[:3] = [0.24, 0.28, 0.35]
        if name == kit.MESH:
            m.geom(i).rgba[:3] = [1.0, 0.59, 0.14]
        if name == "rear_camera_housing":
            m.geom(i).rgba[:3] = [0.05, 0.28, 0.48]
    return m


def base(data, index):
    image = Image.new("RGB", (1280, 720), INK)
    d = ImageDraw.Draw(image)
    label(d, (24, 33), "VD24    /    步态与枪管离地对照", 27, WHITE, True)
    title = (
        "MuJoCo  ·  固定实机画面输入  ·  摩擦系数 0.70  ·  延迟 8 ms"
        if data[0].fixed
        else ("MuJoCo  ·  1 kg  ·  目标 0.20 m/s  ·  " + ("直线" if index == 0 else "左弯"))
    )
    label(d, (460, 34), title, 18, MUTED)
    for j, (item, name, col) in enumerate(zip(data, ["R5R   原版", "R5S   部署层候选"], [OLD, NEW])):
        x = 20 + j * 628
        d.rounded_rectangle((x, 70, x + 611, 644), radius=14, fill=CARD)
        label(d, (x + 16, 94), name, 20, col, True)
        msg = (
            f"最低间隙    {item.info['gap_mm']:.1f} mm"
            if item.fixed
            else f"喷口模型横向 P95   {item.p95:.1f} mm"
        )
        label(d, (x + 594, 94), msg, 16, WHITE, False, "rm")
        label(d, (x + 16, 439), "管口下缘离地", 17, MUTED)
        label(d, (x + 314, 439), "最近 3 秒抬脚高度", 16, MUTED)
        label(d, (x + 594, 439), "0 – 90 mm", 15, MUTED, False, "rm")
        for k, (ident, color) in enumerate(zip(["左前", "右前", "左后", "右后"], VALUES)):
            y = 479 + 44 * k
            label(d, (x + 16, y), ident, 16, color)
            d.line((x + 123, y + 15, x + 593, y + 15), LINE, 1)
            d.line((x + 123, y - 14, x + 593, y - 14), LINE, 1)
    note = (
        "复用同一段实机视觉和控制时序。画面中的机器人为仿真重建，地面仅作示意。"
        if data[0].fixed
        else "橙色管为估计安装模型。高度与接触来自仿真，无法据此判断实机是否蹭地。"
    )
    label(d, (20, 687), note, 17, MUTED)
    label(d, (1260, 687), "B2 + Z1     /     等速回放", 17, MUTED, False, "rm")
    return image


def frame(template, data, k, m, sim, rend, options, cam):
    image = template.copy()
    d = ImageDraw.Draw(image)
    t = k / FPS
    label(d, (1254, 33), f"{t:05.2f}   /   {data[0].duration:05.2f} s", 21, WHITE, True, "rm")
    d.rounded_rectangle((20, 655, 1260, 660), radius=2, fill=LINE)
    if t > 0:
        d.rounded_rectangle((20, 655, 20 + 1240 * t / data[0].duration, 660), radius=2, fill=NEW)
    for j, item in enumerate(data):
        x = 20 + j * 628
        q = item.q[k]
        sim.qpos[:] = q
        mj.mj_forward(m, sim)
        # The tube location is checked against a separately saved physics site.
        idx = 4 * k
        if k % 50 == 0:
            np.testing.assert_allclose(sim.site("tool_tcp").xpos, item.c["tip"][idx], atol=1.0e-6)
        cam.lookat[:] = q[:3] + [-0.35, 0.0, 0.005]
        cam.distance = 2.03
        cam.azimuth = 71.0
        cam.elevation = -10.0
        rend.update_scene(sim, camera=cam, scene_option=options)
        image.paste(Image.fromarray(rend.render()), (x, 117))
        value = item.gap[idx]
        c = NEW if value >= 10 else OLD if value > 0 else RISK
        label(d, (x + 152, 439), f"{value:5.1f} mm", 21, c, True)
        left = max(0, idx - 300)
        xx = np.rint(x + 593 + (np.arange(left, idx + 1) - idx) * (470 / 300.0)).astype(int)
        for leg, color in enumerate(VALUES):
            y = 479 + 44 * leg
            h = item.z[idx, leg]
            label(d, (x + 106, y), f"{h:4.0f}", 17, WHITE, True, "rm")
            sy = y + 15 - np.minimum(1.0, item.z[left : idx + 1, leg] / 90.0) * 29
            if len(xx) > 1:
                d.line(list(zip(xx.tolist(), sy.tolist())), color, 2)
            d.ellipse((x + 590, sy[-1] - 3, x + 596, sy[-1] + 3), fill=color)
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--idx", type=int, default=0)
    parser.add_argument("--tag", default="r5s")
    parser.add_argument("--dir", default="validation")
    args = parser.parse_args()
    name = f"long_{args.idx:02d}"
    data = [
        Data(
            WORK / "review" / version
            if args.fixed
            else WORK / folder / "end" / version / "offset_+0" / name
        )
        for version, folder in (("original", "validation"), (args.tag, args.dir))
    ]
    stations = np.load(OUT / "arm_observation/closed/plus" / name / "ground.npy")
    out = WORK / "review"
    out.mkdir(exist_ok=True, parents=True)
    path = out / ("gait_fixed.mp4" if args.fixed else f"gait_{args.tag}_{args.idx:02d}.mp4")
    with TemporaryDirectory() as tmp:
        m = model(Path(tmp), stations)
        if args.fixed:
            for i in range(m.ngeom):
                if m.geom(i).name.startswith("tape_road"):
                    m.geom_matid[i] = -1
                    m.geom_rgba[i] = [0.5, 0.54, 0.6, 1.0]
        sim = mj.MjData(m)
        options = mj.MjvOption()
        options.geomgroup[3:] = 0
        cam = mj.MjvCamera()
        template = base(data, args.idx)
        with mj.Renderer(m, 292, 612) as rend:

            def draw(k):
                return frame(template, data, k, m, sim, rend, options, cam)

            draw(146).save(path.with_suffix(".jpg"), quality=94)
            if args.preview:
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
                "1280x720",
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
                str(path),
            ]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
                for k in range(round(FPS * data[0].duration)):
                    proc.stdin.write(draw(k).tobytes())
                proc.stdin.close()
                if proc.wait() != 0:
                    raise RuntimeError("video encoding failed")
    print(path, flush=True)


if __name__ == "__main__":
    main()
