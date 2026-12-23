"""Synchronized playback of true recorded MuJoCo joint poses, 25 Hz."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image, ImageDraw
import numpy as np
import mujoco as mj
from paths import BASE, OUT, read, save
import experiment as ex
import film
from quality import trajectory
from field_view import movie, label, DARK, MUTED, MINT, PANEL, TEXT, GOLD, RED, BLUE


def sources(index, second):
    name = f"long_{index:02d}"
    scene = "longer" if second == "trim2_lift" else "end"
    second = "trim2" if second == "trim2_lift" else second
    first = "line1" if second == "hold1" else "depth1"
    paths = [
        root / f"pair_{tag}/{scene}/{tag}/offset_+0" / name for root, tag in [(BASE, first), (OUT, second)]
    ]
    records = [film.Data(p) for p in paths]
    stations = np.load(film.OUT / "arm_observation/closed/plus" / name / "ground.npy")
    assert records[0].info["case"] == records[1].info["case"]
    for d, p in zip(records, paths):
        assert d.info["stop_completed"] and d.info["final_mode"] == "prone_hold"
        t, v, _, c = trajectory(p)
        np.testing.assert_allclose(t[:1800], np.arange(1800) * 0.01, atol=1.0e-7)
        d.v = v
        delta = c["tip"][:, 1] - np.interp(c["tip"][:, 0], *stations.T)
        d.lateral = 1000 * abs(delta)
        d.gain = np.zeros_like(d.t)
        d.label = p.parts[-3]
        if (p / "rim.json").is_file():
            u = read(p / "rim.json")["used"]
            times = np.asarray([a["t"] for a in u])
            indices = np.clip(np.searchsorted(times, d.t + times[0], side="right") - 1, 0, len(u) - 1)
            d.gain = np.asarray([r["gain"] for r in u])[indices]
            d.trim = np.asarray([r.get("trim", 0.0) for r in u])[indices]
        mask = (d.t >= 2.4) & (d.t < 17.99)
        d.hits = 100.0 * (abs(d.gap[mask] - 45.0) <= 10.0).mean()
        d.sz = d.gap[(d.t >= 8.0) & mask].std()
    return records, stations


def canvas(data, second):
    pic = Image.new("RGB", (1280, 720), DARK)
    d = ImageDraw.Draw(pic)
    road = {"straight": "直线", "right": "右弯", "left": "左弯"}[data[0].info["case"]["road"]]
    label(d, (24, 30), f"VD25     /     真值回放     ·     {road}", 24, TEXT, True)
    fixture = "偏低安装" if second == "trim2_lift" else "常规安装"
    label(d, (455, 32), f"{fixture}     ·     相同路线与初始条件     ·     目标 45 ± 10 mm", 17, MUTED)
    for j, record in enumerate(data):
        x = 20 + j * 628
        c = GOLD if j == 0 else MINT
        d.rounded_rectangle((x, 62, x + 612, 443), 12, fill=PANEL)
        txt = {
            "line1": "双闭环基准",
            "depth1": "上一版后摄辅助",
            "steady1": "新高度反馈",
            "hold1": "无纸套修正对照",
            "trim2": "双向微调",
        }[record.label]
        label(d, (x + 16, 87), txt, 20, c, True)
        label(d, (x + 595, 87), record.label, 17, MUTED, True, "rm")
        label(d, (x + 13, 416), "离地", 17, MUTED)
        label(d, (x + 214, 416), "横偏", 17, MUTED)
        label(d, (x + 415, 416), "速度", 17, MUTED)
        label(
            d,
            (x + 12, 638),
            f"高度达标   {record.hits:.1f}%      ｜      8 秒后高度标准差   {record.sz:.1f} mm",
            17,
            TEXT,
            True,
        )
    # The entire distance trace shares one axis. Highlight goal band.
    x0, x1 = 87, 1250
    scale = (x1 - x0) / 18
    d.rectangle((x0, 595 - 55 * 1.18, x1, 595 - 35 * 1.18), fill="#19483f")
    for h in [0, 35, 55, 80, 110]:
        y = 595 - h * 1.18
        d.line((x0, y, x1, y), fill="#354c61", width=1)
        label(d, (x0 - 12, y), str(h), 14, MUTED, False, "rm")
    label(d, (15, 456), "mm", 13, MUTED)
    for t in [0, 2.4, 4, 6, 8, 10, 12, 14, 16, 18]:
        x = x0 + t * scale
        d.line((x, 461, x, 595), fill=BLUE if t == 2.4 else "#2c435a")
        label(d, (x, 607), str(t), 14, BLUE if t == 2.4 else MUTED, False, "mm")
    label(
        d,
        (21, 687),
        "源自离线仿真    ·    原速 25 帧/秒    ·    从策略接管开始，2.4 秒后计分    ·    曲线在 110 mm 处截顶",
        16,
        MUTED,
    )
    label(d, (1256, 687), f"种子 {data[0].info['case']['seed']}", 16, MUTED, False, "rm")
    return pic


def render(index, second, preview):
    media = OUT / "media"
    media.mkdir(exist_ok=True)
    name = f"{second}_{index:02d}"
    data, stations = sources(index, second)
    base = canvas(data, second)
    with TemporaryDirectory() as tmp:
        model = film.model(Path(tmp), stations)
        if second == "trim2_lift":
            film.kit.RenderPose(model).put(ex.physical.scene("longer"))
        state = mj.MjData(model)
        cam = mj.MjvCamera()
        opt = mj.MjvOption()
        opt.geomgroup[3:] = 0
        with mj.Renderer(model, 278, 612) as renderer:

            def frame(k):
                i = 4 * k
                t = k / 25.0
                pic = base.copy()
                d = ImageDraw.Draw(pic)
                label(d, (1250, 31), f"{t:05.2f}  /  18.00 s", 20, TEXT, True, "rm")
                for j, s in enumerate(data):
                    x = 20 + 628 * j
                    col = GOLD if j == 0 else MINT
                    q = s.q[k]
                    state.qpos[:] = q
                    mj.mj_forward(model, state)
                    np.testing.assert_allclose(state.site("tool_tcp").xpos, s.c["tip"][i], atol=1.0e-6)
                    cam.lookat[:] = q[:3] + [-0.35, 0.0, -0.003]
                    cam.distance = 2.11
                    cam.azimuth = 69.0
                    cam.elevation = -10.5
                    renderer.update_scene(state, camera=cam, scene_option=opt)
                    pic.paste(Image.fromarray(renderer.render()), (x, 110))
                    d.rounded_rectangle((x + 12, 120, x + 198, 151), 5, fill=DARK)
                    tag = f"辅助权重   {100.*s.gain[i]:.0f}%" if second != "hold1" else "无纸套深度输入"
                    if second == "trim2_lift" and j:
                        tag = f"抬升修正   {-100*s.trim[i]:.0f}%" if s.trim[i] < 0 else "抬升修正   0%"
                    label(d, (x + 24, 136), tag, 16, col, True)
                    h = s.gap[i]
                    label(
                        d,
                        (x + 59, 416),
                        f"{h:.1f} mm",
                        19,
                        MINT if 35 <= h <= 55 else TEXT if h > 20 else RED,
                        True,
                    )
                    label(d, (x + 260, 416), f"{s.lateral[i]:.1f} mm", 19, TEXT, True)
                    label(d, (x + 460, 416), f"{s.v[i]:.3f} m/s", 19, TEXT, True)
                    xx = 87 + s.t[: i + 1] * (1163 / 18)
                    yy = 595 - 1.18 * np.clip(s.gap[: i + 1], 0, 110)
                    if i:
                        d.line(list(zip(xx, yy)), fill=col, width=2)
                    d.ellipse((xx[-1] - 3, yy[-1] - 3, xx[-1] + 3, yy[-1] + 3), fill=col)
                return pic

            frame(284).save(media / (name + ".jpg"), quality=94)
            if preview:
                return
            count = movie(media / (name + ".mp4"), (frame(k) for k in range(450)))
            assert count == 450
            save(
                media / (name + ".json"),
                dict(
                    frames=count,
                    fps=25,
                    trial=index,
                    seed=data[0].info["case"]["seed"],
                    models=[a.label for a in data],
                    paired_poses=2 * count,
                ),
            )
            print(name, count)


if __name__ == "__main__":
    ex.closed.sim.scenes.cv2.setNumThreads(1)
    render(int(sys.argv[1]), sys.argv[2], "--preview" in sys.argv)
