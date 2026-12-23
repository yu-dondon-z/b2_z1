"""Render every phase of the recorded cycle at its original time, without interpolation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
from PIL import Image, ImageDraw
import mujoco as mj
from paths import OUT, read, save
from field_view import movie, label, DARK, MUTED, TEXT, GOLD, BLUE, MINT, PANEL
import experiment as ex
import film

LABELS = {
    "prone": "初始趴姿",
    "pre_stand": "准备起立",
    "standing_up": "起立",
    "stand_settle": "站稳",
    "standing": "站立",
    "arm_prepare_vd22": "展臂",
    "hover": "等待视觉确认",
    "tracking": "视觉行走",
    "braking": "停车",
    "return_stand": "恢复站姿",
    "stopped": "站稳",
    "arm_return_vd22": "收臂",
    "lowering": "趴下",
    "prone_hold": "保持趴姿",
}


def build(preview=False, trim=False):
    tag = "trim2" if trim else "steady1"
    group = "repeat_trim" if trim else "repeat_full"
    stem = "trim2_cycle" if trim else "full_cycle"
    root = OUT / group / "end" / tag / "offset_+0/long_04"
    media = OUT / "media"
    assert read(root / "match.json")["identical"]
    s = read(root / "summary.json")
    u = read(root / "rim.json")["used"]
    if trim:
        assert all(r["trim"] == 0 for r in u)
    clock = np.array([r["t"] for r in u])
    assert abs(clock[0] - s["ready_at"]) < 1e-8
    events = s["events"]
    stamps = sorted((t, k) for k, t in events.items())
    cameras = dict(np.load(root / "cameras.npz"))
    pre = dict(np.load(root / "preparation.npz"))
    post = np.load(root / "qpos.npz")["qpos"]
    poses = np.vstack([pre["qpos"][::20], post])
    clearance = np.r_[pre["gap_mm"][::20], 1000.0 * np.load(root / "contacts.npz")["gap"][::4]]
    assert len(clearance) == len(poses)
    total = len(poses) / 25.0
    assert abs(len(pre["qpos"]) * 0.002 - s["ready_at"]) < 1.0e-9
    assert np.max(abs(pre["qpos"][-1] - post[0])) < 1.0e-4
    phases = [
        ("趴姿", 0.0),
        ("起立", events["standing_up"]),
        ("展臂", events["arm_prepare_vd22"]),
        ("行走", events["tracking"]),
        ("停车", events["braking"]),
        ("收臂", events["arm_return_vd22"]),
        ("趴下", events["lowering"]),
    ]
    # Rebuild the evaluated road from this trial, independently of any VD24 archive.
    assert s["case"]["seed"] == 2568 and s["case"]["road"] == "left"
    stations, _ = ex.closed.vt.sim.vd22_tape_profile(0.22, s["case"]["seed"])
    stations[:, 0] += s["curve_start_m"] - 2.0
    W, H = 1440, 810
    with TemporaryDirectory() as tmp:
        model = film.model(Path(tmp), stations)
        model.vis.global_.offwidth = 1024
        model.vis.global_.offheight = 568
        state = mj.MjData(model)
        camera = mj.MjvCamera()
        option = mj.MjvOption()
        option.geomgroup[3:] = 0
        template = Image.new("RGB", (W, H), DARK)
        d = ImageDraw.Draw(template)
        label(d, (25, 40), "VD25    /    B2 + Z1   全流程", 29, TEXT, True)
        label(d, (442, 42), f"MuJoCo     ·     左弯 2568     ·     原速     ·     {tag}", 19, MUTED)
        for j, txt in enumerate(["前摄", "后摄"]):
            y = 80 + j * 286
            d.rounded_rectangle((1060, y, 1415, y + 276), 12, fill=PANEL)
            label(d, (1076, y + 21), txt, 17, TEXT, True)
        for j, (x, title) in enumerate(
            [(26, "动作"), (340, "管体最低净空"), (702, "辅助权重"), (1002, "原始相机画面")]
        ):
            label(d, (x, 680), title, 16, MUTED)
        with mj.Renderer(model, height=562, width=1016) as render:

            def frame(index):
                t = index / 25.0
                name = max((x for x in stamps if x[0] <= t + 1.0e-8), key=lambda x: x[0])[1]
                title = LABELS[name]
                q = poses[index]
                state.qpos[:] = q
                mj.mj_forward(model, state)
                camera.lookat[:] = q[:3] + [-0.31, 0.0, 0.04]
                camera.lookat[2] = 0.411
                camera.distance = 2.36
                camera.elevation = -12.0
                camera.azimuth = 70.0
                render.update_scene(state, camera=camera, scene_option=option)
                pic = template.copy()
                pic.paste(Image.fromarray(render.render()), (24, 80))
                d = ImageDraw.Draw(pic)
                label(d, (1412, 42), f"{t:05.2f}  /  {total:.2f} s", 23, TEXT, True, "rm")
                marker = np.searchsorted(cameras["t"], t + 1.0e-7, side="right") - 1
                visible = marker >= 0 and t <= cameras["t"][-1] + 0.3
                for j, kind in enumerate(("front", "rear")):
                    y = 80 + j * 286
                    if visible:
                        rgb = cameras[kind][marker][:, :, ::-1]
                        pic.paste(Image.fromarray(rgb), (1078, y + 34))
                        label(
                            d,
                            (1396, y + 20),
                            f'采集帧 {cameras["seq"][marker]:02d}',
                            15,
                            MUTED,
                            False,
                            "rm",
                        )
                    else:
                        txt = "等待采集" if marker < 0 else "本阶段未采集"
                        label(d, (1238, y + 143), txt, 18, MUTED, False, "mm")
                gain_i = np.searchsorted(clock, t + 1.0e-8, side="right") - 1
                show = gain_i >= 0 and t < events["braking"] and t <= clock[-1] + 0.05
                label(d, (26, 718), title, 25, MINT, True)
                label(d, (340, 718), f"{clearance[index]:.1f} mm", 25, TEXT, True)
                label(d, (702, 718), f'{u[gain_i]["gain"]*100:.0f}%' if show else "未使用", 24, TEXT, True)
                label(
                    d,
                    (1002, 718),
                    "按采集时刻显示" if visible else "无",
                    20,
                    BLUE if visible else MUTED,
                    True,
                )
                xp = lambda a: 25 + 1386 * a / total
                d.rounded_rectangle((25, 757, 1411, 763), 3, fill="#345066")
                if t > 0:
                    d.rounded_rectangle((25, 757, xp(t), 763), 3, fill=MINT)
                for txt, stamp in phases:
                    x = xp(stamp)
                    d.ellipse((x - 4, 756, x + 4, 764), fill=GOLD if t >= stamp else MUTED)
                    label(d, (x, 785), txt, 15, TEXT if t >= stamp else MUTED, False, "lm")
                return pic

            for second, num in [(0, 0), (5, 1), (11, 2), (25, 3), (43, 4), (50, 5)]:
                frame(25 * second).save(OUT / f"logs/{stem}_{num}.jpg", quality=90)
            frame(25 * 24).save(media / f"{stem}.jpg", quality=93)
            if preview:
                return
            count = movie(media / f"{stem}.mp4", (frame(i) for i in range(len(poses))), W, H)
            assert count == len(poses)
            save(
                media / f"{stem}.json",
                dict(
                    frames=count,
                    fps=25,
                    events=events,
                    trial=s["case"],
                    duration=total,
                    preview_steps=len(pre["qpos"]),
                    cameras=len(cameras["seq"]),
                    gap_mm=s["all_minimum_gap_mm"],
                ),
            )
            print(count, total)


if __name__ == "__main__":
    ex.closed.sim.scenes.cv2.setNumThreads(1)
    build("--preview" in sys.argv, "--trim" in sys.argv)
