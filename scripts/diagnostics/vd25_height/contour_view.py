"""Compare the fitted rim outline with the last observed white pixel.

Offline projection audit uses dense 3D circle sampling instead of the analytic
conic in sleeve.py. The logged ground and actual camera frames stay unchanged.
"""

from collections import Counter
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from paths import OUT, save, table
from sensitivity import captures, single
from focus_probe import data
from check_rim import observed
from outline import Extended
from assist import reject
from local_mask import correct
from rim_sensor import paper, RADIUS
from field_view import DARK, PANEL, TEXT, MUTED, MINT, GOLD, BLUE, label


def projected(row, meta, system, image):
    K = np.asarray(meta["intrinsic_matrix"])
    H = np.asarray(meta["T_base_camera"])
    _, edge = paper(image)
    tip, axis0 = system.pose(meta)
    centre = tip + row["vector_mm"] * 0.001
    a = H[:3, :3].T @ axis0
    b = H[:3, :3].T @ (centre - H[:3, 3])
    # The measured axis can differ from the encoder axis. Record the fitted
    # axis during inspection to ensure a like-for-like projection.
    ax = row["optical_axis"]
    assert abs(np.linalg.norm(ax) - 1) < 1.0e-6 and a @ ax > 0.97
    e1 = np.cross(ax, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax, e1)
    theta = np.linspace(0.0, 2 * np.pi, 8192, endpoint=False)[:, None]
    cloud = b + RADIUS * (np.cos(theta) * e1 + np.sin(theta) * e2)
    uv = cloud @ K.T
    u, v = (uv[:, :2] / uv[:, 2:3]).T
    left = u.argmin()
    u = np.roll(u, -left)
    v = np.roll(v, -left)
    right = u.argmax()
    col0 = K[0] @ b / b[2]
    rad = 0.8 * K[0, 0] * RADIUS / b[2]
    cols = np.arange(int(np.ceil(col0 - rad)), int(np.floor(col0 + rad)) + 1)
    bottom = np.maximum(
        np.interp(cols, u[: right + 1], v[: right + 1]),
        np.interp(cols, u[: right - 1 : -1], v[: right - 1 : -1]),
    )
    region, _ = paper(image)
    x = cols - 120
    obs = np.max((np.arange(len(region))[:, None] + 0.5) * region[:, x], axis=0)
    error = obs - bottom
    pos = (cols - col0) / rad
    off = np.percentile(abs(error), 90)
    np.testing.assert_allclose(off, row["arc90"], atol=2.0e-4, rtol=0.0)
    args = dict(
        edge=edge,
        centre=col0 - 120,
        arc90=off,
        left=float(np.median(error[pos < -0.6])),
        right=float(np.median(error[pos > 0.6])),
        middle=float(np.median(error[abs(pos) < 0.25])),
        n=len(x),
        short=int((error < -2.5).sum()),
        long=int((error > 2.5).sum()),
    )
    return args, dict(x=x, obs=obs, proj=bottom, gap=error)


def inspect(model, m, plane, image, z, refine):
    import sleeve
    from unittest.mock import patch

    old = sleeve.fit_cylinder
    result = {}

    def audit(*a, **kw):
        out = old(*a, **kw)
        result["optical_axis"] = out[1].copy()
        return out

    view, decision = correct(image) if refine else (image, "original")
    with patch.object(sleeve, "fit_cylinder", audit):
        r = observed(model, m, plane, view, z)
    r.update(result)
    info = dict(refined=refine, operation=decision, valid=r["valid"], why=reject(r), eligible=not reject(r))
    plot = None
    if r["valid"]:
        x, plot = projected(r, m, model, view)
        info.update(x, rim_mm=r["rim_mm"], **single(r))
    return info, plot


def tile(im, x, y, dst, info, trace):
    col, edge = info["centre"], info["edge"]
    start, top = round(col) - 48, max(0, edge - 42)
    rgb = im[top : top + 58, start : start + 96, ::-1]
    canvas = Image.fromarray(rgb).resize(
        (384, 232), Image.Resampling.NEAREST if hasattr(Image, "Resampling") else Image.NEAREST
    )
    d = ImageDraw.Draw(canvas)
    for name, c in [("proj", GOLD), ("obs", MINT)]:
        pts = [((i - start + 0.5) * 4, (j - top + 0.5) * 4) for i, j in zip(trace["x"], trace[name])]
        d.line(pts, fill=c, width=3)
    dst.paste(canvas, (x, y))


def render(examples):
    canvas = Image.new("RGB", (1360, 984), DARK)
    d = ImageDraw.Draw(canvas)
    label(d, (38, 41), "管口下缘在画面中哪里对不上？", 31, TEXT, True)
    label(d, (1322, 42), "后摄局部放大 4 倍", 18, BLUE, True, "rm")
    d.line((40, 92, 90, 92), MINT, 4)
    label(d, (105, 92), "识别出的白纸下缘", 19, TEXT)
    d.line((350, 92, 400, 92), GOLD, 4)
    label(d, (415, 92), "用深度拟合的圆口投影", 19, TEXT)
    label(d, (1320, 92), "P90 为各列边缘绝对差的第 90 百分位，门限 2.5 px", 17, MUTED, False, "rm")
    for i, (name, im, info, trace) in enumerate(examples):
        x = 33 + (i % 3) * 435
        y = 136 + (i // 3) * 363
        d.rounded_rectangle((x, y, x + 422, y + 342), 12, fill=PANEL)
        label(d, (x + 19, y + 30), name, 20, TEXT, True)
        tile(im, x + 19, y + 60, canvas, info, trace)
        label(
            d,
            (x + 18, y + 315),
            f"P90  {info['arc90']:.2f} px",
            19,
            GOLD if not info["arc_ok"] else MINT,
            True,
        )
        label(
            d, (x + 402, y + 315), "单帧通过" if info["eligible"] else "测量未通过", 18, MUTED, False, "rm"
        )
    label(
        d,
        (37, 890),
        "上排使用旧实机 R5R 同期 RGB-D。下排为同一张仿真图像的三种处理，观察边缘在黑线附近的变化。",
        19,
        TEXT,
    )
    label(
        d,
        (37, 933),
        "两条线只比较白纸轮廓和假定的圆口模型。即使看起来重合，也需要深度、位置和连续性检查。",
        18,
        MUTED,
    )
    canvas.save(OUT / "media/contours.png")
    canvas.resize((850, 615)).save(OUT / "logs/contours.png")


def main():
    model = Extended()
    results = []
    real = {}
    for r, m, plane, im, z in captures():
        for method in (False, True):
            info, plot = inspect(model, m, plane, im, z, method)
            if not method:
                assert info["why"] == r["new_reject"]
            results.append(dict(run=r["run"], release=r["release"], seq=r["seq"], **info))
            if r["release"] == "R5R" and not method and plot is not None:
                real[r["seq"]] = (f"R5R  第 {r['seq']} 帧", im, info, plot)
    seqs = (172, 176, 184)
    examples = [real[k] for k in seqs]
    first = list(data("end", "normal"))
    blur = list(data("end", "defocus"))
    # Find a matched example showing the specific outline rejection.
    for clean, disturbed in zip(first[20:], blur[20:]):
        a = []
        for name, case, refine in [
            ("清晰仿真", clean, False),
            ("模拟边缘模糊", disturbed, False),
            ("模糊后使用局部亮度", disturbed, True),
        ]:
            m, plane, im, z, _ = case
            row, trace = inspect(model, m, plane, im, z, refine)
            a.append((name, im, row, trace))
        if (
            a[0][2]["eligible"]
            and a[1][2]["why"] == "end outline mismatch"
            and a[1][2]["arc90"] > 3
            and a[2][2]["eligible"]
        ):
            examples.extend(a)
            break
    assert len(examples) == 6
    render(examples)
    table(OUT / "contour_checks.csv", results)
    formal = [f for f in results if f["release"] == "R5R" and f["valid"] and not f["refined"]]
    local = [f for f in results if f["refined"]]
    stats = dict(
        formal=len(formal),
        field_frames=len(local),
        local_eligible=sum(r["eligible"] for r in local),
        local_reasons=dict(Counter(r["why"] for r in local)),
        local_attempts=sum(r["operation"] == "refined" for r in local),
        samples=sum(r["n"] for r in formal),
        short_left=sum(r["left"] < -2.5 for r in formal),
        short_right=sum(r["right"] < -2.5 for r in formal),
        short=sum(r["short"] for r in formal),
        long=sum(r["long"] for r in formal),
        median={k: float(np.median([r[k] for r in formal])) for k in ("left", "middle", "right")},
        sim_example_seq=m["sequence"],
    )
    print(stats)
    save(OUT / "contour_checks.json", stats)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    main()
