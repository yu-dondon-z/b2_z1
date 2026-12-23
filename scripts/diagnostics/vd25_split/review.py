"""Generate an offline, relative-link Chinese report and dashboard from verified CSV sources."""

from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import unquote
import json
import numpy as np
from quality import trajectory
from scores import read, WORK, m

MOVIES = [
    (
        "compare_04",
        "左弯对比",
        4,
        ("r5s", "line1"),
        "同一条左弯，腿部延迟 16 ms。速度不同，同一时刻所在位置会有差异。",
    ),
    ("compare_00", "直线对比", 0, ("r5s", "line1"), "直线，腿部延迟 0 ms。高度和速度都来自仿真轨迹。"),
    (
        "line1_04",
        "速度开关",
        4,
        ("line1_off", "line1"),
        "同一组网络权重。两边都开线位反馈，只有右侧增加沿线速度反馈。",
    ),
    (
        "depth1_00",
        "高度修正",
        0,
        ("line1", "depth1"),
        "右侧收集连续 6 帧可靠深度后才下调高度。估计来自后摄，图中离地值来自仿真。",
    ),
]
LABELS = {"r5s": "R5S", "line1": "双闭环", "line1_off": "关闭速度反馈", "depth1": "后摄辅助"}
TITLES = {
    "es1": "双分支迁移",
    "es2": "步态与跟线",
    "speed1": "沿线速度反馈",
    "speed2": "联合调节与噪声训练",
    "line1": "线位与高度反馈",
    "h45": "高度优先对照",
}


def waveform(p):
    t, v, tan, c = trajectory(p)
    assert len(t) > 1800
    road = m.OUT / "arm_observation/closed/plus" / p.name / "ground.npy"
    x, y = c["tip"][:1800, :2].T
    diff = abs(y - np.interp(x, *np.load(road).T)) * 1.0e3
    return dict(
        v=v[:1800].round(4).tolist(), z=(1000 * c["gap"][:1800]).round(2).tolist(), e=diff.round(2).tolist()
    )


def thin(r):
    fields = (
        "seed",
        "case",
        "road",
        "file",
        "group_name",
        "yaw_deg",
        "stop_time",
        "done",
        "p95_mm",
        "gap_min",
        "rim_median_mm",
    )
    d = {k: r[k] for k in fields}
    if not r["done"]:
        d["reason"] = (
            "前摄近处线段不足"
            if "front continuation lacks near row support" in r["vision_error"]
            else (
                "前摄近处未找到连通线段"
                if "front seam has no reachable near-ground component" in r["vision_error"]
                else "原控制器提前停止"
            )
        )
    else:
        d["reason"] = ""
    assert (WORK / d["file"] / "summary.json").exists()
    assert "<" not in d["file"] and '"' not in d["file"]
    return d


def payload(s, d, a, b):
    sets = {
        "r5s": a["r5s_100"],
        "line1": a["line1_100"],
        "depth1": b["primary"],
        "line1_off": a["factorial_40"],
    }
    clips = []
    for key, title, index, sides, note in MOVIES:
        trace = []
        for tag in sides:
            (r,) = [
                r
                for r in sets[tag]
                if r["model"] == "end"
                and r["group"] == "offset_+0"
                and r["case"] == index
                and r["variant"] == tag
            ]
            trace.append(waveform(WORK / r["file"]))
        clips.append(dict(key=key, title=title, sides=[LABELS[k] for k in sides], trace=trace, note=note))
    return dict(
        s=s,
        d=d,
        clips=clips,
        data={k: [thin(r) for r in rows] for k, rows in sets.items() if k != "line1_off"},
    )


def both(r):
    return f"{r['done']}/{r['total']}"


def row(title, r):
    return (
        f"| {title} | {both(r)} | {r['contact']} | {r['p95_mm']:.1f} | {r['tcp_mean']:.4f} | "
        f"{r['tcp_std']:.4f} | {r['rim_median_mm']:.1f} | {r['height_45_10_pct']:.1f}% | {r['gap_min']:.1f} |"
    )


HEAD = """| 版本或场景 | 完成 | 触地局 | 喷嘴横偏 P95 mm | 沿线均速 m/s | 速度标准差 m/s | 离地中位 mm | 高度达标帧 | 最小净空 mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|"""


def report(s, d, a, b):
    paired = s["paired"]
    before = paired["r5s"]
    after = paired["line1"]
    first = s["groups"][0]
    regular = first["line1"]
    enabled = d["groups"][0]
    hi = s["height"]["end"]
    low = s["height"]["longer"]
    field = d["field"]
    training = s["training"]
    failure = [r for r in a["line1_100"] if not r["done"]]
    assert [r["seed"] for r in failure] == [8210, 8211]
    assert all(
        "front continuation lacks near row support" in r["vision_error"]
        and "'rear': {'valid': True" in r["vision_error"]
        for r in failure
    )
    assert all(r["finished"] for r in failure)
    stage_rows = "\n".join(
        f"| {TITLES[r['name']]} | [{r['name']}](training/{r['name']}/settings.json) | {r['rounds']} | {r['chosen']} | {r['transitions']:,} |"
        for r in training
    )
    failed = "\n".join(
        f"- [种子 {r['seed']}]({r['file']}/summary.json) 起始横偏 {r['offset_m']*1000:+.0f} mm，偏角 {r['yaw_deg']:+.0f}°，在 {r['stop_time']:.3f} s 停止，机身前进 {r['x']:.2f} m。"
        for r in failure
    )
    pairs = [
        ("喷嘴横偏 P95，按时间 / mm", "p95_mm", 1),
        ("喷嘴横偏 P95，同一段 1.6 m / mm", "tip_grid_p95_mm", 1),
        ("底盘横偏 P95，按时间 / mm", "body_p95_mm", 1),
        ("底盘横偏 P95，同一段 1.6 m / mm", "body_grid_p95_mm", 1),
        ("喷嘴沿线均速 / m/s", "tcp_mean", 4),
        ("喷嘴速度标准差 / m/s", "tcp_std", 4),
        ("高度标准差 / mm", "height_std_mm", 2),
        ("对角低位最长时长 / s", "low10", 3),
        ("支撑脚滑移 / mm/m", "slip_mm_per_m", 2),
        ("停车俯仰峰峰值 / °", "brake_pitch_pp", 2),
        ("横偏 ≤20 mm 的帧 / %", "tip_within_20_pct", 1),
        ("速度 0.15–0.25 m/s 的帧 / %", "within50_pct", 1),
        ("离地 35–55 mm 的帧 / %", "height_45_10_pct", 1),
    ]
    pair_table = "\n".join(f"| {label} | {before[k]:.{n}f} | {after[k]:.{n}f} |" for label, k, n in pairs)
    table = "\n".join(row(g["name"], g["line1"]) for g in s["groups"])
    depth_table = "\n".join(row(g["name"], g) for g in d["groups"])
    ablation = "\n".join(
        row(label, s["factorial"][name])
        for label, name in (
            ("全部关闭", "line1_neither"),
            ("仅沿线速度", "line1_noline"),
            ("仅线位和高度", "line1_off"),
            ("两组开启", "line1"),
        )
    )
    slow = s["duration"]
    deep = d["duration"]
    sweep = "\n".join(
        row(f"{name} · {k} ms · 18 s", obj["heldout"][k])
        for k in ("80", "120", "160")
        for name, obj in (("双闭环", s), ("后摄辅助", d))
    )
    stress = "\n".join(
        row(label, d["perturb"][mode])
        for label, mode in (
            ("辅助深度全缺失", "missing"),
            ("时间戳错位 310 ms", "stale"),
            ("噪声与空洞", "noisy"),
            ("行走中暂时缺失", "interrupted"),
        )
    )
    recovered = sum(int(r.get("regained", False)) for r in b["extra"])
    before_outage = sum(int(r.get("previously_active", False)) for r in b["extra"])
    old = s["fixed"]["r5s"]
    rep = s["fixed"]["line1"]
    main = s["line1"]
    check = s["pi_contract"]
    leg = s["wins"]["body_p95_mm"]
    primary = a["line1_100"]
    assert len(set(r["seed"] for r in primary)) == 30
    assert all(not r["rapid_return_chain"] for r in primary + b["primary"])
    (longest,) = [r for r in primary if r["long_low"] >= 1.0]
    assert longest["case"] == 4 and longest["model"] == "lighter"
    assert d["groups"][4]["used"] == 0 and d["groups"][5]["used"] == 0
    assert all(r["done"] for r in a["duration_10"])
    assert s["paired"]["line1"]["total"] == 97
    late = s["groups"][5]["line1"]
    limitations = []
    for r in b["primary"]:
        if not r["done"]:
            limitations.append(f"[{r['seed']}]({r['file']}/summary.json)")
    reasons = "、".join(limitations) or "无"
    return f"""# VD25 的双分支闭环跟踪

[本地看板](index.html) · [左弯对比](review/compare_04.mp4) · [直线对比](review/compare_00.mp4) · [速度开关](review/line1_04.mp4) · [后摄辅助高度修正](review/depth1_00.mp4)

**建议保留 line1 作为离线基准。** 它在 100 次 MuJoCo 仿真中完成 {main['done']} 次，触地 {main['contact']} 次。常规安装离地中位 {regular['rim_median_mm']:.1f} mm，仍比 45 mm 目标高 {regular['rim_median_mm']-45:.1f} mm。后摄辅助版 depth1 能改善仿真高度，历史实机图像尚不足以支撑自动下调。未连接设备、未同步部署包、未启动运动控制。

**怎样算完成**　从趴下开始，通过起立、展臂、视觉检查和策略接管，按计划走满指定时长，收到仿真停止键，期间无提前停止、无保护触发、喷枪无接地，最后完成刹停、收臂并趴下。主测试走 18 秒。另列完成且最低净空 ≥10 mm 的次数。10 mm 是对比线。这些结果仅说明该仿真流程的完成情况，不能代表施工成功率、自动识别终点能力或实机净空。

## 三个版本如何比较

{HEAD}
{row('VD24 · R5S 离线基准',s['r5s'])}
{row('VD25 · 双闭环 line1',main)}
{row('VD25 · 后摄辅助 depth1',d['main'])}

三版完成且净空 ≥10 mm 分别为 {s['r5s']['margin']}/100、{main['margin']}/100、{d['main']['margin']}/100。净空最小值包括全部启动、行走、停车与回收记录。其余连续量先逐局计算，再取完成局中位数。不同版本的完成局不完全相同。

### 只比较两版都完成的 97 组

| 指标 | R5S | line1 |
|---|---:|---:|
{pair_table}

- {s['wins']['p95_mm']['improved']}/97 组的按时间喷嘴横偏 P95 变小，按同一路段比较则有 {s['wins']['tip_grid_p95_mm']['improved']}/97 组变小。速度波动和支撑脚滑移分别有 {s['wins']['tcp_std']['improved']}/97、{s['wins']['slip_mm_per_m']['improved']}/97 组变小。
- **底盘结果随比较窗口变化。** 按时间测，底盘横偏 P95 的中位数增大。左右偏置 90 mm 两组尤其明显。逐对比较有 {leg['improved']}/97 组下降。按相同 1.6 m 路段测，底盘横偏中位数下降。新策略在相同时长内走得更远，两个窗口都保留。
- 逐局核对初始条件、弯道、路面、首帧、质量和延迟。每版 100 局共用 30 个种子，前 8 类各自复用同一组 10 个种子，常规路线曾用于拟合训练期的视觉近似模型。97/100 与 98/100 只相差一次，不能据此认定可靠性显著提高。
- 低抬脚仍有一个明显个例。[0.8 kg 左弯，种子 2568]({longest['file']}/summary.json) 的对角低位为 {longest['long_low']:.3f} 秒。用仿真足端真实高度复核，约在 2.63–3.69 秒左前、右后两脚均离地不超过 10 mm。这个现象单独不能证明蹭地。

## line1 的 10 类测试

{HEAD}
{table}

两次提前停止时，前摄都报告画面近处缺乏连续线段支持，后摄仍有效。均完成了收臂和趴下。没有改动视觉拒绝规则。

{failed}

[100 次逐局记录](line1_100.csv) · [R5S 逐局记录](r5s_100.csv) · [原始基准目录](../vd24_board/r5s_20261222/REPORT.md)

## 分支、闭环和训练

参考仓库内 VF4 的分支隔离、横向与高度误差积分、沿线速度反馈和真值速度奖励。VF4 对应七轴 AR5，这里使用六轴宇树 Z1。模型从 VD24 权重初始化，在 MuJoCo 用正负成对扰动的进化策略微调有限参数，未执行 Isaac Lab 全参数 PPO 或 AMP 重训。

| 网络 | VF4 | 本次 VD25 |
|---|---|---|
| 腿部 | 66 → 12 | 63 → 512 → 256 → 128 → 12 |
| 机械臂 | 77 → 7 | 81 → 512 → 256 → 128 → 6 |

腿网移除 7 维末端目标，同时屏蔽第 1、5、6 轴的关节位置、关节速度和上次动作在腿网中的直接输入。其他臂关节、IMU、前摄转向以及负载的物理作用仍存在。Z1 保留原有 70 维观测，另加 8 维线位和高度反馈以及 3 维速度反馈。视觉目标、转向策略、原有保护与执行器 KP/KD 配置均沿用离线环境。

训练环境通过离线轨迹拟合相机响应，使用延时的模拟位姿与局部曲线生成近似观测。最终评估重新渲染前后图像、深度并走原视觉算法。策略使用通过检查的后摄切向与目标、IMU、编码器和控制时钟，未把世界坐标真值或接触真值输入网络。真实动力学量用于奖励和评估。

| 阶段 | 参数记录 | 实际代数 | 选用代数 | 有效策略步 |
|---|---|---:|---:|---:|
{stage_rows}

主候选五段训练共 {sum(q['transitions']for q in training[:-1]):,} 个有效策略步，包含评选时未采用的代。h45 为独立对照，depth1 复用已拟合权重。固定验证集用于选代，和后续闭环评估分开。[运行说明与参数](../../scripts/diagnostics/vd25_split/README.md)

## 哪个闭环起作用

相同常规起步、相同模型权重，分别关闭或开启两组新输入，每组 10 次。两组关闭仍保留已训练的双分支和原有视觉控制。全开这一行与上面的常规组复用同一批数据。

{HEAD}
{ablation}

加上线位和高度反馈，横偏 P95 从 38.8 降至 24.6 mm。在线位反馈已开的前提下，速度标准差从 0.0457 降至 0.0432 m/s，同时横偏从 24.2 变为 24.6 mm。R5S 到 VD25 的总改善包含其他训练阶段的贡献。[四组 40 次](factorial_40.csv)

## 高度的代价与后摄辅助

- 常规组采用固定几何估算，line1 实际离地中位数为 {regular['rim_median_mm']:.1f} mm。端面更低时，固定模型高估离地约 {late['gap_est_bias_mm']:.1f} mm。
- 单独提高高度目标权重的 h45 在常规组达到 {hi['rim_median_mm']:.1f} mm，但低枪口组有 **{low['contact']}/10 次触地**，最低 {low['gap_min']:.2f} mm。负数是仿真接触模型的穿入量。该版本排除。[高度对照 20 次](height_20.csv)
- depth1 用后摄深度和 RGB 拟合直径 56 mm 的白色纸套下缘。连续 6 帧符合时间、几何和稳定性条件后，按估计的安装偏差缓慢改变垂直反馈权重。证据丢失则逐步回退。常规组从接管后 2.4 秒起，高度达标帧中位数为 {enabled['height_45_10_pct']:.1f}%，另看第 8 秒以后为 {enabled['steady_height_pct']:.1f}%。后一个窗口排除了观测与过渡时间。
- 旧实机 R5R 的 {field['frames']} 帧里，{field['valid']} 帧通过初步形状拟合，满足全部门槛的最长连续帧数为 {field['max_run']}，未触发下调。纸套、真实出料口的相对位置和实际重量仍未验证。历史日志没有真实离地标签，不能据拟合数值断言真机接地或悬空。
- 100 次里有 {d['main']['used']} 次启用过辅助修正。较早纸套安装组看不到足够的纸套，离地中位数仍为 {d['groups'][4]['rim_median_mm']:.1f} mm。端面更低组保持基准高度。两个组各有 10 次没有启用额外下调。
- **高度达标率提高的同时，整段高度变化也增大了。** 从 2.4 秒起，后摄辅助版高度标准差为 {d['main']['height_std_mm']:.1f} mm，双闭环基准为 {main['height_std_mm']:.1f} mm。辅助版在积累观测后逐步下降，单独统计第 8 秒以后，高度标准差为 {d['main']['steady_std_mm']:.1f} mm。全窗口横偏、速度和高度三项同时达标帧占比的完成局中位数为 {d['main']['simultaneous_pct']:.1f}%。
- 后摄辅助版未完成局为 {reasons}。这两次前摄均未找到近地面的可用连通线段。主版本和后摄辅助版各 100 次记录里，连续快速回踩计数均为 0。真机是否还会高频踏地仍需实测。[后摄辅助 100 次](depth1_100.csv) · [逐帧拟合检查](depth_review.csv)

{HEAD}
{depth_table}

### 只扰动纸套深度副本

{HEAD}
{stress}

噪声条件含 15% 空洞和 1.5 mm 标准差的深度噪声。中途缺失覆盖第 40–52 帧，故障前 {before_outage}/10 次有修正，之后 {recovered}/10 次恢复。全缺失和时间戳错位时，逐样本核对机身、足端和喷嘴轨迹与 line1 一致。该组维持地面检测原输入，不能据此推断整台后摄失效仍可行走。[40 次扰动](depth_conditions_40.csv)

## 接管后 Z1 延迟与长时闭环

每档 10 次，用相同额外种子 41940–41949，2 条直线与 8 条交替弯。准备阶段 Z1 延迟 120 ms。接管后的每条指令队列单独记时，见各局 latency.json。相机采集周期 300 ms，固定交付延迟 350 ms，接管后视觉帧龄因重复使用观测而更大。矩阵复用相同路线，不能合并作独立样本。

{HEAD}
{sweep}
{row('双闭环 · 120 ms · 60 s',slow)}
{row('后摄辅助 · 120 ms · 60 s',deep)}

60 秒组的机身 x 方向位移中位数约 {slow['full_path_m']:.2f} m 和 {deep['full_path_m']:.2f} m。line1 在 2.4–18、18–39、39–60 秒的横偏 P95 中位数分别为 {slow['first_lat95']:.1f}、{slow['middle_lat95']:.1f}、{slow['last_lat95']:.1f} mm。depth1 整段同时满足横偏、速度和高度条件的帧中位数为 {deep['simultaneous_pct']:.1f}%。只验证了已列出的路线与离散档位。

[双闭环延迟](heldout_30.csv) · [后摄辅助延迟](depth_heldout_30.csv) · [双闭环长时](duration_10.csv) · [后摄辅助长时](depth_duration_10.csv)

## 复核、历史回放和限制

- 喷嘴横偏从 2.0 秒起，按相同世界 x 坐标的绝对 y 差统计。每局 P95 表示约 95% 的该局采样不超过此值。等路程比较使用从喷嘴 x = −0.60 m 或底盘 x = 0.25 m 起的 321 个等间隔 5 mm 采样点。按首次向前通过该点插值。弯道指标未改作到整条曲线的最短距离。
- 速度与高度达标从 2.4 秒起到计划停下或提前停止前，采用 100 Hz 仿真记录。速度为位置差分在路线切向的投影。line1 的差分速度与独立 MuJoCo 速度平均绝对差的完成局中位数为 {main['derivative_mae']:.4f} m/s。传感器估算速度的绝对误差 P95 中位数为 {main['est_abs95']:.4f} m/s。
- 本次比较使用横偏 ≤20 mm、速度 0.20±0.05 m/s、管口下缘离地 45±10 mm。三项同时达标用同一批 100 Hz 采样。单项横偏使用策略时钟。帧占比不代表整局通过率，未测出料开关、覆盖率、坡道或断缝。
- 对角低位指 2.4–9.37 秒内，任意一对对角脚相对最低脚均不超过 10 mm 的最长连续时长。滑移按支撑力超过 20 N 的稳定接触段累计，排除触地和离地附近两帧，除以底盘前进距离。均为仿真比较，无法确认真机蹭地。
- 取同一段 9.39 秒的 R5R 外部图像记录，按 5 档腿部延迟和 3 档摩擦回放。line1 完成 {both(rep)}，最低净空 {rep['gap_min']:.1f} mm，对角低位中位数从 {old['low10']:.3f} 降至 {rep['low10']:.3f} 秒。固定图像不会随着仿真动作而改变，只有 1 段原始记录。[三模型回放](replay_45.csv)
- 两个候选分别通过 5 组准备阶段拒绝和 3 组行走中保护停止检查。包括静态深度缺失、非静止、反馈过期、复核失败以及行走中深度失效、错位与相机重置。[保护明细](faults_8.csv)
- {check['observations']:,} 组观测逐项干预，新增特征只直接改变 Z1 动作。{check['invalid_tests']:,} 组无效输入回退检查通过。相同关节指令下，快速动力学与原仿真对照 {s['network_check']['ticks']:,} 个物理步，最大状态差为 {s['network_check']['max_state_abs']:.2g}。该项只校验动力学。
- 已核对 R5R 的 {s['integrity']['legacy_files']} 项文件和 R5S 离线包的 {s['integrity']['candidate_files']} 项文件。原始 summary.json 的 release 是载入的 R5S 测试框架。新策略以每局 experiment.json 的标识和 SHA-256 为准。
- [line1 模型说明](models/line1/model.json) · [depth1 模型说明](models/depth1/model.json) · [主测试复核](audit.json) · [深度测试复核](depth_audit.json) · [分支与积分检查](verify_line1.json)

模型需要带状态的新接口，不能直接替换 VD24 单输入权重。当前建议先完成枪口与纸套的相对位置测量，并用有独立高度参照的实机静止数据复核深度估计，再评估是否适合部署。
"""


class Check(HTMLParser):
    def handle_starttag(self, tag, attrs):
        for k, v in attrs:
            if k in ("href", "src", "poster") and v and not v.startswith("#"):
                assert (WORK / unquote(v)).is_file(), v


def main():
    s = read(WORK / "audit.json")
    d = read(WORK / "depth_audit.json")
    a = read(WORK / "table_data.json")
    b = read(WORK / "depth_tables.json")
    text = report(s, d, a, b)
    (WORK / "REPORT.md").write_text(text)
    info = payload(s, d, a, b)
    encoded = json.dumps(info, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    content = Path(__file__).with_name("review.html").read_text().replace("@@DATA@@", encoded)
    Check().feed(content)
    (WORK / "index.html").write_text(content)
    print("built", len(content), len(text))


if __name__ == "__main__":
    main()
