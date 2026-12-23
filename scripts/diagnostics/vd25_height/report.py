"""Write a reviewable offline report from the exact same measurements as the viewer."""

from collections import Counter
from csv import DictReader
import numpy as np
from dashboard import GROUPS, ORDER, LABELS, SUITES
from paths import OUT, read, save, table


def md(head, rows):
    return "\n".join(
        ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * len(head)) + " |"]
        + ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    )


def pc(d, k="height_45_10_pct"):
    return f"{d[k]:.1f}%"


def ct(d):
    return f"{d['done']}/{d['total']}"


def mm(d, k):
    return f"{d[k]:.2f}"


def failures(runs):
    packets = []
    for r in runs:
        if r["done"]:
            continue
        assert not r["contact"] and not r["trip"]
        front = "'front': {'valid': False" in r["reason"]
        rear = "'rear': {'valid': False" in r["reason"]
        assert front != rear and "near" in r["reason"]
        packets.append(
            dict(
                suite=r["suite"],
                condition=r["subset"],
                variant=r["variant"],
                seed=r["seed"],
                t=r["stop_time"],
                cause="前摄近处缺线" if front else "后摄近机身路径不足",
                reason=r["reason"],
                min_gap_mm=r["gap_min"],
                source=r["source"],
                file=r["file"],
            )
        )
    table(OUT / "early_stops.csv", packets)
    return packets


def field():
    with (OUT / "field_trim2.csv").open(encoding="utf-8-sig") as f:
        entries = list(DictReader(f))
    work = [r for r in entries if r["phase"] == "tracking"]
    ready = [r for r in entries if r["phase"] == "ready" and r["release"] == "R5R"]
    last = [r for r in work if r["release"] == "R5R"]
    arcs = [float(r["arc90"]) for r in last if r["new_reject"] == "end outline mismatch"]
    desc = read(OUT / "field_trim2.json")
    assert len(work) == desc["tracking"] and all(r["eligible"] == "False" for r in work)
    reasons = Counter(r["new_reject"] for r in last)
    h = [int(r["visible"]) for r in ready]
    out = dict(
        **desc, r5r_reasons=reasons, ready_visible=[min(h), max(h)], arc_median=float(np.median(arcs))
    )
    save(OUT / "replay_summary.json", out)
    return out


def main():
    results = read(OUT / "results.json")
    a = read(OUT / "audit.json")
    assert results["summary"] == a
    r = results["rows"]
    f = failures(r)
    for p in f:
        assert p["condition"] in GROUPS
    d = a["studies"]
    active = d["primary"]["trim2"]["all"]
    base = d["primary"]["depth1"]["all"]
    pair = a["pairs"]["primary/depth1/trim2"]
    test = a["pairs"]["reserved/depth1/trim2"]
    q = test["height_45_10_pct"]
    tf = active["thresholds"]
    summary = field()
    arch = a["archive"]
    models = a["models"]["trim2"]
    versions = []
    for tag, title in LABELS.items():
        x = d["primary"][tag]["all"]
        versions.append(
            [
                f"{title} {tag}",
                ct(x),
                pc(x),
                pc(x, "first8_pct"),
                pc(x, "steady_height_pct"),
                mm(x, "steady_std"),
                mm(x, "p95_mm"),
                pc(x, "simultaneous_pct"),
                x["completed80"],
            ]
        )
    by_group = []
    for g in ORDER:
        l, x = [d["primary"][tag]["groups"][g] for tag in ("depth1", "trim2")]
        by_group.append(
            [
                GROUPS[g],
                ct(x),
                x["enabled"],
                pc(l),
                pc(x),
                mm(x, "steady_height"),
                mm(x, "p95_mm"),
                pc(x, "simultaneous_pct"),
                x["completed80"],
            ]
        )
    extra = []
    for name in ("reserved", "geometry", "heldout", "duration", "rim", "hard", "bias", "edges"):
        for k, x in d[name]["trim2"]["groups"].items():
            extra.append(
                [
                    SUITES[name],
                    GROUPS[k],
                    ct(x),
                    x["enabled"],
                    f"{x['up']} / {x['down']}",
                    pc(x),
                    pc(x, "simultaneous_pct"),
                    mm(x, "p95_mm"),
                    mm(x, "minimum"),
                ]
            )
    failures_trim = [
        [SUITES[p["suite"]], GROUPS[p["condition"]], p["seed"], f"{p['t']:.3f}", p["cause"]]
        for p in f
        if p["variant"] == "trim2"
    ]
    views = read(OUT / "framing.json")["groups"]
    angles = []

    def triple(sets, op):
        return " / ".join(str(op(sets[key])) for key in ("same", "view15", "view30"))

    for k, sets in views.items():
        angles.append(
            [
                GROUPS[k],
                triple(sets, lambda v: v["done"]),
                triple(sets, lambda v: v["enabled"]),
                triple(sets, lambda v: f"{100*v['path_p50']:.1f}"),
                triple(sets, pc),
            ]
        )
    z = read(OUT / "segments.json")["duration"]
    time_rows = [[k, pc(x, "height_pct"), pc(z["trim2"][k], "height_pct")] for k, x in z["depth1"].items()]
    assert [sum(g[k]["done"] for g in views.values()) for k in ["same", "view15", "view30"]] == [58, 57, 55]
    assert active["done"] == 98 and active["contact"] == 0 and not active["rapid"]
    back = a["reference_checks"]["trim2"]
    assert back["line1"] >= 120 and back["trim2"] == 10
    optics = read(OUT / "optics_review.json")
    c = optics["contour"]
    fd = optics["sensitivity"]
    defs = fd["nominal_last"]
    v = optics["full"]
    table_opt = []
    for key, row in v.items():
        table_opt.append(
            [
                optics["titles"][key],
                ct(row),
                row["enabled"],
                pc(row, "pass_pct"),
                pc(row),
                pc(row, "pooled_h"),
                pc(row, "simultaneous_pct"),
                mm(row, "minimum"),
                row["contact"],
            ]
        )
    opt_pairs = []
    for k in ("refine_defocus", "refine_combined"):
        pp = optics["pairs"][k]
        delta = pp["height_45_10_pct"]
        opt_pairs.append(
            [
                optics["titles"][k],
                pp["matched"],
                delta["positive"],
                delta["unchanged"],
                delta["negative"],
                f"{delta['q50']:+.1f}",
            ]
        )
    small = read(OUT / "trim_challenges.json")
    assert len(small) == 68 and not any(g["down"] for g in small)
    doc = f"""# VD25 双闭环高度反馈验证

2026-12-23 · B2 + Z1 · 离线候选 trim2 · 原实机版本未变更

[交互看板](index.html) · [完整流程 51.68 秒](media/trim2_cycle.mp4) · [偏低安装对照](media/trim2_lift_04.mp4) · [常规左弯](media/trim2_04.mp4) · [直线](media/trim2_00.mp4) · [旧实机后摄和深度](media/rear_replay.mp4)

## 结论

**保留 trim2 做仿真候选。现在缺少可信的实机管口高度测量，不建议据此下调实机枪口。** 主测试 100 次，{active['done']} 次走完，{active['completed80']} 次走完且高度达标帧达到 80%。在同样 98 个完成局中，{pair['height_45_10_pct']['positive']} 局高度改善，{pair['height_45_10_pct']['unchanged']} 局持平。未发生仿真管体触地，流程内最小净空 {active['minimum']:.1f} mm。

- **始终对准目标高度仍然困难。** 完成局的高度达标帧中位数由 {pc(base)} 升到 {pc(active)}，高度、横偏、速度同帧达标由 {pc(base,"simultaneous_pct")} 升到 {pc(active,"simultaneous_pct")}。2.4–8 秒的起步段仍只有 {pc(active,'first8_pct')}，接管满 8 秒后为 {pc(active,'steady_height_pct')}。
- **看不到管口时保留原高度策略。** 高位组 10 次均走完，10 次高度达标帧都为零，稳定段管口离地中位数为 {d['primary']['trim2']['groups']['shorter']['steady_height']:.1f} mm。5 段旧实机录像共 {summary['n']} 帧，其中 {summary['tracking']} 帧处在行走阶段，符合辅助高度测量要求的有 {summary['qualified']} 帧。
- **其他指标有取舍。** 横偏 P95 从 {base['p95_mm']:.2f} 到 {active['p95_mm']:.2f} mm，刹停俯仰峰峰值从 {base['brake_pitch_pp']:.2f}° 到 {active['brake_pitch_pp']:.2f}°，支撑脚滑移从 {base['slip_mm_per_m']:.3f} 到 {active['slip_mm_per_m']:.3f} mm/m。现有数据不能说明实机蹭地或高频踏步已经解决。

[主测试逐局图](media/trials.png) · [误差阈值图](media/tracking_thresholds.png) · [逐局明细](results.csv) · [分组结果](conditions.csv) · [提前停车原始原因](early_stops.csv)

## 通过条件与测量

1. **完成流程**要求从趴姿起立、展臂、通过视觉检查并接管，到计划时刻才由模拟按键 X 停车，未提前停止、无保护跳闸或管体触地，完成刹停、收臂和趴下。主测试行走 18 秒，另设 60 秒长测。这里按时间停车，没有考查自动寻找裂缝终点。
2. **高度达标**按仿真圆柱管口下缘离地 35–55 mm 计算。走完且至少 80% 帧落在该范围是本次附加对照条件。**三项同时达标**还要求同一帧绝对横偏 ≤20 mm，切向速度 0.15–0.25 m/s。未考查出料、喷口开关或灌缝质量。
3. **计分区间**从接管后 2.4 秒起到实际或计划停止中较早者前 0.01 秒，100 Hz，包含起步下降。横偏以喷口同一世界 x 对应的真实中心线 y 计算，切速用位置差分投影到曲线切向。单列的横偏 P95 沿用控制时钟自第 2 秒起的口径。图中轨迹取 25 Hz 显示，原始统计不降采样。
4. **分母**按完成局逐局算比例再取中位数，得到 {pc(active)}。汇总 100 局全部 {active['frames']:,} 个有效采样点，含提前停车前的数据，高度达标 {pc(active,'pooled_h')}，偏高 {pc(tf,'high')}，偏低 {pc(tf,'low')}，三项同时达标 {pc(active,'pooled_joint')}。把停车后缺失的时间都视为未达标，高度为 {pc(active,'planned_h_min')}。改按喷口首次前进到的新 x 区间加权，完成局中位数为 {pc(active,'height_by_x_pct')}。
5. 仿真管体和路面真值仅用于事后评分。另在早期 54 局抽查 {a['geometry']['poses']:,} 个姿态，每个圆口取 512 点独立复算，最低点最大差 {a['geometry']['rim_max_mm']:.6f} mm。此项校验几何算法，实机枪口尺寸和距离精度仍待核实。[几何校验](geometry_check.csv)

## 独立复算

[新版主测试采样表](raw_samples/primary/trim2.csv) · [原版主测试采样表](raw_samples/primary/depth1.csv) · [分组采样表索引](samples.csv) · [复算结果](sample_audit.json)

每行保留工况、种子、接管后毫秒数、管口最低点离地 mm、带符号横偏 mm 和沿线速度 m/s。不同测试集或版本中同一种子可能重复。按测试集、版本、工况、种子四项关联逐局记录。复算程序只读表格和汇总，无需 MuJoCo 或模型权重。计分表只包含工作区间，流程检查和最小净空另取完整运行日志。原始目录字段用于在工作区定位日志。

## 五个版本各 100 次

每行各工况和路线一一配对。标准差取接管满 8 秒后的高度波动。末列统计走完且全计分段高度达标帧占比至少 80% 的局数。

{md(['版本','完成','高度','2.4–8 秒','8 秒后','标准差 mm','横偏 P95 mm','三项同帧','≥80% 局'],versions)}

原后摄辅助和新版各自的中位数相差 {active['height_45_10_pct']-base['height_45_10_pct']:.1f} 个百分点，同一条件逐对相减的中位数为 {pair['height_45_10_pct']['q50']:.1f} 个百分点。新版稳定段高度波动在 {pair['steady_std']['negative']} 对中下降，{pair['steady_std']['positive']} 对上升，{pair['steady_std']['unchanged']} 对持平。

## 哪些工况更难

每档 10 次。横移单位为 mm，表中离地取 8 秒后中位数。安装变化只用于仿真，固定枪长 1.1 m，夹持点到喷口标称 0.75 m。近期安装取估计参数，未现场标定。

{md(['工况','完成','辅助启用局','原高度达标','新高度达标','离地 mm','横偏 P95 mm','三项同帧','≥80% 局'],by_group)}

主测试复用种子 2564–2573，新路线使用 7140–7149，急弯大偏角使用 8210–8219。急弯组起步偏移约 8–12 cm、航向偏差约 4–6°。在主测试里，五版均于 8210、8211 提前停车，均为前摄近处缺少连续线，彼时后摄有效。

## 新组合和延迟

固定候选参数后，另取 65710–65739 共 30 组，联合改变夹持点、枪重、角度、相机位置、路线、起始偏移和 Z1 延迟。trim2 完成 {ct(d['reserved']['trim2']['all'])}，depth1 完成 {ct(d['reserved']['depth1']['all'])}。两者共同完成的 {test['matched']} 局中，{q['positive']} 局改善，{q['unchanged']} 局持平，{q['negative']} 局下降。新组合中偏高的一组仍然最弱。每档仅 10 次，{len(r):,} 条跨版本记录中部分路线和种子重复，不能合并估计独立成功概率。[预设参数](reserved_plan.json)

相机每 300 ms 采集一次，模拟交付延迟 350 ms。Z1 延迟测试仅改变接管后机械臂指令的排队时长，每档复用相同 10 条路线。60 秒组采用 120 ms 条件，底盘 x 向行程中位数 {d['duration']['trim2']['all']['body_travel_x']:.2f} m，10 次都完成。下面的时段从接管时计，单位为秒。[分时段明细](segments.csv)

{md(['时段','原高度达标','新高度达标'],time_rows)}

## 辅助深度、安装变化和故障

下表各组使用 trim2。启用指整局出现过后摄辅助修正，抬升和下调仅统计额外微调。主视觉工作正常时可单独对辅助测量加噪。干扰固定在图像或时间戳上，系统偏差沿深度方向施加。

{md(['测试','工况','完成','启用局','抬升 / 下调局','高度','三项同帧','横偏 P95 mm','最小净空 mm'],extra)}

- 只中断辅助深度第 40–52 帧，约 3.9 秒。常规组 10 次撤回辅助并恢复。偏低安装左弯 2568 在辅助恢复后，第 60 帧后摄路径近端检查失败，15.078 秒停车。两种检查独立，不能把失败直接归因于深度中断。
- 1.5 mm 噪声叠加 15% 孔洞时仍有可用观测。稍高安装叠加 +10 mm 系统偏差时，6 次曾启用常规修正，整组高度达标帧中位数降到 0%。**能通过测量检查仍可能存在偏差。**
- 主视觉保护另测 8 项。静态无深度、机身或手臂未静止、状态过期、复核失败共 5 项均拒绝接管。运动中深度丢失、错位或相机重置均触发停车并回到趴姿。[保护日志](fault_checks.csv)
- 另用 4 段各 60 帧的固定图像做 17 种输入变化，共 68 次回放，没有触发额外下调。图像被反复使用，这批不计入闭环行走。[辅助测量回放](trim_challenges.csv)

## 后摄取景

每格从左到右为原角度、视轴向原画面上方旋转 1.5°、旋转 3°。原角度复用同条件 60 次，另两档各独立重新渲染 60 次。后摄路径按有效帧先取单局中位数，再取组中位数。

{md(['工况','完成局','辅助启用局','后摄路径 cm','高度达标'],angles)}

总完成数依次为 58、57、55。偏高组合有改善，常规组可见地面路径变短。极端高位各档均未启用辅助，单靠调整取景解决不了这个问题。这里的旋转相对仿真安装定义，不建议直接用作实机调节量。[画面对照](media/framing.png) · [取景明细](framing.csv)

## 提前停车明细

仅列 trim2。辅助深度测试与主视觉主动故障测试分开计数。下列每个实际停车均算流程失败。

{md(['测试','工况','种子','接管后秒数','直接原因'],failures_trim)}

## 把实机录像的光学特征带入仿真

从 R5R 中取 29 帧有纸套轮廓的图像。白纸区域有效深度率中位数为 {100*optics['library']['fraction'][1]:.1f}%。按纸套相对高度、每行宽度映射空洞。另用两侧亮度从 10% 到 90% 的上升距离估算等效高斯模糊宽度，中位数 σ = {optics['library']['sigma'][1]:.2f} px。这里只模拟两个图像因素，循环使用旧帧的空洞形状和边缘宽度，没有移植实机的几何坐标、原深度值或控制指令。

每行分别取常规、近期和偏低安装各 10 次。清晰基准复用原始主测试，其余 210 次单独仿真。等量打乱把同一输入图中的缺测点随机重排，闭环走出不同姿态后观测也会变化。单帧通过是可参加连续性检查的占比。局部亮度处理是附加对照，仅改变模糊画面的辅助轮廓提取，控制器、验收门限、主视觉和训练参数保持原样。

{md(['画面条件','完成','启用局','单帧通过','高度','全部帧高度','三项同帧','最小净空 mm','触地局'],table_opt)}

对同一个种子，在相同扰动类型下比较新旧轮廓算法。下表变化量取共同完成局的逐对差值中位数。

{md(['附加处理','共同完成','改善','持平','下降','高度变化百分点'],opt_pairs)}

模糊与空洞叠加时，先按版本取中位数再相减为 +14.5 个百分点。逐对相减再取中位数为 +3.4 个百分点，更能反映同一场景的典型变化。偏低安装的 2564 号种子由 69.0% 变为 68.7%。两种算法在此条件下都未达到清晰画面水平。

清晰组 {optics['clean_same']} 对的关节指令、足端、管口、控制输入和辅助测量逐样本相同。保存了完整姿态的 {optics['full_pose']} 对也逐样本一致。局部亮度的候选规则参考了常规和近期安装的固定画面，属于探索性对照。旧实机回放仍只有 {c['local_eligible']}/{c['field_frames']} 帧满足测量检查，不能把仿真收益代入实机。

[光学特征](optics.csv) · [逐局记录](optical_pairs.csv) · [配对明细](optics_review.json)

## 旧实机录像能证明什么

![白纸下缘与圆口拟合](media/contours.png)

图中绿色为白纸边缘，黄色为用深度拟合圆管后投影的下缘。另取 8,192 个圆周点复算投影。R5R 可拟合的 23 帧里，{c['short_left']} 帧左侧白纸轮廓比投影高出 2.5 像素以上。左右各取外侧五分之一的列，先在每帧内取差值中位数，再取各帧中位数。左侧偏高 {-c['median']['left']:.1f} px，中部偏差为 {c['median']['middle']:.1f} px，右侧偏高 {-c['median']['right']:.1f} px。画面只能说明轮廓不符，无法区分纸套形状、配准、安装形变和真实枪口位置。

**只放宽轮廓门限仍不够。** 23 帧里另有 {defs['below22']} 帧的高度估计低于 22 mm，完整满足其余单帧检查的只有 {defs['arc_only']} 帧。将模型外径按 50–62 mm 每 2 mm 一档、亮度阈值相对背景加 8–28 个灰度级每 4 一档，共 {fd['hypotheses']} 种假设，逐档重放相同 82 帧。每档最多 {fd['most_pass']} 帧通过，最长连续 {fd['longest']} 帧，均未启用修正。此处没有估计实物直径，更没有调整实机参数。[轮廓逐帧](contour_checks.csv) · [敏感性分析](sensitivity.csv) · [逐帧读数](sensitivity_frames.csv)

- R5R 展臂就绪 30 帧，画面顶部的纸套可见高度为 {summary['ready_visible'][0]}–{summary['ready_visible'][1]} px，低于 27 px 要求。行走 33 帧里，23 帧可以拟合圆柱，但管口下缘轮廓第 90 百分位偏差的中位数为 {summary['arc_median']:.2f} px，门限为 2.5 px。其余 5 帧有深度空洞、4 帧轮廓不全、1 帧轴向不一致。[原图](media/rear_examples.png) · [逐帧复核](field_trim2.csv)
- 另外直接读取纸套末端表面相对地面的深度。R5R 有 28 帧样本足够，21 帧在内缩 4 和 7 像素时低位读数都小于 35 mm。该值受纸套边缘、遮挡、深度噪声和配准误差影响。仿真 156 帧中内缩 4 像素的表面读数与真实下缘相差约 16 mm，不能将这个差值照搬到实机。无法从这些旧录像判定真实净空或接触。[采样示意](media/surface.png) · [表面数据](surface.csv)
- 另将旧帧作为固定外部输入做 15 对重放。仅抑制起伏的 hold1 使模型估计的高度标准差由 18.39 降到 17.91 mm，最低净空由 40.22 降到 37.26 mm。固定帧不会跟随机械臂动作更新，此项只作诊断。[固定输入对照](fixed_replay.csv) · [抑制起伏录像](media/hold1_04.mp4)
- 实机验证还需要同步的真实枪口下缘距离参考，核对纸套末端和出料口之间的偏移。先确认测量可靠性，避免只靠降低置信门限换取更多启用帧。实机部署、KP、KD 和原视觉保护均未修改。

## 训练与隔离

保留原双分支和速度、横向反馈，冻结腿部输出层。用随机控制延迟、姿态和观测扰动训练 20 个 Z1 修正系数，88 代共 {a['training']['steady1']['params']['steps']:,} 个仿真步，选取第 80 代。trim2 复用 trim1 的网络，额外调整抬升时的切换条件。相对于两组高度控制参数差，额外抬升最多 24%，额外下调最多 32%，这些比例不能换算成关节角或毫米指令。控制器使用 IMU、关节编码器和图像，地面配准、时戳、轮廓与管径均需通过检查。常规修正至少 3 个连续独立采集帧，额外微调需 6 帧。无有效测量时限速撤销。

对 {models['samples']:,} 组相同输入做 {models['interventions']:,} 次干预比较，12 路腿部输出完全一致。闭环中机械臂仍会通过机身动力学影响步态。另有 {back['line1']} 局辅助未启用时与 line1 比较，{back['trim2']} 局与同安装未扰动 trim2 比较，相关关节指令、足端和管口轨迹逐样本一致。[回退核对](identical.csv)

本地复核了旧版本 {arch['legacy_files']} 个文件、离线基准 {arch['candidate_files']} 个文件和归档校验值。未同步板载，未启动运动。结果局限于本次刚性管模型、路面与仿真时钟。没有覆盖实际枪管弹性、真实载荷分布、坡地、断缝或实机照明变化。

[汇总与校验](audit.json) · [全部逐局数据](results.json) · [测量回放汇总](replay_summary.json)
"""
    (OUT / "REPORT.md").write_text(doc, encoding="utf-8")
    print("report", len(r), "rows", len(f), "early stops", summary)


if __name__ == "__main__":
    main()
