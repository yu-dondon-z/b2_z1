# VD25 · B2 + Z1 起步、弯道与后摄测高仿真

[看运行报告](../../../outputs/vd25_start_20261223/REPORT.md) · [离线看板](../../../outputs/vd25_start_20261223/index.html) · [60 秒行走](../../../outputs/vd25_start_20261223/media/vd25_long.mp4) · [从 VD24 到 VD25 的训练方案](../vd25_split/README.md) · [高度训练](../vd25_height/README.md)

本目录只在 MuJoCo 中评估。VD25 的腿网和机械臂网由之前的训练产生，沿用 `trim1/policy.pt`。上一轮的运行组合叫 `trim2`，本轮保留权重、关节增益与步态保护，比较启动阶段的视觉反馈和图像提取。仿真使用 R5S 的离线环境，现场版本 R5R 独立作为对照。所有相机输入来自本局真实运动状态下渲染的画面，额外干扰在脚本中单独注入。标称枪长 1.1 m，夹持点距出口 0.75 m，质量以 1 kg 为中心变化。这里没有向硬件发送命令的入口。

## 直接查看和复核

在完整克隆的 VD25 分支根目录运行。以下两条命令只需要 Python 标准库，不需要 GPU，也无需准备仿真模型。请不要用 `python -O`，验证过程使用断言。浏览时用系统浏览器打开本地 `outputs/vd25_start_20261223/index.html`，保留同级的 `media`、`samples` 和 `results` 目录。GitHub 文件预览不执行脚本。

```bash
python scripts/diagnostics/vd25_start/verify_release.py
python scripts/diagnostics/vd25_start/recount.py
```

第一条逐项验证发布文件、模型、统计和页面链接。第二条读取所有压缩的 100 Hz 采样表，按时间、阈值和逐局分母复算。若只想复算主测试，可执行 `python scripts/diagnostics/vd25_start/recount.py bend4_primary`。同一个种子可出现在不同安装与延迟工况下。以测试集、版本、组别和试验编号共同定位记录。

## 在干净目录重跑

依赖版本见[根目录说明](../../../README.md)。需要 Linux、MuJoCo 3.2.3、EGL、对应的 Python 环境及 FFmpeg。录像使用 Noto Sans CJK 字体。以下命令以仓库根目录为起点，在同一终端依次运行。留存发布版时请在另一个工作副本中复跑，分析和编码会重新写入本副本的结果文件。

```bash
export MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 R5S_CONTACTS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=2
export R5S_BUNDLE="$PWD/outputs/vd24_board/r5s_20261222/offline/vd24_pc4_20261222_r5s"
export R5S_FFMPEG="$(command -v ffmpeg)"
export VD25_TRIALS="$(mktemp -d)"
python scripts/prepare_vd25.py
cd scripts/diagnostics/vd25_start
python -m unittest test_start
python reproduce.py --extras -j 2
```

最后一步逐局模拟并比对独立复跑记录，输出 7 段 MP4。省略 `--extras` 时只生成前后摄、急弯、枪口、长程和短程 5 段。前 5 段对应 7 份轨迹和 148 个记录文件，可通过 `python reproduce.py --check-only` 单独比对。额外的两段分别对比 R5R 和 VD25 的同一路线、后摄退化前后的同一帧。视频为 1600 × 900、25 fps，场外镜头随 GPU 光照和抗锯齿可能产生细小差别。应先核对控制输入、关节姿态、接触、原始传感器画面和事件。重新编码后的 MP4 哈希可能不同。

## 批量对照与看板

在以上目录沿用环境。完整实验涉及多次配对，需留出数 GB 的试验空间，显存有限可把并发数降到 1。把 `VD25_TRIALS` 指向另一个空目录可独立重建整批记录。脚本复用已有的完整试验并检查代码版本，中途退出的目录需要先保留备查。

```bash
sets="primary edges fresh faults front geometry reserved heldout rim hard bias transfer duration"
python sweep.py trim2,bend3,bend4 $sets -j 4
python sweep.py bend3,bend4 legdelay -j 4
python evaluate.py bend4 $sets legdelay
python export_samples.py bend4 all
python matching.py
python independent.py
python legacy.py --run
python legacy.py --score
python check_clearance.py
python sweep.py bendp6,bendp10 legdelay -j 4 --where reserved_lag00_bendp6 reserved_lag18_bendp6 reserved_lag00_bendp10 reserved_lag18_bendp10
python projection.py
python rear_optics.py -j 3
python sensor_score.py
python single_optics.py -j 3
python sensor_matrix.py
python turn_review.py
```

`bend3` 是带有起步反馈和前摄远段搜索的中间版。`bend4` 额外检查后摄画面下方的连续支撑。前摄始终要求当前画面有线。后摄只在原路径因纵向证据不足被拒绝时检查第 96–471 行的颜色、宽度、深度、连通性与图像底边，之后仍需原流程确认。网络看不到路线真值或场景参数。两种编码器外推只供对照，未纳入候选。

`transfer` 只修改辅助测高所用的局部输入。`rear_optics.py` 和 `single_optics.py` 在配准与识别之前改变后摄原始输入，以同样 60 个场景隔离模糊、纸套深度缺失及两者叠加。所有工况都计入分母，包括因保护停下的试验。

下列复跑只用于检查所列事件，不改变控制策略。录像与足底复跑使用不同目录。比较两个独立环境编码的影片时，可用 `python compare_movies.py /path/to/other/media` 逐帧解码并核对轨迹元数据。可直接用版本库内的模拟诊断文件执行最后三条命令，无需从实机取回文件。

```bash
python footfall.py bend4 edges mid_up 9 edge_interrupted_bend4
python footfall.py bend4 edges mid_up 9 edge_noisy_bend4
python footfall.py bend4 geometry mid_up 9
python footfall.py bend4 reserved center_field 1
python footfall.py bend4 legdelay med_left 8 reserved_lag18_bend4
for tag in trim2 bend3 bend4
do
    python rear_review.py "$tag" noisy
    python rear_review.py "$tag" interrupted
done
python rear_cases.py
python recount.py --save
python overview.py
python check_viewer.py
```

浏览器检查使用本地 Firefox 和 geckodriver，测试视频跳转、工况筛选、曲线、单局定位和窄屏显示。`field_sanity.py`、`clock_alignment.py` 和 `rigid_audit.py --field` 依赖工作站的历史实机档案。仓库只保留汇总及仿真用的分类掩码，未上传原始实机录像和控制日志。旧实机录像没有管口独立测距真值。
