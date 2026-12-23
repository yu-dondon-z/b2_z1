# VD25 · Unitree B2 + Z1 双分支闭环跟踪

本分支保存离线训练方法、导出的权重和 MuJoCo 复现实验。归档的上次实机版本为 [VD24 R5R](https://github.com/yu-dondon-z/rl_sar_b2_z1_v1/tree/VD24)。VD25 没有实机入口，禁止把这里的权重直接替换进 VD24。

[训练配方](scripts/diagnostics/vd25_split/recipe.py) · [闭环与输入](scripts/diagnostics/vd25_split/README.md) · [高度反馈](scripts/diagnostics/vd25_height/README.md) · [候选说明](outputs/vd25_height_20261222/candidate.json) · [完整流程视频](outputs/vd25_height_20261222/media/trim2_cycle.mp4) · [原 VF4 文档](README_VF4.md)

## 本轮仿真结果

[完整报告](outputs/vd25_start_20261223/REPORT.md) · [离线交互看板](outputs/vd25_start_20261223/index.html) · [运行与复核](scripts/diagnostics/vd25_start/README.md) · [93.72 秒完整流程](outputs/vd25_start_20261223/media/vd25_long.mp4) · [VD24 与 VD25 分屏](outputs/vd25_start_20261223/media/vd25_legacy.mp4) · [后摄模糊和深度空洞](outputs/vd25_start_20261223/media/vd25_optics.mp4)

[![VD25 的 60 秒行走回放，点击打开视频文件](outputs/vd25_start_20261223/media/vd25_long.jpg)](outputs/vd25_start_20261223/media/vd25_long.mp4)

本轮候选 `bend4` 沿用已训练的双分支权重，调整仿真接管时的测高反馈、前摄弯道搜索和后摄近段提取。与上一轮 `trim2` 相比，主测试走完从 98/100 提高到 100/100，走完且高度合格从 39/100 提高到 49/100。60 秒长测 10/10 走完且高度合格。后摄模糊、纸套深度空洞叠加时，新增的 60 条弯道有 58 条走完，高度通过为 0/60。

高度要求为至少 80% 计分帧的管口下缘离地 35–55 mm。使用模拟手柄定时停车。无出料与自动找终点测试。真机相机与枪口几何关系仍需独立测量。

用系统浏览器打开克隆后的 `outputs/vd25_start_20261223/index.html`。本地页面提供七段视频、工况筛选、逐局曲线、脚底载荷与 100 Hz 采样表。GitHub 网页仅显示 HTML 源码。在仓库根目录可直接验证发布文件和逐帧计数。

```bash
python scripts/diagnostics/vd25_start/verify_release.py
python scripts/diagnostics/vd25_start/recount.py
```

## 训练了什么

- 从 VD24 已训练策略初始化腿网和机械臂网。腿网为 63 → 512 → 256 → 128 → 12，去掉末端目标列，屏蔽部分机械臂观测。Z1 为 81 → 512 → 256 → 128 → 6。腿网仍会响应前摄转向和机身运动。
- 参考 VF4 的速度、线位和高度反馈设计，使用速度误差、切向、横向误差、积分和行程余量。基于 MuJoCo 的批量训练器用成对正负扰动优化小部分系数，保留预训练网络的主要参数。仓库中的 Isaac Lab VF4 全量 PPO 任务属于上游背景。
- 第一段从 es1、es2、speed1、speed2 到 line1。后续比较 h45、depth1、steady1、hold1 和 trim2。trim2 读取 trim1 权重并增加抬枪滞回。Actor 输入 79 维，状态 22 维。真值用于训练奖励和独立评分。正式评估逐帧渲染前后摄并通过原识别和保护流程。
- [分支模型](outputs/vd25_split_20261222/models) · [训练参数及逐代记录](outputs/vd25_split_20261222/training) · [高度模型](outputs/vd25_height_20261222/models) · [高度训练](outputs/vd25_height_20261222/training) · [各工况结果](outputs/vd25_height_20261222/conditions.csv) · [逐局结果](outputs/vd25_height_20261222/results.csv)。

## 先跑完整仿真

以下命令在新克隆的 VD25 分支根目录运行。测试环境是 Linux x86_64、Python 3.8、PyTorch 2.4.1、MuJoCo 3.2.3、NumPy 1.24.4、SciPy 1.10.1、OpenCV 4.13、Pillow 10.4、PyYAML 6。还需 g++、GNU tar、patch、可用的 EGL、FFmpeg 和 Noto CJK 字体。完整训练默认使用 CUDA。VD25 相关资产直接随 Git 保存，旧 VF4 的 LFS 资产不用于本流程。

```bash
export MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 R5S_CONTACTS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=2
export R5S_BUNDLE="$PWD/outputs/vd24_board/r5s_20261222/offline/vd24_pc4_20261222_r5s"
export R5S_FFMPEG="$(command -v ffmpeg)"
python scripts/prepare_vd25.py
mkdir -p outputs/vd25_height_20261222/logs
(cd scripts/diagnostics/vd25_split && python -m unittest test_feedback)
cd scripts/diagnostics/vd25_height
python -m unittest test_height test_trim test_optical
python stabilized.py trim2 end 4 0 pair_trim2 normal 0
python capture.py --trim
python cycle.py --trim
```

最后三条会重建种子 2568 的左弯流程，先跑参考试验，再记录从趴姿起立到收臂趴下的轨迹并比较，最后由轨迹生成 MP4。结果在 `outputs/vd25_height_20261222/media/trim2_cycle.mp4`。捕获脚本要求全新的 `repeat_trim` 目录。重跑多个工况可在同一脚本目录执行 `python campaign.py trim2 primary -j 4`，再执行 `python measure.py trim2 primary`。完整结果与权重各有校验，建议用独立工作副本生成新实验。

## 训练入口

在仓库根目录沿用上面的环境并先执行准备脚本。第一组验证 CPU 批量训练、导出和高度残差优化，第二组执行完整五阶段配方。请给新实验使用未占用的名字。

```bash
(cd scripts/diagnostics/vd25_split && python train.py smoke --generations 1 --directions 2 --threads 2 --batch 2 --horizon 220 --valhorizon 330 --device cpu)
(cd scripts/diagnostics/vd25_height && python fit.py smoke1 --threads 3 --generations 1 --seed 77631)
(cd scripts/diagnostics/vd25_split && python recipe.py repeat01 --run)
(cd scripts/diagnostics/vd25_height && python fit.py repeat_steady --threads 7 --generations 88 --seed 77631)
```

最后一步读取冻结的 depth1。新配方的 line1 不会自动覆盖它。不同设备、库版本和训练批量可能改变最终数值。

## 基线结果与限制

trim2 主测试 10 种条件，每种 10 次，98/100 按计划停车并完成流程，39/100 同时满足高度达标帧占比至少 80%。完成局的高度达标帧比例中位数为 77.4%，起步 2.4–8 s 为 47.6%，8 s 后为 94.6%。高度目标是模拟管口下缘距地 45 ± 10 mm。流程最小间隙 21.1 mm。时间到触发模拟手柄 X，不能据此宣称自动寻找了施工终点。

旧实机记录中，跟踪阶段可评的 82 帧均未满足附加高度反馈条件。后摄仍可用于其他视觉任务。纸套下缘与真实出料口的相对位置未经独立标定，仿真结论不能直接用作下调实机枪口的依据。

## 复现资料的边界

- 离线准备脚本校验输入，恢复模拟场景和 R5j 仿真所需子集，用冻结的 R5R 和补丁重建 R5S。只运行编译器、仿真及文件检查。准备过程无需连接 PC4。不要启动基准包内的实机程序。
- 旧框架只从现场提取一次初始关节标定和相机变换。这里固化为 [标定参数](scripts/diagnostics/vd25_calibration.json)，采用相同的仿真调度。常规左弯与偏低安装两条复跑分别对比了轨迹、图像识别、保护和摘要。两份输出目录与原工作区逐文件一致。
- 训练仓库提供仿真检测样本、二值及分类掩码、测试输入与统计。未上传原始现场录像和日志。完整现场复盘、固定现场录像回放、原始所有工况的逐帧日志和浏览器报告需要工作站原存档。与实拍表面有关的一个测试会在缺少存档时明确跳过。之前两阶段的其余 39 项测试与本轮新增的 24 项测试在干净目录通过。
