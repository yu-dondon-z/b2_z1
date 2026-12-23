# VD25 高度闭环离线验证

[分支使用说明](../../../README.md) · [逐局数据](../../../outputs/vd25_height_20261222/results.csv) · [模拟完整流程](../../../outputs/vd25_height_20261222/media/trim2_cycle.mp4)

下文是原工作站的实验说明。新克隆目录先使用分支使用说明。包含旧实机录像的报告包和固定现场回放数据仅在原工作站保留。

本目录沿用 [VD25 双分支基准](../vd25_split/README.md)，只运行 MuJoCo、历史传感器回放及离线数据检查。保留原 VD24 部署文件、原 KP/KD、主视觉、制动与保护逻辑。执行时检查离线包的哈希和 `live_entry_available=false`，没有板端控制入口。仿真中的真值用于训练损失或事后计分，运行时的高度反馈只读取传感器和因果历史。

## 版本与适用范围

- `line1` 与 `depth1` 是此前的双闭环和后摄辅助基准。腿部和 Z1 各有一个网络，转向指令、保留的其他关节观测和机身动力学仍允许间接耦合。
- `steady1` 冻结基准，使用对称正负扰动的进化策略拟合 10×2 个手臂修正系数。训练器在近似环境中模拟延迟、噪声和辅助修正的撤回。最终验证使用独立的双摄渲染和物理仿真。训练配置和选代数据在 `training/steady1`。
- `hold1` 为辅助高度始终不可见时的独立对照。手臂端拟合 16 个系数，主视觉仍需后摄深度。固定画面外部输入仅用来排查起伏。
- `trim2` 是仿真主候选。运行 `stabilized.py`，读取 `models/trim1/policy.pt`。与 `trim1` 共用权重，增加受限的抬升保持条件。零基列 0–76 沿用 `line1`，第 77 列为 0–1 的辅助比例，第 78 列为有符号微调。22 维历史状态和腿部分支未调整。模型文件本身不包含图像检查、时序和抬升切换逻辑。
- `sleeve.py` 拟合直径 56 mm 的纸套和圆口，`scale_guard.py`、`outline.py` 使用可见宽度交叉检查。该尺寸是仿真假设。常规修正至少需要 3 个通过验证的连续采集帧，额外微调需要 6 帧。复用同一画面不会增加有效证据。反馈失效时退出修正，主视觉失效仍由原保护处理。
- `transfer.py` 和 `refine.py` 只在额外测试中启用。前者将 R5R 的空洞图案和边缘宽度作为辅助测量扰动。后者在边缘较模糊时用局部亮度重新分割，仍需通过原测量检查。主测试没有启用这个附加对照。
- `sensitivity.py` 只在离线回放中改变纸套直径假设和亮度门限。不同假设共用相同旧图，没有测出实物直径。旧实机画面的纸套下缘不一定等于出料口下缘。

## 只复核结果

解压 `VD25_height_review.zip`，打开 `index.html`。视频与图片使用相对路径，保持 `media` 子目录。复算不需要 PyTorch 或 MuJoCo。可在解压目录运行 `python3 verify_samples.py`。在保留原工作区时也可这样运行。

```bash
cd /home/dong/b2_z1_VD2
python3 scripts/diagnostics/vd25_height/verify_samples.py outputs/vd25_height_20261222
```

`raw_samples/<suite>/<variant>.csv` 的每行是一个计分时刻。按工况和种子取出单次试验。每个完成局单独求达标帧比例，组内取中位数。另有按所有记录帧直接合并的比例。工作段时序不包含收臂、趴下或停车后虚构的样本。完整流程最小净空和保护结果取自原始摘要。复核包在 `trial_summaries/<file>/summary.json` 保留各次原始摘要，`file` 取自 `results.csv`。工作区中原记录在 `outputs/<source>/<file>`。

## 本机重建报告

以下命令使用本机冻结的 R5R/R5S 包、历史相机帧、VD25 双分支模型及本项目训练和仿真结果。使用 Python 3.8 环境，要求 MuJoCo、PyTorch、OpenCV、Pillow 和 Markdown。视频重编码器位置见 `field_view.py` 的 `FFMPEG`，浏览器验收用本机 Firefox 和 geckodriver 的临时配置。复核脚本使用断言，运行时保留默认的 Python 检查。

```bash
cd /home/dong/b2_z1_VD2
export MUJOCO_GL=egl R5S_CONTACTS=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
export R5S_BUNDLE="$PWD/outputs/vd24_board/r5s_20261222/offline/vd24_pc4_20261222_r5s"
py=/home/dong/anaconda3/envs/crack_vision/bin/python
out="$PWD/outputs/vd25_height_20261222"
cd scripts/diagnostics/vd25_height
"$py" -m unittest -v test_height test_trim test_optical > "$out/logs/unit" 2>&1
"$py" reserved.py --plan
"$py" geometry_check.py
"$py" stress.py
"$py" surface.py
"$py" sensitivity.py
"$py" contour_view.py
"$py" views.py
"$py" segments.py
"$py" optics_review.py
"$py" evidence.py
"$py" samples.py
python3 verify_samples.py "$out" > "$out/sample_audit.json"
"$py" plots.py
"$py" report.py
"$py" printable.py
"$py" dashboard.py
"$py" check_page.py
"$py" package.py --browser
```

`evidence.py` 校验每局模型和源码哈希、按种子配对、复核控制输入及足端和管口轨迹。旧文件被修改时应在新结果目录重跑相应试验。不要用新摘要冒充原始哈希。主表包括 1,460 局，另列算法筛选、固定输入和主动保护试验。配对测试会多次使用相同路线。

## 重跑仿真和训练

已有试验通过 `campaign.complete` 核对后复用。只需要补齐缺失的完整试验时，用上面的环境继续执行。若在输出实验元数据前进程中断，先将该局不完整目录单独保存至 `logs` 后按相同参数重跑。提前保护停车是有效失败样本，有完整日志的失败局照常计分。

```bash
"$py" campaign.py trim2 primary geometry heldout duration rim hard bias edges faults reserved -j 4
"$py" campaign.py trim2 view15 view30 transfer refine -j 4
"$py" measure.py trim2 primary geometry heldout duration rim hard bias edges reserved view15 view30 transfer refine
```

从已有冻结基准完整重建时，在单独的工作副本使用新的 `outputs/vd25_height_20261222` 目录，保留 `outputs/vd25_split_20261222` 和归档的 VD24 资源。训练器依赖基准已编译的 `env_*.so`。训练、导出和完整录像捕获使用独占目标，运行成功后不要在同一目录重复创建。新导出的权重和源码校验值由这一份工作副本生成。下面沿用前面设置的环境变量。

```bash
mkdir -p "$out/logs" "$out/media"
"$py" fit.py steady1 --seed 77631 --threads 7 --generations 88
"$py" fit_neutral.py hold1 --seed 68134 --threads 7 --generations 48
"$py" trim.py --export
"$py" reserved.py --plan
"$py" archives.py
"$py" optical.py
"$py" sensor_check.py
"$py" recheck.py
"$py" blind.py fixed
"$py" campaign.py hold1 primary faults -j 4
"$py" campaign.py steady1 primary basic geometry heldout duration rim hard bias faults reserved -j 4
"$py" campaign.py depth1 reserved -j 4
"$py" campaign.py scale3 basic -j 4
"$py" campaign.py outline1 basic upper -j 4
"$py" campaign.py trim1 basic upper lower -j 4
"$py" campaign.py trim2 primary geometry heldout duration rim hard bias edges faults reserved -j 4
"$py" campaign.py trim2 view15 view30 transfer refine -j 4
"$py" measure.py line1 primary heldout duration
"$py" measure.py depth1 primary heldout duration reserved
"$py" measure.py hold1 primary
"$py" measure.py steady1 primary basic geometry heldout duration rim hard bias reserved
"$py" measure.py scale3 basic
"$py" measure.py outline1 basic upper
"$py" measure.py trim1 basic upper lower
"$py" measure.py trim2 primary geometry heldout duration rim hard bias edges reserved view15 view30 transfer refine
"$py" capture.py --trim
"$py" cycle.py --trim
"$py" comparison.py 4 trim2_lift
"$py" comparison.py 4 trim2
"$py" comparison.py 0 trim2
"$py" comparison.py 4 hold1
"$py" field_view.py
"$py" surface.py
"$py" surface_view.py
```

完成后按本机重建报告一节执行即可。仅在仿真过程中使用局部替换的推理入口，不需要连接 PC4 或 B2。
