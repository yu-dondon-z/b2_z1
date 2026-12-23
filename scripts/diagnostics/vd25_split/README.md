# VD25 离线双分支跟踪实验

[分支使用说明](../../../README.md) · [分支训练记录](../../../outputs/vd25_split_20261222/training) · [评估摘要](../../../outputs/vd25_split_20261222/audit.json)

下文同时保留原工作站复盘流程。新克隆目录请先按分支说明准备输入。固定现场回放和完整历史看板需另有本地存档。

这个目录只提供离线仿真、训练、传感器复核和报告生成。模型元数据要求 `simulation_only=true` 且 `live_entry_available=false`。不加载真机通讯，不产生板端部署包。不要把这里的 TorchScript 权重直接覆盖 VD24 的 `policy.pt`，两者接口不同。

## 方法和边界

- 参考 [VF4 观测定义](../../../source/b2_z1/b2_z1/assets/vf4_contract.py)、[两分支 actor](../../../source/b2_z1/b2_z1/rsl_rl/modules/amp_split_actor_critic.py)、[速度观测](../../../source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/commands/vf4_speed_command.py) 与 [速度奖励](../../../source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/vf4_velocity_rewards.py)。原版使用七轴 AR5，当前采用六轴 Z1。
- `policy.py` 从已校验的 VD24 权重分别拷贝腿部和 Z1 网络。腿网移除末端目标列，折叠标称位姿到第一层偏置。在腿网输入中屏蔽 Z1 第 1、5、6 轴的位置、速度和上次动作。实际编码器数据和保护判据不变。其余关节、重力和机身姿态仍可传递负载影响。前摄控制的转向命令仍送到腿网。
- `velocity.py` 用脚端几何、关节速度和 IMU 估算支撑速度，结合 Z1 雅可比与角速度推算喷嘴速度。使用后摄认可的切向方向，机身速度滤波截止频率 12 Hz。速度跟踪输入为限幅误差、泄漏积分和纵向行程。对应 20 ms 的积分衰减系数 0.92，限幅 ±0.05 m。纵向行程中心按本次 Z1 的标称工作点取 −0.85 m。
- `line.py` 用通过视觉检查的目标和切向构造水平法向误差向量。高度以脚端支持面和标称夹具推算下缘到地距离。线位与高度输入为三个误差、两个切向分量和三个积分。积分每 20 ms 衰减到 0.98，限幅 ±0.08 m·s。接管渐变完成且速度命令超过 0.16 m/s 后开启。无效切线、使用历史目标、帧龄超 0.8 s、时间步异常或支撑估计不足时关闭新增反馈并清积分。
- `line1` 采用 45 mm 几何误差参考。训练损失同时保留约 53–55 mm 的余量倾向、最小净空、身体稳定和滑移相关约束。原始网络绝大部分权重冻结，只优化 38 个低维参数、速度分支 9 个系数、10 个输入列系数和 14 个线位反馈系数。实际参数定义见 `train*.py`。没有用 Isaac Lab 全量 PPO/AMP 重新训练。
- `h45` 在常规安装上单独调节 6 个垂直路径参数。端面更低时出现触地，禁止作为部署候选。`depth1` 仅作为额外离线对照，复用 line1 和 h45 的相同两套腿臂网络结构，把垂直系数差异折算到一次 Z1 前向计算。纸套直径假设 56 mm。连续 6 帧符合形状、深度、时间和稳定性约束时才逐渐调节，下降速度限制 0.45 权重单位每秒，退出速度 0.90 每秒。算法观察纸套，无法确认纸套以外的出料口或透明部分。旧实机日志没有通过这个门槛。
- `experiment.py` 在单独的仿真进程内暂时替换策略推理入口。起立、预备、原始双摄视觉、停止逻辑、KP/KD、机械臂滤波、步态保护和收臂流程沿用 R5S 离线框架。退出上下文后恢复。新分支只对已接受的跟踪观测生效。
- `feedback_trace.py` 记录策略调用，单独从 MuJoCo 采集 100 Hz 真值用于离线评分。训练期 `arena.cpp` 根据延时的位姿和局部曲线生成近似视觉观测，使用真值计算奖励。正式图像评估沿用原双摄渲染、识别与拒绝逻辑，不把真值轨迹、真实夹具参数或接触力输入 actor。

## 输入、输出与状态

| 层次 | line1 | depth1 |
|---|---|---|
| 推理入口 | x 为 B × 77 | x 为 B × 78 |
| 隐状态 | B × 22 | B × 22 |
| 腿部 MLP | 63 → 512 → 256 → 128 → 12 | 同左 |
| Z1 MLP | 81 → 512 → 256 → 128 → 6 | 同左 |
| 返回 | B × 2 × 18 原始与镜像动作、更新状态、B × 28 诊断 | 同左 |

x 的前 70 列沿用 VD24。第 70 列为启动渐变，71–73 是后摄切向，74 为帧龄，75 为控制间隔，76 为有效标志。下标从 0 开始。depth1 在第 77 列另加来自已交付同一帧的有界高度权重。内部 Z1 编码器 81 维由 70 个原始量和 11 个派生特征组成。

状态由 12 个短长时滤波值、5 个速度估计与积分值、5 个线位积分和滤波值构成。每局新建实例，接管中断或步间隔 ≥50 ms 后清零。原始和镜像输出必须经过相同关节置换、符号恢复与平均。第 1 轴动作下标为 8，其他 Z1 动作为 13–17。接口和示例见 `feedback_trace.py` 与 `verify_line.py`。

## 本机复核

需要现有 R5R、R5S 离线包、历史 gemec5ff 记录、训练快照和本次 outputs 目录。实测环境为 Python 3.8、MuJoCo 3.2.3、PyTorch 2.4.1、CUDA、EGL、g++、OpenMP 及仓库自带的视觉依赖。图像评估需要 GPU，图表校验需要 Firefox 和 geckodriver。

```bash
cd /home/dong/b2_z1_VD2
export MUJOCO_GL=egl R5S_CONTACTS=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
export R5S_BUNDLE="$PWD/outputs/vd24_board/r5s_20261222/offline/vd24_pc4_20261222_r5s"
py=/home/dong/anaconda3/envs/crack_vision/bin/python
cd scripts/diagnostics/vd25_split
"$py" test_feedback.py -v
"$py" verify_split.py split0 es1 iso1 es2
"$py" verify_speed.py speed1 speed2
"$py" verify_line.py line1
"$py" verify_line.py h45
"$py" depth_policy.py
"$py" check_rim.py
"$py" verify_campaign.py
"$py" audit_depth.py
"$py" review.py
"$py" check_page.py
```

`verify_campaign.py` 重读主试验与历史轨迹、核对每局条件和权重后再生成表格。`audit_depth.py` 核对深度决策时刻、帧序号及无深度时的等价轨迹。`review.py` 会重建报告和单文件看板，视频及单局链接使用相对路径。

## 重跑训练与评估

训练使用本次留存的 `training/snapshots`、`camera.npy`、`noise.npy`。每个阶段保存配置、种子、逐代记录和导出元数据。为避免覆盖已有结果，训练脚本要求新名字。以下命令沿用上面的环境和工作目录。

```bash
"$py" recipe.py repeat01
"$py" recipe.py repeat01 --run
"$py" matrix.py repeat01_line1 all -j 4
"$py" matrix.py repeat01_line1 factorial -j 4
"$py" matrix.py repeat01_line1 heldout -j 4
"$py" matrix.py repeat01_line1 duration -j 4
```

第一行仅打印训练命令。带 `--run` 的第二行执行五段训练及最后的接口校验。原实验先把 es1 的 38 个相同系数另存为腿部掩码为 0 的 iso1。配方直接给 es2 传入 es1 系数和该掩码。每一阶段的原始参数以 `training/<阶段>/settings.json` 为准。早期实验快照记录当时的文件校验，随后还做了格式化、评分和回归修复。不同硬件或依赖不保证逐比特复现。新名字的结果可用 `quality.py pair_repeat01_line1` 另行整理。默认看板引用本次审核的固定标签。

`matrix.py` 按标签和输出目录跳过已完成记录。每个视觉案例一个独立进程。输入场景沿用 R5S 基准的直线、弯道、左右偏置、质量和夹具假设。额外延迟和时长测试用独立种子 41940–41949。延迟扫描在准备阶段保留 120 ms，接管后按 `latency.json` 核对真实队列。时长测试把计划停止时间由 18 改为 60 秒。新增实验只在隔离的仿真进程中更改这些参数。

本次已有输出对应以下命令。已有记录会被复用。全缺失或噪声测试只改变纸套测量使用的副本。基础双摄失效另由 `faults` 套件测试。脚本从不发送实机运动命令。

```bash
"$py" matrix.py line1 all -j 4
"$py" matrix.py line1 factorial -j 4
"$py" matrix.py line1 heldout -j 4
"$py" matrix.py line1 duration -j 4
"$py" matrix.py h45 quick -j 4
"$py" matrix.py h45 fixed -j 2
for suite in quick extended faults heldout duration rim
do
    "$py" matrix.py depth1 "$suite" -j 4
done
"$py" movie.py line1 --baseline --index 4
"$py" movie.py line1 --baseline --index 0
"$py" movie.py line1 --index 4
"$py" movie.py depth1 --index 0
```

`rim_probe.py` 保存四种安装假设下的后摄裁剪，`check_rim.py` 在这些记录和旧实机记录上离线估计。仿真适配器 `depth_gate.py` 中的 10 秒时间原点差严格对应 `vd24_dynamic.Vision.observe` 和 `vd24_gait/vision_test.acquire` 的约定，仅适用于这个离线测试框架。初次队列与时钟调试记录分别归档在 `logs/prior_latency_setup` 和 `logs/prior_clock`，不参与统计。
