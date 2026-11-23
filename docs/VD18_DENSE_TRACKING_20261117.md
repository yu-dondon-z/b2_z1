# VD18：修正低速站立收益与枪尖远距离学习信号

日期：2026-11-17。独立实验 `b2_z1_vd18_dense_tracking_amp`，入口 `scripts/train_vd18.sh`。正式长训尚未启动；没有替换 MuJoCo actor、同步板载或执行机器人运动。VD17 及全部旧代码、日志、模型保留。

## 为什么改

VD17 的 7000 轮确定性试跑中，3 个环境撑满 30 秒，但 0.2 m/s 指令下平均体前向速度不足 0.001 m/s，枪尖误差仍约 0.60–0.63 m；另一个环境 1.04 秒基座接触终止。[完整证据](../outputs/vd17_midtraining_20261117/model7000_211515_wxlns24f/REVIEW.md)。存活和低冲击惩罚不能代表步态合格。

## 仅两处奖励改动

1. 线速度跟踪容差 `std: 0.5 → 0.15 m/s`，权重仍 `4.5`。0.2 m/s 指令、原地站立时，该项从满分的约 **85.2% 降到 16.9%**。零速度指令仍奖励站稳，不强迫原地踏步。工作速度仍为 0.2 m/s。
2. TCP 位置奖励从单尺度改为远近两尺度，权重上限仍为 `5`：

   ```text
   r_tcp = 0.5 × exp(-d² / 0.5²) + 0.5 × exp(-d² / 0.1²)
   ```

   `d` 是当前真实枪尖相对命令的三维距离，单位 m；坐标转换、实际 TCP、命令来源不变。0.6 m 误差处的归一化回报从约 `2.32e-16` 提高到 `0.1185`，越接近目标回报越高；目标处仍为 1，不靠抬高最大权重制造奖励增长。这提供远距离可辨别信号，不等于保证最终精度。

仍是 VD17 的 **20 项非零奖励**；没有重新加入站宽、时钟、摆动相位或左右频率补丁，没有改其余奖励的参数/权重。

## 不变项

- PPO/AMP 与 VD17 相同：原始判别公式、19 个专家动作、43 维 AMP 观察、`amp_reward_coef=0.2`、`amp_task_reward_lerp=0.8`，adaptive 学习率及 entropy 不变。不删站立专家样本，不伪造接触。
- 枪体仍为 2.93 kg、长 1.1 m、外径 56/内径 52 mm，夹到尖端 0.75 m，上移 0.1 m；工作距离 0.95 m。
- actor 仍为原来的 70 维输入、18 维关节位置动作，50 Hz actor/200 Hz physics；驱动、限速、启动课程、随机化、接地/几何保护不变。
- 训练仍用世界焊缝教师命令，不是像素端到端。部署视觉流程不改，没有拿教师命令冒充视觉验收。

## 新日志：看实际行为，不只看奖励

新增 `TaskTracking/`，使用奖励计算时的 **50 Hz、原生 autoreset 之前**的实测速度和 TCP 距离；不增加 actor 输入，不作为额外奖励。这不是 200 Hz 步态日志，也没有实际驱动力矩字段。

- `body_vx_steady_moving_mean_mps`、`command_vx_steady_moving_mean_mps`：稳定阶段实际/指令前向速度。
- `moving_stationary_steady_fraction`：启动 2 秒之后，有移动命令但实际 XY 速度小于 0.03 m/s 的样本比例；移动命令门槛为 0.05 m/s。
- `tcp_error_steady_mean_m` 和 `tcp_under_{100,50,20}mm_steady_fraction`：稳态实际距离/到达比例，不是 reset 快照。
- 相应 `all_samples`/`all_moving` 指标包含启动和短 episode，保留早期失败证据，不能只挑幸存环境。
- `episode_sample_count`、`steady_sample_count`、`moving_sample_count`、`steady_moving_sample_count` 是分母；没有相应样本时省略均值，不填假零。
- `AMPReward/` 仍记录逐样本实际混合贡献；两尺度 `coarse/fine_kernel` 分开记录。

这些标量不能替代抬脚/拖地、重复步、落脚冲击、左右基座高度和枪尖横摆验收。

## 正式训练

默认从头训练，不从 VD17 站立模型续接，不迁移旧 Adam/判别器。固定配置进行充分训练，不因几百轮回报波动切换版本。

```bash
cd /home/dong/b2_z1_VD2
bash scripts/train_vd18.sh --run_name vd18_dense_tracking_long_20261117
```

默认 256 环境、20,000 轮，每 500 轮保存，`keep_last_checkpoints=0`，不自动删除检查点。它是训练预算，不是收敛保证。不同时运行另一个长训练；不使用 `pipeline_check` 模型作为正式起点。

TensorBoard，使用 6007 避免与旧实验的 6006 混淆：

```bash
/home/dong/anaconda3/envs/env_isaaclab/bin/tensorboard \
  --logdir /home/dong/b2_z1_VD2/logs/rsl_rl/b2_z1_vd18_dense_tracking_amp \
  --host 127.0.0.1 --port 6007
```

浏览器打开 `http://127.0.0.1:6007`，选择正式 `vd18_dense_tracking_long` run，而非管线测试。跨版本奖励定义已变，不能直接用总奖励高度判断比 VD17 更好。

## 中断恢复

在训练终端按一次 Ctrl+C，之后从最后一个完整检查点恢复；未保存更新会丢失。恢复保留 actor、critic、AMP 判别器/归一化、Adam 和课程，严格拒绝 VD17 或其他版本检查点。

```bash
cd /home/dong/b2_z1_VD2
bash scripts/train_vd18.sh \
  --resume \
  --load_run '.*vd18_dense_tracking_long.*' \
  --checkpoint 'model_.*.pt' \
  --run_name vd18_dense_tracking_long_resume \
  --max_iterations 10000
```

`10000` 是从检查点**追加** 10,000 轮，不是最终迭代号。恢复 run 名继续包含 `vd18_dense_tracking_long`，再次恢复也能匹配。若有多个正式分支，改用目标 run 的确切目录名；上述匹配不会选中管线测试。

磁盘此前检查仅约 11 GiB 可用（约 98% 使用）；本次没有删除任何数据。长训前确认空间，保留模型的前提下不要另外生成大批视频。

## 验证与效果边界

CPU 单元/回归检查及少量真实 256 环境的更新、保存、完整恢复、日志验证只用于检查程序，不用来选择奖励、宣布收敛或发布 actor。本次没有启动正式长训练，没有宣称这两处修改已经解决砸地/横摆。具体运行证据与最终测试计数见下方补充。
