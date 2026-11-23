# VD22 机械臂：减弱触地前下落惩罚

从原机械臂阶段 `2026-11-19_09-25-54_vd22_arm_long/model_750.pt` 起跑。750 轮在直线动臂回放中枪尖误差 P95 为 7.1 mm、无重复迈腿；仍有抬脚不足和枪尖高频横摆。最终 3999 轮重复迈腿和落地冲击更大，不作为起点。

本实验仅将 `vd9_foot_descent_200hz` 从 **−2.0 降到 −1.0**。保留 200 Hz 实测触地冲击、足底净空、滑脚、枪尖高频抖动、其余奖励和全部终止保护。仍是 75% 动臂、25% 稳枪，速度 0.20 m/s，AMP、PPO、模型和 actor 输入/输出都保持原设置。不会覆盖原 VD22 训练、MuJoCo 部署或已有检查点。

## 前台开训和中断恢复

```bash
cd /home/dong/b2_z1_VD2
bash scripts/train_vd22.sh arm-soft-descent
```

默认 256 个环境、4000 轮，每 250 轮保存，不删除检查点。新日志以 `_vd22_arm_soft_descent_long` 结尾。首次加载核对原 750 轮检查点的 SHA256，继承策略、价值网络、AMP 判别器和 AMP 归一化统计，重建 Adam，从新轮号 0 开始。

中断后，从此实验最近一次成功保存的检查点恢复 Adam 和阶段状态。`--max_iterations` 是**追加轮数**，按剩余预算填写。如果最近一次启动失败且未保存，额外用 `--load_run '实际有检查点的目录名'` 锁定正确目录。

```bash
bash scripts/train_vd22.sh arm-soft-descent --resume \
  --run_name vd22_arm_soft_descent_long_resume --max_iterations 2000
```

```bash
/home/dong/anaconda3/envs/env_isaaclab/bin/tensorboard \
  --logdir /home/dong/b2_z1_VD2/logs/rsl_rl/b2_z1_vd22_staged_amp \
  --host 127.0.0.1 --port 6010
```

浏览器打开 `http://127.0.0.1:6010`，选择 `vd22_arm_soft_descent_long`。重点看 `AMPReward/`、接地终止和 `VD20Alignment/`；最终以回放的物理指标选点，不按总奖励或最后一轮选。

## 回放验收

```bash
bash scripts/play_vd22.sh --stage arm-soft-descent --exercise move \
  --checkpoint /实际训练目录/model_XXXX.pt --no-render --seed 42
```

再用 `--exercise hold`，与原 750 轮在同样的直线工况对照。逐脚核对摆动峰值净空和落地后 50 ms 足力峰值，确认实际速度相当、重复迈腿与枪尖横摆不退步。预期是抬脚增加且不加重砸地；未实测通过前，不升级跟踪课程或改 MuJoCo 策略。

已验证：502 项 CPU 回归通过；Isaac Lab 用 8 个环境实际加载原 750 轮、通过资产核验并走通 4 个策略步，没有任何优化更新。落盘配置对比只发现这一项奖励权重差异（以及无更新检查的环境数、运行路径和配置标记）。这不代表训练收敛或行为改善。
