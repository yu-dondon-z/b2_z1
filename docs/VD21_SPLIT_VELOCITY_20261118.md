# VD21：先恢复前进，再比较步态和枪尖

正式长训尚未启动。VD21 从已核验的 VD20 `model_1000.pt` 独立迁移，不从后期走慢的 2500 继续。同样的 0.20 m/s 指令下，[Isaac 固定直线回放](VD20_FIXED_STRAIGHT_REVIEW_20261118.md)测得 VD20 1000 和 2500 的沿路线速度为 0.159 和 0.065 m/s。这个结果排除了“只有进入弯道才走慢”，并不证明速度奖励是唯一原因。

## 改动

| 项目 | VD21 |
| --- | --- |
| VD20 前向×侧向联合速度奖励 | 停用 |
| `vd21_forward_velocity` | **+6**，`exp(−((vx−vx_cmd)/0.20)²)`；侧向误差不参与 |
| `vd21_lateral_drift` | **−0.75**，对带符号的机身系侧向速度误差做 0.40 s 指数滤波，再计算平方惩罚；0.010 m/s 死区、0.025 m/s 尺度、归一化代价上限 1 |

侧向项从启动 2 s 后才扣分，每个环境在回合重置时清零滤波状态；仍跟踪真实侧向命令，不强行把侧移命令归零。比如直行指令 0.20 m/s，实际 0.05 m/s 且无侧漂，速度组得约 3.42；实际走到 0.20 m/s，即使侧向项到扣分上限，也有 5.25。两者是乘步长前的奖励率，之后还有 AMP 混合。该设计只改变这一组的取舍，不保证策略一定达速。

保留 VD20 的枪轴、转向、净空、落脚冲击、枪尖高频、模型、相机、限速、观察、保护、PPO 和 AMP。实跑配置比对确认：除了平面速度奖励、记录用 profile 和新 run 路径，未改物理或其他奖励参数。迁移带入 actor、critic、AMP 判别器/归一化和课程，重建 Adam，从迭代 0 计；续训只接受 VD21 自己的同配置检查点。

## 开训、看曲线、续训

```bash
cd /home/dong/b2_z1_VD2
bash scripts/train_vd21.sh --run_name vd21_split_velocity_long_20261118
```

默认 256 环境、10000 轮，每 250 轮保存，不清理检查点。保持配置跑完预算，是否收敛看曲线和回放，不凭轮数或总奖励认定通过。

```bash
/home/dong/anaconda3/envs/env_isaaclab/bin/tensorboard \
  --logdir /home/dong/b2_z1_VD2/logs/rsl_rl/b2_z1_vd21_split_velocity_amp \
  --host 127.0.0.1 --port 6010
```

浏览器打开 `http://127.0.0.1:6010`，只选正式 run。优先看 `VD20Alignment/steady_body_vx_mps`、`steady_command_vx_mps`、`steady_lateral_error_mps` 与枪轴/TCP 指标；保留旧标签以便对照。奖励分账见 `Episode_Reward/vd21_*` 和 `AMPReward/*`。

```bash
cd /home/dong/b2_z1_VD2
bash scripts/train_vd21.sh --resume \
  --load_run '.*_vd21_split_velocity_long_20261118.*' \
  --checkpoint 'model_[0-9]+\.pt$' \
  --run_name vd21_split_velocity_long_20261118_resume \
  --max_iterations 5000
```

`5000` 是追加轮数，改为预计剩余的轮数。该模式选最近一条匹配的正式 run，不会选程序检查；有多个分支时，用选定 run 的真实目录名替换正则。不要再传 `--vd21-from`。

## 已验证与验收

- 519 项 CPU 回归测试通过；包含前向与侧向解耦、持续漂移与往复侧摆、左右符号、重置隔离、切换参数和迁移身份。
- 256 环境实际迁移更新 6 次，保存到 `2026-11-18_15-32-22_vd21_split_velocity_pipeline_check_20261118/model_5.pt`；完整恢复后更新 8 次，保存到 `2026-11-18_15-44-23_vd21_split_velocity_resume_check_20261118/model_12.pt`。Adam 步数 120→280，AMP 统计量持续累加，地面课程 blend=1，真实 PhysX 资产审计与模型有限值检查通过。只是程序检查。
- 固定直线先达到实速 0.18–0.22 m/s。再在相近实速下与 VD20 1000、VD14 比四脚净空、重复迈腿、落脚冲击 P95、路线相对枪轴偏差和枪尖横摆；再验弯道与 MuJoCo 双视觉。未启动正式长训、未发布新 actor、未操作实机。
