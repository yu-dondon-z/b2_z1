# VD22 机械臂阶段：精简奖励对照

## 前台自动晋级（仅 Isaac Lab 动臂课程）

在训练仓运行 `/home/dong/anaconda3/envs/env_isaaclab/bin/python scripts/auto_vd22_arm.py`，可加 `--check-only` 只核对原 small 250 的四段回放。固定源 SHA。顺序：10–30 mm/25%、20–60 mm/25%、20–60 mm/50%、20–60 mm/75%；通过才从同一份权重晋档，阶段迁移重置优化器。不改奖励、不启动跟踪阶段或任何部署。

每约 250 轮暂停训练，分别进行 seed42 nominal 和 seed43 mixed 的 hold/move 四次 30 秒独立回放，全部通过才晋级。速度 0.18–0.22 m/s、重复步 ≤10%、横偏 P95 ≤40 mm、航向偏角中位数 ≤5°，TCP 误差 P95 ≤40 mm、横摆高频 RMS ≤1 mm。四脚有效落脚数在同种子稳枪500的 75%–125%、逐脚净空中位数 ≥其 80%、逐脚冲击 P95 ≤其 120%。动臂还要求实际/命令同频幅值 0.8–1.2、相位误差 ≤20°。这些是晋档工作阈值，不是 25 mm 实机净空验收。失败留档续训，连续四次失败暂停；异常中断不视为通过。三个文件位置：训练日志在原 TensorBoard 根目录，决定和回放在 outputs/vd22_auto_arm_v1，各轮 verdict.json 保留单项结果。Ctrl+C 后再运行同一命令，从最近完成验收的边界恢复；未完成的训练/验收区块会重做，保留其文件。

## 从稳枪 500 进入小幅动臂

稳枪 500 的 mixed seed 43 回放实速 0.189 m/s，重复 4/180，横偏 P95 15.9 mm，左后净空中位数 19.1 mm；它是课程起点而非部署通过。新任务 `arm-small-xy20` 从已核验 SHA 的稳枪 500 启动，75% 行走稳枪、25% 横向正弦动臂，单边幅值 5–10 mm、周期 5–8 s，不自动增幅。保留联合 XY 权重 6、std 0.20、原 AMP/奖励。前台：`bash scripts/train_vd22.sh arm-small-xy20`。中断：`bash scripts/train_vd22.sh arm-small-xy20 --resume --max_iterations 2000`。首次保存后在稳枪和动臂两种回放比较起点，核对指令与实际同频摆幅，净空、冲击、重复步、路径横偏和速度一起看。

## XY20 选点和全程稳枪训练对照

保留原 25% 动臂实验的 `model_1750.pt`。同种子 nominal 42 与 mixed 43 的稳枪/动臂共四次回放均完成 30 秒：沿路速度 0.183–0.184 m/s，重复步 0–2.5%，但横偏 P95 为 277–289 mm，左后摆动净空中位数仅 18–19 mm。此结果不是部署验收。原始指标见 `outputs/vd22_xy20_1750_BhH8D6`。

从**原 arm 750** 重新起跑，以 0% 动臂对照原来的 25%。仍是边走边稳枪，不冻结关节、不卸载工具。前台启动：`bash scripts/train_vd22.sh arm-hold-xy20`；同档中断续训：`bash scripts/train_vd22.sh arm-hold-xy20 --resume --max_iterations 2000`。在 500、1000、1750 等相同轮数、相同种子和稳枪任务下比较速度、重复步、净空、横偏和落脚冲击。它用于定位退化原因，不是动臂部署策略。

## 联合 XY 容差单变量对照：std=0.20

独立入口 `arm-mix25-xy20`，从同一原 arm 750 指纹开始，保留联合奖励权重 +6，仅将上一个 XY 实验的 std 从 0.50 收紧至 0.20 m/s。保持 25% 动臂和相同的 AMP、着地、末端奖励、控制周期及 PPO。不会自动续接 .50 的权重或优化器；同档 resume 会核对速度配置。

```bash
cd /home/dong/b2_z1_VD2
bash scripts/train_vd22.sh arm-mix25-xy20
# 中断后继续当前档（追加 2000 轮）
bash scripts/train_vd22.sh arm-mix25-xy20 --resume --max_iterations 2000
```

相同旧轨迹（seed 42，稳枪 / 动臂）离线重算：原 arm 750 的联合速度分由 5.98 / 5.97 变为 5.89 / 5.82；旧 XY 1000 的慢走由 5.29 / 5.24 降至 2.78 / 2.62。它不是新策略成绩，不证明哪只脚会恢复。以真实沿路径速度、四脚有效落脚与重复步、净空和 TCP 复核；不以总分晋档。

## 25% 动臂的联合 XY 速度对照

前台运行：`bash scripts/train_vd22.sh arm-mix25-xy`。同档中止后：`bash scripts/train_vd22.sh arm-mix25-xy --resume --max_iterations 2000`。起点仍是原 arm 750，不继承 mix25 的 2500。旧实验保持原配置。

仅用 VD1 的机身系 XY 联合指数奖励替换原前进奖励与侧向惩罚。std=0.5 m/s 与 VD1 相同；权重取 +6，保持当前准确跟踪时的最高分，不采用 VD1 的 +4.5。相同种子稳枪回放事后重算，原 750 与偏航的 mix25 2500 在 +6 下分别约 5.98 和 4.96；+4.5 下分别约 4.49 和 3.72。数值为乘时间步前的均值，不是训练收益预测。独立验收两种模式的侧移、航向、沿路速度、落脚、净空、重复步和 TCP。

## 后续对照：动臂比例分档（不按轮数自动升级）

从同一个原 arm `model_750.pt` 开始，保留本页精简奖励、AMP 和 0.20 m/s 指令；只改变每回合抽到动臂任务的概率。25%、50%、75% 三档分别保留 75%、50%、25% 的行走稳枪回合；不加入站立。旧 lite 2000 不作为起点。前台启动和中断续训（二选一）：

```bash
cd /home/dong/b2_z1_VD2
bash scripts/train_vd22.sh arm-mix25
# 中断后，从当前档最近一次保存继续，追加 2000 轮：
bash scripts/train_vd22.sh arm-mix25 --resume --run_name vd22_arm_mix25_long_resume --max_iterations 2000
```

每 250 轮保存。人工晋档前，用同一回放设置分别测原 750（`--stage arm`）和候选（对应 `arm-mix25` 等），分别强制 hold 和 move，用种子 42、43 配对复核。例如下例的 `CKPT` 设为待审模型的绝对路径：

```bash
for seed in 42 43; do
  for mode in hold move; do
    bash scripts/play_vd22.sh --stage arm-mix25 --checkpoint "${CKPT:?set checkpoint path}" --exercise "$mode" --seed "$seed" --reset-mode mixed --no-render --output-root "outputs/vd22_mix_review/$(basename "$(dirname "$CKPT")")/$(basename "$CKPT")/$seed/$mode" || break 2
  done
done
```

验收看稳定行走段：两模式均须实速 0.18–0.22 m/s、重复步比例不超过 10%、四脚均有效迈步且无持续单脚支撑、TCP 误差 P95 不超过 40 mm。按同速、同种子逐脚对照净空、落脚峰力和枪尖横摆；出现明显退化或异常终止不升档。原 750 是保持线，不代表已满足 25 mm 净空目标。回放通过才手动执行 `bash scripts/train_vd22.sh arm-mix50 --vd22-from "$CKPT"`；75% 同理从已验收的 50% 档承接。训练入口检查来源档位，不替代人工步态验收。若 25% 也退化，停止比例试验，另行评估腿部策略保持，不叠加改奖励。

从原机械臂阶段的 `model_750.pt` 开新 run，不从已退化的 `arm-soft-descent` 续接。仅退出 RewardManager 的四项：

- `vd9_foot_descent_200hz`：脚未触地时的近地下降速度惩罚。保留 `vd11_foot_impact_200hz`，按实测足力惩罚落脚冲击。
- `vd20_swing_clearance_200hz`：摆动净空不足惩罚。净空、有效迈步和重复迈腿仍须用 200 Hz 物理记录验收。
- `vd14_front_width`：前脚站宽不足惩罚。AMP 保留足端位置特征；不保证一定不窄，回放继续查站宽。
- `vd12_geometry_failure`：枪体侵入保守几何禁区时的一次性扣分。**保留** `vd12_gun_exclusion` 终止、`vd12_gun_clearance` 软间距、物理碰撞和接地保护。它不是接触力信号。

其它不变，包括机身倾斜 `−8`、`0.07 rad`（约 4°）免罚区、滑脚惩罚、枪尖高频项、课程、PPO 和 AMP。原 750 动臂同工况回放中，前脚间距 P05 约 51.2 cm（原受罚门槛 42 cm），机身倾斜 P95 约 2.65°。原 550–750 轮和减弱下降惩罚版 3800–3999 轮的几何侵入终止与一次性扣分日志均为零；删这项不是为了声称它压制了 AMP。

## 前台开训、查看、续训

```bash
cd /home/dong/b2_z1_VD2
bash scripts/train_vd22.sh arm-reward-lite
```

默认 4000 轮、256 环境，每 250 轮保存。固定校验原 arm `model_750.pt` 的 SHA256，继承策略、价值网络、AMP 判别器及统计，重建 Adam。旧 run 不变。中止后用同一配置续训；若有多次独立启动，用 `--load_run` 指定确切 run 名：

```bash
bash scripts/train_vd22.sh arm-reward-lite --resume \
  --run_name vd22_arm_reward_lite_long_resume --max_iterations 2000
```

```bash
/home/dong/anaconda3/envs/env_isaaclab/bin/tensorboard \
  --logdir /home/dong/b2_z1_VD2/logs/rsl_rl/b2_z1_vd22_staged_amp \
  --host 127.0.0.1 --port 6010
```

看 `vd22_arm_reward_lite_long` 的 `AMPReward/style_weighted_per_step` 和 `AMPReward/style_zero_fraction_per_step`，并对照真实物理回放；不因 AMP 分数或总奖励上升就升级。`scripts/play_vd22.sh --stage arm-reward-lite` 可分别选 `--exercise hold` 和 `--exercise move`。同速度比较逐脚有效摆动、净空、重复迈腿、触地峰值力、前脚站宽、机身倾角和枪尖横摆。本实验是删掉一组项后的整体对照，不能把结果归因到其中某一项。

Isaac Lab 已用 8 个环境做 4 步无学习的加载、资产审计和仿真推进检查；与原 arm 的配置相比只改了上述四项奖励，AMP、PPO、课程和终止配置相同。没有启动正式训练、生成新策略或替换 MuJoCo 部署。
