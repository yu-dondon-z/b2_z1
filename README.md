# Unitree B2 + ROKAE AR5（VF3）腿臂双分支解耦点到直线闭环焊缝追踪（P+I 反馈）

本分支（`VF3`，隔离训练命名空间 `b2_ar5_vf3_split_closed_loop_amp`）在 `VF2` 8 维点到直线闭环控制（比例-积分 P+I 反馈）基础上，完成了 **Actor 内部腿/臂物理双分支结构解耦**、**Sim2Sim 足地弹性随机化 + 底盘平稳性增强**、**Stage 2 每环境自动难度课程（`arm-auto`）** 以及 **平滑起步-减速-四脚驻停微调（`track-stop`）**。在 MuJoCo 完整 20 阶段纯视觉（RHANet 640×480）闭环验收中，最新主选策略创下 **`1.81 / 5.72 mm`**（`+40 mm` 未知偏置下 **`2.01 / 5.04 mm`**）的真实焊缝跟踪精度记录，同时减速至 `0` 时可实现 **100% 四脚静立（残余速度 `-0.004 m/s`，腿部关节速度 `0.02 rad/s`）**，停机接管俯仰/横滚晃动分别再降 **61% / 73%**。

![VF3 当前方案总览](docs/vf3_architecture_overview.png)

> 本分支所有任务、网络、奖励与检查点均完全隔离于历史 `VF2`（统一 74→19 网络）、`VE1`（73D 开环）和 `VD1–VD22`（B2 + Z1）工作线；对外推理接口保持标准 **`74 → 19`**，直接兼容 `torch.jit.trace` 与下游 `rl_sar_b2_z1` 纯视觉部署。

---

## 核心升级（对比 `VF2` 与开环 `VE1`）

1. **腿/臂物理双分支解耦策略网络（`AMP_SplitLegArmActorCritic` / `SplitLegArmActor`）**：
   - **底盘腿部子网 `leg_mlp`（`66 → 512 → 256 → 128 → 12`）**：仅输入 3 维底盘速度命令与 63 维本体传感/关节状态/上一拍动作，**物理切除 `obs[3:11]`（8 维 `ee_line_error`）**。数学上严格满足 $\partial a_{\text{leg}} / \partial c_{\text{line}} \equiv 0$，彻底切断地面参考高度波动 `e_z` / `I_z` 驱动 12 条腿点头、刹车顿挫的反馈回路。
   - **机械臂子网 `arm_mlp`（`74 → 512 → 256 → 128 → 7`）**：输入全部 74 维观测（含重力对齐水平机身系 `H` 中的 8 维 PI 线误差 `[5 e_⊥^H, t_xy^H, 10 I_t]`），独立完成高精度横向跟缝、恒定离地控制与未知静态偏置积分消除（锁定冗余轴 `joint3 / joint5`）。
   - **无泄漏热启动迁移（`remap_ve1_to_vf3_split_state_dict`）**：从 `VE1 model_4500.pt (73D/105D)` 迁移至 `VF3` 双分支结构，第 0 轮腿部即等价复现 `VE1` 对角小跑步态且对 `ee_line_error` 严格零敏感。
2. **修复并开启真实足地弹性随机化（Sim2Sim 接触对齐）**：
   - 修复继承自基线场景 `terrain.physics_material.restitution_combine_mode = "multiply"` 乘以地面 `0.0` 导致足地弹性随机化实际归零的隐患，改为 `restitution_combine_mode = "max"` + `restitution_range = (0.0, 0.20)`，直接覆盖 MuJoCo 偏弹接触特性。
3. **底盘平稳性惩罚收紧**：
   - 在保持对角小跑与倾角稳定门控的前提下，收紧 `base_linear_velocity`（`-18.0 → -24.0`）、`base_angular_velocity`（`-1.2 → -1.8`）、`base_tilt`（`-3.0 → -4.5`）与 `ve1_base_height`（`-2.0 → -3.0`）。
4. **继承 `VF2` 已验证的 8 维点到直线闭环控制（P+I 反馈）**：
   - 重力对齐水平机身系 `H`（去俯仰/横滚，仅留航向）+ 有界漏积分 $I_t = \mathrm{clip}(0.98 I_{t-1} + \Delta t \cdot e_{\perp,t}^H, \pm 0.08)$ + 非对称 112 维 Critic + AMP 43 维纯腿部步态判别器。
5. **Stage 2 每环境自动难度课程（`arm-auto`，对齐 Isaac Lab 地形课程机制）**：
   - 将原 Stage 2 的 5 个人工子阶段（`arm-small25 → arm-mid25 → arm-full25 → arm-full50 → arm-full75`）合并为单个任务 `Unitree-b2ar5-VF3-ArmAuto`。每个并行环境独立维护整数等级 `level ∈ {0, 1, 2, 3, 4}`，按各自等级采样横摆概率（`25% → 75%`）、摆幅（`5–15 mm → 20–60 mm`）、虚拟 TCP 偏置（`±15 mm → ±50 mm`）、离地余量（`25–50 mm → 10–65 mm`，始终 `≥ 5 mm`）以及视觉降频/延迟/噪声。
   - **逐回合自动升/降级判定**：每回合结束重置时自动评估 3 s 预热后的稳态表现——正常跑满且稳态步数 `≥ 50`、平均横向误差 `≤ 12 mm`、平均高度误差 `≤ 15 mm`、机身平均倾角 `≤ 0.08 rad` 且全程 `0` 焊枪触地则该环境等级 `+1`；若发生提前终止（倒地/触地/超限）则等级 `-1`。训练过程在 TensorBoard `Curriculum/vf3_arm_levels/*` 实时记录，并随 `--resume` 完整保存与恢复各环境等级。
6. **平滑起步 + 减速四脚驻停专项阶段（`track-stop`，`Unitree-b2ar5-VF3-TrackStop`）**：
   - 将 `reference_state_initialization_prob` 由 `0.80` 降至 `0.25`（75% 回合从真实静止四脚站立起步），在 50% 行走回合开局加入 `0.2–1.2 s` 零速预备 + `1.0–2.5 s` 五次光滑起步斜坡；并在 50% 行走回合中途插入 `0.20 → 0.0` 平滑减速（`0.8–1.8 s`）→ 四脚驻停（`4–7 s`）→ `0.0 → 0.20` 平滑再起步（`0.8–1.5 s`），另含 15% 全程驻停环境。
   - 低速高精度跟踪核（`std = 0.035 m/s`）平滑覆盖 `[0.00, 0.16] m/s`（巡航 `0.20 m/s` 为 `0`）；四脚着地反踏步奖励、腿关节静止与左右对称站姿惩罚仅在 `< 0.05 m/s` 时激活，彻底消除原地踏步且不干扰正常弯道焊接精度。

---

## 当前归档策略

### 主推部署归档：`releases/vf3_split_track_stop_current/`（含平稳起步与四脚驻停）
- **主部署权重（综合最优）**：[`releases/vf3_split_track_stop_current/model_750.pt`](releases/vf3_split_track_stop_current/model_750.pt)（SHA256: `4188e31227557cd6c3c5c4387afadd0cba05b24a216454681f858691b31bce7b`）
- **契约、配置与评测原始数据**：[`releases/vf3_split_track_stop_current/README.md`](releases/vf3_split_track_stop_current/README.md) · [`profile.json`](releases/vf3_split_track_stop_current/profile.json) · [`params/`](releases/vf3_split_track_stop_current/params) · [`eval/eval_200hz_candidates.json`](releases/vf3_split_track_stop_current/eval/eval_200hz_candidates.json)
- **训练谱系**：`VE1 model_4500.pt` → `VF3 Track model_4250.pt` → `VF3 TrackStop v1 (1499)` → **`VF3 TrackStop v2 (model_750.pt)`**

### 历史基线归档：`releases/vf3_split_track_current/`（纯 Stage 3 恒速追踪基线）
- **恒速基线权重**：[`releases/vf3_split_track_current/model_4250.pt`](releases/vf3_split_track_current/model_4250.pt)（SHA256: `5f437c47a381daee0eedbb7665de6dee982babaffd38d325302ec61b77c19824`）
- **极致平稳俯仰备选（`0.91°`）**：[`releases/vf3_split_track_current/model_4000.pt`](releases/vf3_split_track_current/model_4000.pt)（SHA256: `3067567a36cb6e8f9e8caff7797ab6ec311d737f68e049a1a515c4fbde9fae67`）

### 1. Isaac Sim 200 Hz 确定性评测（4 envs × 4 模式，全部 `4/4` 存活、`0.0 N` 触地）

| 策略与工况 | 存活 | 速度 `vx` | 横向 `lat p50/p95` | 高度 `z p50/p95` | 机身上下 `bz_p2p` | 管口离地 `mean (min)` | 自碰余量 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`VF3 TrackStop model_750.pt`**（直线 `hold`） | 4/4 | **0.193** | **1.1 / 2.9 mm** | **1.3 / 3.4 mm** | **10.8 mm** | 33.6 (28.9) mm | 13.4 mm |
| **`VF3 TrackStop model_750.pt`**（横摆 `move`） | 4/4 | **0.195** | **1.6 / 4.1 mm** | **1.5 / 3.9 mm** | **11.5 mm** | 33.8 (29.7) mm | 12.5 mm |
| **`VF3 TrackStop model_750.pt`**（`κ=1.0` 三弯道 `seam`） | 4/4 | **0.202** | **1.5 / 4.0 mm** | 11.5 / 19.2 mm | **12.7 mm** | 15.2 (**5.9**) mm | 12.2 mm |
| **`VF3 TrackStop model_750.pt`**（`κ=1.0` `+40mm 偏置`） | 4/4 | **0.201** | **1.5 / 4.2 mm** | 5.3 / 11.1 mm | **12.4 mm** | 28.1 (19.1) mm | 10.4 mm |
| `VF3 Track model_4250.pt`（`κ=1.0` 三弯道基线） | 4/4 | 0.213 | 1.5 / 4.5 mm | 11.5 / 17.8 mm | 15.2 mm | 16.0 (3.7) mm | 15.8 mm |

### 2. MuJoCo 完整 20 阶段纯视觉 RHANet 闭环实测对比（`640×480` 渲染相机，零真值回退，`0.0 N` 触地）

| 工况 | 策略 | `base_z_p2p` | `pitch_p2p` | `roll_p2p` | 真实焊缝横向误差 p50/p95 | 最低枪尖 `rim_min` | 最小间隙 `clr` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `κ = 0.50 1/m` | `VE1 model_4500`（开环） | — | — | — | `7.6 / 18.4 mm` | — | — |
| `κ = 0.50 1/m` | `VF2 stage3_5000`（统一网络） | `25.7 mm` | `3.25°` | `3.57°` | `4.4 / 10.7 mm` | `12.5 mm` | `18.5 mm` |
| `κ = 0.50 1/m` | `VF3 Track model_4250`（双分支基线） | `15.1 mm` | `1.52°` | `2.91°` | `3.3 / 9.1 mm` | `14.8 mm` | `17.0 mm` |
| **`κ = 0.50 1/m`** | **`VF3 TrackStop model_750`（主选）** | `18.5 mm` | `1.74°` | **`2.70°`** | **`1.81 / 5.72 mm`** | `11.7 mm` | `14.4 mm` |
| **`κ = 1.00 1/m`** | **`VF3 TrackStop model_750`（主选）** | `20.5 mm` | `1.65°` | **`2.77°`** | **`2.47 / 8.87 mm`** | `13.2 mm` | `14.1 mm` |
| **`κ = 0.50 +40mm`** | **`VF3 TrackStop model_750`（未建模偏置）** | `18.4 mm` | `1.64°` | **`2.61°`** | **`2.01 / 5.04 mm`（+40mm 抵消）** | `12.9 mm` | `13.8 mm` |

### 3. MuJoCo 起步 / 减速 / 四脚驻停 / 停机接管专项对比

| 阶段与指标 | `VF3 Track model_4250`（旧停机流程） | **`VF3 TrackStop model_750`（新流程）** | 改善幅度 |
| :--- | :---: | :---: | :---: |
| 零速驻停残余速度 `stand_vx` | `+0.187 m/s` | **`-0.004 m/s`** | 彻底静止 |
| 零速驻停四脚同时着地占比 | `31%` | **`100%`** | 消除原地踏步 |
| 零速驻停腿关节速度 RMS / `pitch_p2p` | `0.74 rad/s` / `0.89°` | **`0.02 rad/s` / `0.36°`** | **-97% / -60%** |
| 制动结束速度 `braking vx_end` | `+0.139 m/s` | **`+0.008 m/s`** | **-94%** |
| 制动阶段俯仰 / 横滚 `p2p` | `1.66°` / `3.18°` | **`1.11°` / `1.54°`** | **-33% / -52%** |
| 接管站立（`return_stand`）俯仰 / 横滚 / `bz` | `4.89°` / `3.61°` / `19.9 mm` | **`1.92°` / `0.98°` / `11.7 mm`** | **-61% / -73% / -41%** |
| 2 s 斜坡起步均速（理论 `0.100 m/s`） | `+0.192 m/s`（直接冲出） | **`+0.094 m/s`**（紧贴斜坡） | 消除起步前冲 |

---

## 快速开始

### 1. 多阶段训练

`VF3` 支持两种训练入口：**从零按分阶段课程训练**（`gait → arm-auto → track → 可选 track-rear-fov`），或**从已归档的 `VE1 model_4500.pt` 直接无泄漏迁移至 `track`**（当前归档主权重 `model_4250.pt` 的实际训练路线）。

#### 路线 A：从零分阶段课程训练

```bash
# Stage 1：基础对角小跑步态与安全高位持枪（从零启动）
bash scripts/train_vf3.sh gait --run_name vf3_gait

# Stage 2：每环境自动难度课程（单次运行，按各环境表现自动在 Level 0..4 间升级/降级）
bash scripts/train_vf3.sh arm-auto --vf3-from <Stage1_ckpt> --run_name vf3_arm_auto

# Stage 3：κ = 1.0 1/m 三弯道 + hold/move/seam 混合闭环追踪
bash scripts/train_vf3.sh track --vf3-from <Stage2_ckpt> --run_name vf3_split_track_v1

# Stage 4（推荐）：平滑起步 + 减速四脚驻停微调（产出主权重 releases/vf3_split_track_stop_current/model_750.pt）
bash scripts/train_vf3.sh track-stop --vf3-from <Stage3_ckpt> --run_name vf3_split_track_stop

# Stage 5（可选）：无标记后置 D435i 视野裁剪 + 40–100 ms 延迟专项微调
bash scripts/train_vf3.sh track-rear-fov --vf3-from <Stage4_ckpt> --run_name vf3_rear_fov_v1
```

> **Stage 2 自动升级监控与兼容说明**：在 TensorBoard 中观察 `Curriculum/vf3_arm_levels/mean_level`（升至接近 `4.0` 且 `max_level_frac` 稳定在高位后即可进入 Stage 3）；若中断可使用 `--resume` 原样恢复每个环境的当前等级。原有的 5 个手动子阶段（`arm-small25` / `arm-mid25` / `arm-full25` / `arm-full50` / `arm-full75`）同样完整保留，便于单级排查。

#### 路线 B：从 `VE1` 无泄漏热启动迁移或基于 `VF3` 续训（推荐）

```bash
# 从 VE1 model_4500.pt 直接无泄漏迁移训练 VF3 Stage 3（产出主权重 model_4250.pt）
bash scripts/train_vf3.sh track \
  --vf3-from releases/ve1_track_current/model_4500.pt \
  --run_name vf3_split_track_v1

# 同阶段断点续训（恢复优化器、AMP 判别器与课程状态）
bash scripts/train_vf3.sh track --resume \
  --load_run <run_dir_name> --checkpoint model_2500.pt \
  --run_name vf3_split_track_v1 --max_iterations 3500

# 基于 VF3 恒速权重做平稳起步与四脚驻停微调
bash scripts/train_vf3.sh track-stop \
  --vf3-from releases/vf3_split_track_current/model_4250.pt \
  --run_name vf3_split_track_stop --max_iterations 1500
```

### 2. GUI 可视化回放

```bash
# 回放 VF3 TrackStop 主选权重（1.0 1/m 三弯道 + 起步/驻停/再起步闭环跟缝）
bash scripts/play_vf3.sh \
  --stage track-stop --exercise seam --real-time --seed 42 \
  --checkpoint releases/vf3_split_track_stop_current/model_750.pt

# 注入 +40 mm 未知横向偏置与 25 mm 离地高度，验证纯机械臂闭环消偏且底盘平稳
bash scripts/play_vf3.sh \
  --stage track --exercise seam --inject-bias-y 0.04 --clearance 0.025 --real-time --seed 42 \
  --checkpoint releases/vf3_split_track_stop_current/model_750.pt
```

### 3. Isaac Sim 200 Hz 确定性评测

```bash
PYTHONPATH="$PWD/source/b2_z1" /home/dong/anaconda3/envs/env_isaaclab/bin/python \
  scripts/diagnostics/eval_vf1_track.py \
  --series vf3 --stage track --num-envs 4 --seed 42 \
  --checkpoints releases/vf3_split_track_stop_current/model_750.pt \
  '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5'
```

### 4. CPU 单元测试（无需启动 Isaac Sim）

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/dong/anaconda3/envs/env_isaaclab/bin/python \
  -m pytest -v tests/test_vf3_split_closed_loop.py tests/test_vf1_closed_loop.py tests/test_ve1_ar5.py
```

---

## 核心文件导航

- **VF3 双分支解耦网络与迁移**：[`amp_split_actor_critic.py`](source/b2_z1/b2_z1/rsl_rl/modules/amp_split_actor_critic.py) · [`vf1_transfer.py`](source/b2_z1/b2_z1/rsl_rl/utils/vf1_transfer.py) · [`amp_on_policy_runner.py`](source/b2_z1/b2_z1/rsl_rl/runners/amp_on_policy_runner.py)
- **VF3 契约、环境与 PPO 配置**：[`vf3_contract.py`](source/b2_z1/b2_z1/assets/vf3_contract.py) · [`b2_ar5_vf3_env_cfg.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/b2_ar5_vf3_env_cfg.py) · [`rsl_rl_ppo_cfg.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/agents/rsl_rl_ppo_cfg.py)
- **VF3 Stage 2 自动难度课程与断点恢复**：[`vf3_arm_curriculum.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/vf3_arm_curriculum.py) · [`vf3_auto_arm_command.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/commands/vf3_auto_arm_command.py) · [`vd5_curriculum_state.py`](source/b2_z1/b2_z1/rsl_rl/utils/vd5_curriculum_state.py)
- **VF3 平稳起步与减速四脚驻停（`track-stop`）**：[`vf3_stop_schedule.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/vf3_stop_schedule.py) · [`vf3_stop_rewards.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/vf3_stop_rewards.py) · [`vf3_track_stop_command.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/commands/vf3_track_stop_command.py)
- **点到直线闭环（P+I 反馈）观测与奖励（复用于 VF2/VF3）**：[`vf1_contract.py`](source/b2_z1/b2_z1/assets/vf1_contract.py) · [`vf1_line_geometry.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/commands/vf1_line_geometry.py) · [`vf1_line_command.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/commands/vf1_line_command.py) · [`vf1_rewards.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/vf1_rewards.py) · [`vf1_symmetry.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/vf1_symmetry.py)
- **训练、回放、评测与测试脚本**：[`scripts/train_vf3.sh`](scripts/train_vf3.sh) · [`scripts/play_vf3.sh`](scripts/play_vf3.sh) · [`scripts/diagnostics/play_vf1.py`](scripts/diagnostics/play_vf1.py) · [`scripts/diagnostics/eval_vf1_track.py`](scripts/diagnostics/eval_vf1_track.py) · [`tests/test_vf3_split_closed_loop.py`](tests/test_vf3_split_closed_loop.py)
- **架构图与历史基线归档**：[`docs/vf3_architecture_overview.png`](docs/vf3_architecture_overview.png) · [`docs/vf1_training_method.png`](docs/vf1_training_method.png) · [`releases/vf2_rear_fov_current/README.md`](releases/vf2_rear_fov_current/README.md) · [`releases/ve1_track_current/README.md`](releases/ve1_track_current/README.md)
