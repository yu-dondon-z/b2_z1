# Unitree B2 + ROKAE AR5（VF2）PI 点到直线闭环全身协同焊缝追踪

本分支（`VF2`，隔离训练命名空间 `b2_ar5_vf1_closed_loop_amp`）在 `VE1` 19-DOF Unitree B2 + 珞石 ROKAE AR5 + 1.1 m 空心焊枪框架基础上，将末端控制接口从 **7 维开环目标位姿** 升级为 **8 维 PI 点到直线闭环控制**，并针对无标记后置 RealSense D435i 视觉部署完成了 Stage 3（`track`）与 Stage 4（`track-rear-fov`）全流程训练与 200 Hz 确定性闭环验证。

![VF1/VF2 PI 点到直线闭环控制训练方法](docs/vf1_training_method.png)

> 本分支所有闭环任务、奖励、对称性与检查点均完全隔离于历史 `VE1`（73D 开环）和 `VD1–VD22`（B2 + Z1）工作线。

---

## 核心算法升级（对比开环 `VE1`）

1. **8 维 PI 点到直线闭环观测**（策略 `74` 维 / Critic `112` 维）：
   - 替代 `VE1` 的 7 维开环目标位姿，策略仅接收 `c_line = [5 e_⊥^H (3), t_xy^H (2), 10 I_t (3)]`。
   - **有界漏积分误差**：$I_t = \operatorname{clip}(0.98\,I_{t-1} + \Delta t \cdot e_{\perp, t}^H,\; -0.08,\; +0.08)$（由经延迟 FIFO 和 25 Hz 零阶保持后的观测计算，回合重置清零），自动消除未知的机械装配/枪杆下垂/外参标定静态偏置（实测 `+40 mm` 未知横向偏置可压低至 `1.9–4.1 mm`）。
2. **重力对齐水平机身系 `H`**（`yaw_only_quat_wxyz`）：
   - 仅保留底盘航向角，剥离小跑俯仰与横滚角，消除底盘晃动导致的水平横向误差与竖直离地高度误差交叉耦合。
3. **底盘倾角稳定门控精细奖励**：
   - 对横向/高度精细跟踪项乘以 $g_{\text{base}} = \exp(-(\max(0, \theta_{\text{tilt}} - 0.04) / 0.08)^2)$，确立“底盘平稳 > 小跑步态 > 末端精调”的任务优先级。
4. **无标记后置 D435i 视觉鲁棒性（Stage 4 `track-rear-fov`）**：
   - 不在实机焊枪上增加任何视觉标记；训练中直接模拟后置 D435i `640×480` 视野裁剪、可见焊缝点 2D PCA 局部直线拟合、`25 Hz ZOH`、`40–100 ms` 延迟、`6 mm` 测距噪声与 `6%` 随机掉帧，以及安全离地高度随机化（始终 `≥ 5 mm` 防触地）。

---

## 当前归档策略（`releases/vf2_rear_fov_current/`）

- **主部署权重（Stage 4 `track-rear-fov`）**：[`releases/vf2_rear_fov_current/model_2500.pt`](releases/vf2_rear_fov_current/model_2500.pt)（SHA256: `325f157339a64274be476f9aa6d8b80aff95d44a47d2a5bc4b17635bc56d8441`）
- **Stage 3 参考权重（理想局部曲线 `track`）**：[`releases/vf2_rear_fov_current/stage3_model_5000.pt`](releases/vf2_rear_fov_current/stage3_model_5000.pt)（SHA256: `01d41c6c9e3a0b45932ac0d4c20a61d3ed553802262e5eca9f590dc00eb64a0d`）
- **契约、配置与完整评测 JSON**：[`releases/vf2_rear_fov_current/README.md`](releases/vf2_rear_fov_current/README.md) · [`profile.json`](releases/vf2_rear_fov_current/profile.json) · [`params/`](releases/vf2_rear_fov_current/params) · [`eval/`](releases/vf2_rear_fov_current/eval)
- **训练谱系**：`VE1 model_4500.pt (73D/105D)` → 比例迁移 → `VF2 Stage 3 track (model_5000.pt)` → **`VF2 Stage 4 track-rear-fov (model_2500.pt)`**

### 200 Hz 确定性闭环实测对比（`κ = 1.0 1/m` 三弯道 28 s，全部 4/4 存活、0.0 N 触地）

| 策略与测试工况 | 存活 | 速度 `vx` | 横向 `lat p50/p95` | 高度 `z p50/p95` | 3D 线距 `p50/p95` | 节拍 / 复踏 | 俯仰 / 横滚 `p2p` | 管口离地 `mean (min)` | 自碰余量 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`VE1 model_4500.pt`**（原开环，理想曲线） | 4/4 | 0.199 | `11.5 / 45.3 mm`（TCP） | — | — | 0.50 / 1.1% | 2.28° / 3.74° | 11.2 (1.4) mm | 18.8 mm |
| **`VF2 S3 model_5000.pt`**（理想曲线 `seam`） | 4/4 | 0.200 | **1.9 / 4.6 mm** | 6.5 / 9.6 mm | 7.0 / 10.2 mm | 0.50 / 3.1% | 1.46° / 2.39° | 10.1 (4.5) mm | 19.4 mm |
| **`VF2 S3 model_5000.pt`**（理想曲线 `+40mm 偏置`） | 4/4 | 0.198 | **1.9 / 4.4 mm** | **1.2 / 3.1 mm** | **2.6 / 4.9 mm** | 0.50 / 1.5% | 1.41° / 2.42° | 23.9 (18.3) mm | 19.4 mm |
| **`VF2 S4 model_2500.pt`**（后摄 FOV 洁净 `seam`） | 4/4 | 0.192 | **3.6 / 14.4 mm** | 8.0 / 12.7 mm | 9.4 / 17.6 mm | 0.48 / 1.5% | 1.43° / 2.11° | 11.5 (5.0) mm | 14.6 mm |
| **`VF2 S4 model_2500.pt`**（后摄 FOV 洁净 `+40mm 偏置`） | 4/4 | 0.194 | **3.0 / 15.2 mm** | **1.8 / 4.6 mm** | **4.1 / 15.4 mm** | 0.48 / 1.7% | 1.59° / 2.22° | **25.0** (19.0) mm | 15.0 mm |
| **`VF2 S4 model_2500.pt`**（后摄+40–100 ms 延迟/6 mm 噪声/6% 掉帧 `seam`） | 4/4 | 0.194 | **5.1 / 17.9 mm** | 3.9 / 10.8 mm | 8.4 / 19.8 mm | 0.48 / 0.9% | 1.58° / 2.20° | 36.0 (11.4) mm | 13.7 mm |
| **`VF2 S4 model_2500.pt`**（后摄+40–100 ms 延迟/6 mm 噪声/6% 掉帧 `+40mm`） | 4/4 | 0.193 | **4.1 / 13.3 mm** | **1.9 / 5.5 mm** | **5.3 / 13.8 mm** | 0.48 / 1.5% | 1.55° / 2.23° | **24.9** (16.8) mm | 14.7 mm |
| **`VF2 S4 model_2500.pt`**（直线 `hold` / 横摆 `move`） | 4/4 | 0.197 / 0.198 | 6.3/10.1 · 6.0/13.3 mm | 1.6/3.8 · 1.7/3.8 mm | — | 0.48 / 0.7% · 1.6% | 1.12° / 0.70° | 31.4 (27.2) mm | 15.5 mm |

---

## 快速开始

### 1. GUI 可视化回放

```bash
# 后置 D435i 可见点直线拟合下的 1.0 1/m 三弯道回放
bash scripts/play_vf1.sh \
  --stage track-rear-fov --exercise seam --real-time --seed 42 \
  --checkpoint releases/vf2_rear_fov_current/model_2500.pt

# 注入 +40 mm 未知横向偏置与 25 mm 离地切换，直观观察闭环消偏
bash scripts/play_vf1.sh \
  --stage track-rear-fov --exercise seam_bias --real-time --seed 42 \
  --checkpoint releases/vf2_rear_fov_current/model_2500.pt
```

### 2. 200 Hz 确定性闭环评测

```bash
# 后置 D435i 视野 + 真实 40–100 ms 延迟/噪声/掉帧压力测试
PYTHONPATH="$PWD/source/b2_z1" /home/dong/anaconda3/envs/env_isaaclab/bin/python \
  scripts/diagnostics/eval_vf1_track.py \
  --stage track-rear-fov --noisy-sensor --num-envs 4 --modes seam,seam_bias \
  --checkpoints releases/vf2_rear_fov_current/model_2500.pt \
  '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5'
```

### 3. 训练与续训

```bash
# Stage 3：从 VE1 model_4500.pt 迁移训练 PI 点到直线闭环
bash scripts/train_vf1.sh track \
  --vf1-from releases/ve1_track_current/model_4500.pt \
  --run_name vf2_track_v1

# Stage 4：基于 Stage 3 权重微调后置 D435i 视野与强延迟鲁棒性
bash scripts/train_vf1.sh track-rear-fov \
  --vf1-from releases/vf2_rear_fov_current/stage3_model_5000.pt \
  --run_name vf2_rear_fov_v1
```

### 4. 运行单元测试

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/dong/anaconda3/envs/env_isaaclab/bin/python \
  -m pytest -q tests/test_vf1_closed_loop.py tests/test_ve1_ar5.py
```

---

## 核心文件导航

- **闭环契约与奖励**：[`vf1_contract.py`](source/b2_z1/b2_z1/assets/vf1_contract.py) · [`vf1_line_geometry.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/commands/vf1_line_geometry.py) · [`vf1_line_command.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/commands/vf1_line_command.py) · [`vf1_rewards.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/vf1_rewards.py)
- **环境、对称性与权重迁移**：[`b2_ar5_vf1_env_cfg.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/b2_ar5_vf1_env_cfg.py) · [`vf1_symmetry.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/vf1_symmetry.py) · [`vf1_transfer.py`](source/b2_z1/b2_z1/rsl_rl/utils/vf1_transfer.py) · [`observations.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/observations.py)
- **训练、回放与评测脚本**：[`scripts/train_vf1.sh`](scripts/train_vf1.sh) · [`scripts/play_vf1.sh`](scripts/play_vf1.sh) · [`scripts/diagnostics/play_vf1.py`](scripts/diagnostics/play_vf1.py) · [`scripts/diagnostics/eval_vf1_track.py`](scripts/diagnostics/eval_vf1_track.py) · [`scripts/diagnostics/eval_vf1_gate.py`](scripts/diagnostics/eval_vf1_gate.py)
- **测试套件与架构图**：[`tests/test_vf1_closed_loop.py`](tests/test_vf1_closed_loop.py) · [`docs/vf1_training_method.png`](docs/vf1_training_method.png)
- **历史基线归档**：[`releases/ve1_track_current/README.md`](releases/ve1_track_current/README.md) · [`releases/vd22_current/README.md`](releases/vd22_current/README.md)
