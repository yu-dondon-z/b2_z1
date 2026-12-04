# Unitree B2 + ROKAE AR5（VF4）末端沿焊缝匀速闭环追踪（零特权测速 + 异步多速率相机鲁棒）

本分支（`VF4`，隔离训练命名空间 `b2_ar5_vf4_constant_speed_amp`）在 `VF3` 腿臂双分支解耦点到直线闭环控制（P+I 反馈）与平稳启停（`track-stop`）基础上，引入 **50 Hz 零特权机载末端切向速度闭环（`obs[74:77]`）**、**10–25 Hz 异步多速率相机 + 本体里程计打滑/漂移域随机化** 以及 **部署侧 `< 0.4 Hz` 低带宽直流稳速外环**，实现机械臂在 `0.5–5 Hz` 频段主动抵消底盘步态涌动与自身前后抽动。在 MuJoCo 纯视觉 RHANet 零特权端到端实测中，末端沿焊缝切向速度标准差由 `VF3` 的 `0.119–0.123 m/s (CV 42.7%–45.0%)` 降至 **`0.031–0.034 m/s (CV 15.6%–16.8%)`**，步频主波纹（`~2.29 Hz`）降低 **74%–80%**，均速稳定在 **`0.202 m/s`**（目标 `0.200 m/s`），工具接触力全程 **`0.0 N`**，完整 20 阶段全生命周期全部通过。

![VF4 当前方案总览](docs/vf4_architecture_overview.png)

> 本分支所有任务、网络扩展、速度奖励与归档权重均严格隔离于历史 `VF3`（74→19）、`VF2`（统一 74→19）、`VE1`（73D 开环）和 `VD1–VD22`（B2 + Z1）工作线；对外推理接口为标准 **`77 → 19`**，完整兼容 `torch.jit.trace` 与下游 `rl_sar_b2_z1` 纯视觉部署。

---

## 核心升级（对比 `VF3`）

1. **腿/臂双分支零泄漏扩展（`leg 66 → 12` / `arm 77 → 7`）**：
   - **底盘腿部子网 `leg_mlp`（`66 → 512 → 256 → 128 → 12`）**：继续仅输入 3 维底盘速度命令与 63 维本体/动作状态，**物理切除 `obs[3:11]`（8 维线误差）与 `obs[74:77]`（3 维速度反馈）**。数学上严格满足 $\partial a_{\mathrm{leg}} / \partial c_{\mathrm{line}} \equiv 0$ 且 $\partial a_{\mathrm{leg}} / \partial c_{\mathrm{speed}} \equiv 0$，保证本体足式测速噪声与打滑漂移绝对不会扰动腿部步态或四脚驻停。
   - **机械臂子网 `arm_mlp`（`77 → 512 → 256 → 128 → 7`）**：在完整 74 维闭环观测后追加 3 维零特权切向速度与行程反馈 `[4 e_v, 20 I_v, x_stroke]`；由 `VF3 model_750.pt` 迁移时仅对新增 3 列零初始化（`remap_vf3_to_vf4_state_dict`），第 0 轮行为与 `VF3` 完全等价。
2. **零特权 50 Hz 机载末端切向速度观测（不依赖特权世界速度、不通过图像差分求速）**：
   - 速度合成公式仅使用真实机载传感：将 12 Hz 低通足式/IMU 基座速度估计 $v_{\mathrm{base,est}}^H$ 与 7 轴臂编码器解析雅可比 $J(q_{\mathrm{arm}}) \dot{q}_{\mathrm{arm}}$ 及 IMU 陀螺仪 $\omega_B \times p_{\mathrm{tcp}}^B$ 旋转至重力对齐水平系 $H$，再投影至当前零阶保持（ZOH）的异步后视相机焊缝切向 $t_{xy}^H$。
   - 速度积分采用短时间常数快衰漏积分 $I_v = \mathrm{clip}(0.92 I_{v,t-1} + \Delta t \cdot \mathrm{clip}(v_{\mathrm{target}} - v_{\mathrm{tan,est}}, \pm 0.25), \pm 0.05)$（$\tau \approx 0.24\ \mathrm{s}$），在持续打滑/漂移偏置下严格有界、不发生积分饱和。
3. **10–25 Hz 异步多速率相机与本体误差域随机化（`VF4SpeedLineCommand`）**：
   - **异步相机模型**：模拟图像帧率低于策略控制频率的真实部署工况，相机焊缝切向 $t_{xy}^H$ 与每帧 `3.5 mm` 视觉配准抖动按 `10–25 Hz` 随机步幅刷新（1 张图片对应 `2..5` 步 50 Hz 策略推理），叠加 `40–120 ms` 处理延迟、`1.1°` 切向角噪声与 `4%` 丢帧保持；`e_perp_h` 保留 50 Hz 足式/IMU 运动补偿响应。
   - **本体测速误差模型**：训练期间主动向基座速度观测注入 12 Hz 低通相位滞后（`α = 0.60`）、`0.92–1.06` 乘法足底打滑比例误差、`±25 mm/s` 持续漂移、`18 mm/s` 步间白噪声、`4%` 触地尖峰（`±50 mm/s`）与 `8 mm/s` 臂编码器噪声，使策略在真实本体误差下仍保持低方差匀速与稳定性。
4. **物理真值匀速奖励 + 非对称 117 维 Critic + 变速巡航范围**：
   - Critic 扩展至 `117` 维（Actor 77 维 + VF3 原 38 维特权 + 新增 2 维真值切向速度 $v_{\mathrm{tan,true}}$ 与本体测速误差 $v_{\mathrm{est}} - v_{\mathrm{tan,true}}$）。
   - 奖励全部基于仿真后物理真值计算：双核切向匀速跟踪（精细核 `std = 0.04 m/s` + 粗调核 `std = 0.14 m/s`）、切向加速度惩罚、围绕 `x_b = -0.95 m` 的 `±5 cm` 自由行程死区软约束，以及 `0.12–0.28 m/s` 变速巡航随机化（完整保留 `VF3` 全部点到直线 P+I、AMP 43 维纯腿步态与四脚驻停奖励）。
5. **高低频互补的部署侧 `< 0.4 Hz` 零特权直流稳速外环（`rl_sar_b2_z1`）**：
   - `0.5–5 Hz` 高频步态波纹由 VF4 机械臂策略在 50 Hz 实时主动抵消；`< 0.4 Hz` 跨仿真器/不同地面摩擦导致的直流速度偏置由 `VF4OuterLoopSpeedController` 仅修调底盘前向命令 `vx`（保持前视纯追踪角速度指令 `ωz` 不衰减，起步/停驻/制动阶段自动旁路）。

### 机械臂末端双通道闭环控制细节

![VF4 机械臂末端闭环控制框图](docs/vf4_ee_closed_loop.png)

---

## 当前归档策略

### 主推部署归档：`releases/vf4_constant_speed_current/`
- **主部署权重（综合最优）**：[`releases/vf4_constant_speed_current/model_1499.pt`](releases/vf4_constant_speed_current/model_1499.pt)（软链接 [`model_best.pt`](releases/vf4_constant_speed_current/model_best.pt)，SHA256: `708edc75ca8d8d19a3686dd5e6b458c52ad20b3d9d72461771f466e3e88c072e`）
- **契约、配置与评测原始数据**：[`releases/vf4_constant_speed_current/README.md`](releases/vf4_constant_speed_current/README.md) · [`profile.json`](releases/vf4_constant_speed_current/profile.json) · [`params/`](releases/vf4_constant_speed_current/params) · [`eval/eval_200hz_candidates.json`](releases/vf4_constant_speed_current/eval/eval_200hz_candidates.json)
- **训练谱系**：`VE1 model_4500.pt` → `VF3 Track model_4250.pt` → `VF3 TrackStop model_750.pt` → **`VF4 SpeedTrack model_1499.pt`**

### 1. Isaac Sim 200 Hz 确定性评测（`--noisy-sensor` 异步多速率相机 + 本体误差，`κ = 1.0`，全部 `4/4` 存活、`0.0 N` 触地）

| 模型与工况 | 存活 | 切向速度 `v_tan` (m/s) | 变异系数 CV | 横向 `lat p50/p95` | 高度 `z p50/p95` | 管口最低 `rim_min` | 自碰余量 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `VF3 TrackStop model_750.pt`（直线 `hold`） | 4/4 | `0.196 ± 0.078` | `38.7%` | `2.5 / 7.3 mm` | `2.4 / 6.2 mm` | `29.5 mm` | `11.9 mm` |
| `VF3 TrackStop model_750.pt`（`κ=1.0` `seam`） | 4/4 | `0.202 ± 0.085` | `41.4%` | `2.6 / 8.3 mm` | `4.0 / 10.3 mm` | `23.3 mm` | `11.2 mm` |
| `VF3 TrackStop model_750.pt`（`+40mm` 偏置） | 4/4 | `0.204 ± 0.081` | `39.7%` | `2.5 / 7.0 mm` | `5.3 / 11.6 mm` | `14.7 mm` | `11.3 mm` |
| **`VF4 model_1499.pt`**（直线 `hold`） | **4/4** | **`0.209 ± 0.022`** | **`10.2%`** | **`1.8 / 5.5 mm`** | **`3.3 / 7.8 mm`** | **`25.5 mm`** | `12.1 mm` |
| **`VF4 model_1499.pt`**（横摆 `move`） | **4/4** | **`0.211 ± 0.021`** | **`9.9%`** | **`2.4 / 6.8 mm`** | **`3.3 / 8.0 mm`** | **`24.8 mm`** | `12.9 mm` |
| **`VF4 model_1499.pt`**（`κ=1.0` `seam`） | **4/4** | **`0.214 ± 0.024`** | **`11.0%`** | **`1.9 / 6.1 mm`** | **`4.3 / 10.9 mm`** | **`7.5 mm`** | `13.2 mm` |
| **`VF4 model_1499.pt`**（`κ=1.0` `+40mm` 偏置） | **4/4** | **`0.209 ± 0.023`** | **`10.8%`** | **`2.0 / 6.4 mm`** | `6.1 / 12.1 mm` | **`19.3 mm`** | `12.0 mm` |
| **`VF4 model_1499.pt`**（打滑压力 `slip=0.92, bias=+0.025`） | **4/4** | **`0.206 ± 0.020`** | **`9.4%`** | **`1.2 / 3.6 mm`** | `11.1 / 17.4 mm` | `3.7 mm` | `14.1 mm` |
| **`VF4 model_1499.pt`**（变速 `0.15 m/s` / `0.25 m/s`） | **4/4** | **`0.161±0.024` / `0.263±0.026`** | **`15.0%` / `9.8%`** | `1.9 / 2.2 mm` (p50) | `4.2 mm` (p50) | `6.2 / 7.8 mm` | `12.2 / 14.2 mm` |

### 2. MuJoCo 纯视觉 RHANet 零特权实测对比（`640×480` 渲染相机，16 s，全程 `0.0 N` 触地）

| 曲率与工况 | 方案 | 切向速度 `v_tan` (m/s) | 变异系数 CV | `p05..p95` (m/s) | 步频主波纹 (`1.5–3.2Hz`) | 本体测速 RMSE | 真实焊缝横向 p50/p95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `κ = 0.00` | `VF3 model_750` | `0.278 ± 0.119` | `42.7%` | `[0.115, 0.516]` | `0.104 m/s` | — | `1.49 / 4.20 mm` |
| `κ = 0.00` | `VF4` 纯策略（无外环） | `0.273 ± 0.042` | `15.3%` | `[0.190, 0.337]` | `0.050 m/s` | `0.0210 m/s` | `2.11 / 5.25 mm` |
| **`κ = 0.00`** | **`VF4` 完整方案（含 `<0.4Hz` 外环）** | **`0.202 ± 0.031`** | **`15.6%`** | **`[0.150, 0.256]`** | **`0.026 m/s (-75%)`** | `0.0176 m/s` | `5.30 / 9.22 mm` |
| `κ = 0.50` | `VF3 model_750` | `0.273 ± 0.123` | `45.0%` | `[0.099, 0.524]` | `0.138 m/s` | — | `1.37 / 4.29 mm` |
| `κ = 0.50` | `VF4` 纯策略（无外环） | `0.268 ± 0.041` | `15.4%` | `[0.184, 0.329]` | `0.038 m/s` | `0.0202 m/s` | `3.01 / 8.33 mm` |
| **`κ = 0.50`** | **`VF4` 完整方案（含 `<0.4Hz` 外环）** | **`0.202 ± 0.034`** | **`16.8%`** | **`[0.145, 0.259]`** | **`0.028 m/s (-80%)`** | `0.0189 m/s` | `5.22 / 11.13 mm` |
| `κ = 1.00` | `VF3 model_750` | `0.275 ± 0.120` | `43.7%` | `[0.102, 0.508]` | `0.084 m/s` | — | `1.67 / 6.05 mm` |
| `κ = 1.00` | `VF4` 纯策略（无外环） | `0.265 ± 0.040` | `15.0%` | `[0.183, 0.319]` | `0.033 m/s` | `0.0203 m/s` | `3.95 / 12.20 mm` |
| **`κ = 1.00`** | **`VF4` 完整方案（含 `<0.4Hz` 外环）** | **`0.202 ± 0.034`** | **`16.8%`** | **`[0.148, 0.257]`** | **`0.022 m/s (-74%)`** | `0.0194 m/s` | `4.10 / 12.15 mm` |
| **`κ = 1.00 +40mm`** | **`VF4` 完整方案（未建模偏置）** | **`0.202 ± 0.033`** | **`16.4%`** | **`[0.144, 0.254]`** | **`0.026 m/s`** | `0.0181 m/s` | `2.67 / 11.52 mm` |
| **`κ = 1.00 打滑压力`** | **`VF4`（`slip=0.92, bias=+0.025`）** | **`0.192 ± 0.036`** | **`19.0%`** | **`[0.136, 0.258]`** | **`0.034 m/s`** | `0.0243 m/s` | `6.31 / 11.98 mm` |
| **`κ = 1.00 全生命周期`** | **`VF4` 完整 20 阶段闭环（起立→展开→跟缝→停稳→收臂→趴下）** | **`0.206 ± 0.039`** | **`18.9%`** | — | **`0.024 m/s`** | 展开/收臂后摄 `297.4 mm` | `4.06 / 10.47 mm`（`floor_min = 4.9 mm`） |

---

## 快速开始

### 1. 从 `VF3 TrackStop` 无损迁移训练 `VF4`

```bash
# 从 VF3 TrackStop model_750.pt 零初始化无损迁移训练 VF4（1500 轮产出主权重 model_1499.pt）
bash scripts/train_vf4.sh speed-track \
  --vf4-from releases/vf3_split_track_stop_current/model_750.pt \
  --run_name vf4_speed_track_v1 --max_iterations 1500

# 断点续训
bash scripts/train_vf4.sh speed-track --resume \
  --load_run <run_dir_name> --checkpoint model_1000.pt \
  --run_name vf4_speed_track_v1 --max_iterations 2000
```

### 2. GUI 可视化回放

```bash
# 回放 VF4 主选权重（κ = 1.0 三弯道 + 异步多速率相机与本体误差）
bash scripts/play_vf4.sh \
  --exercise seam --noisy-sensor --real-time --seed 42 \
  --checkpoint releases/vf4_constant_speed_current/model_1499.pt

# 注入 +40 mm 未知横向偏置验证机械臂闭环消偏与匀速保持
bash scripts/play_vf4.sh \
  --exercise seam --inject-bias-y 0.04 --clearance 0.025 --noisy-sensor --real-time --seed 42 \
  --checkpoint releases/vf4_constant_speed_current/model_1499.pt
```

### 3. Isaac Sim 200 Hz 确定性评测与本体打滑压力测试

```bash
# 逼真异步多速率相机 + 本体测速误差四模式评测
PYTHONPATH="$PWD/source/b2_z1" /home/dong/anaconda3/envs/env_isaaclab/bin/python \
  scripts/diagnostics/eval_vf1_track.py \
  --series vf4 --stage speed-track --num-envs 4 --seed 42 --curvature 1.0 --noisy-sensor \
  --checkpoints releases/vf4_constant_speed_current/model_1499.pt \
  '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5'

# 叠加 -8% 足底打滑比例与 +25 mm/s 持续速度漂移压力测试
PYTHONPATH="$PWD/source/b2_z1" /home/dong/anaconda3/envs/env_isaaclab/bin/python \
  scripts/diagnostics/eval_vf1_track.py \
  --series vf4 --stage speed-track --modes seam,seam_bias --curvature 1.0 \
  --slip-scale 0.92 --vel-bias-mps 0.025 \
  --checkpoints releases/vf4_constant_speed_current/model_1499.pt \
  '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5'
```

### 4. CPU 单元测试（无需启动 Isaac Sim）

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/dong/anaconda3/envs/env_isaaclab/bin/python \
  -m pytest -v tests/test_vf4_constant_speed.py tests/test_vf3_split_closed_loop.py tests/test_vf1_closed_loop.py
```

---

## 核心文件导航

- **VF4 契约、环境与 PPO 配置**：[`vf4_contract.py`](source/b2_z1/b2_z1/assets/vf4_contract.py) · [`b2_ar5_vf4_env_cfg.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/b2_ar5_vf4_env_cfg.py) · [`rsl_rl_ppo_cfg.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/agents/rsl_rl_ppo_cfg.py)
- **异步多速率相机与本体误差速度命令 / 奖励 / 对称性**：[`vf4_speed_command.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/commands/vf4_speed_command.py) · [`vf4_velocity_rewards.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/vf4_velocity_rewards.py) · [`vf4_symmetry.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/vf4_symmetry.py) · [`observations.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/observations.py)
- **双分支网络与 74→77 无损热启动迁移**：[`amp_split_actor_critic.py`](source/b2_z1/b2_z1/rsl_rl/modules/amp_split_actor_critic.py) · [`vf1_transfer.py`](source/b2_z1/b2_z1/rsl_rl/utils/vf1_transfer.py) · [`amp_on_policy_runner.py`](source/b2_z1/b2_z1/rsl_rl/runners/amp_on_policy_runner.py)
- **训练、回放、评测与测试脚本**：[`scripts/train_vf4.sh`](scripts/train_vf4.sh) · [`scripts/play_vf4.sh`](scripts/play_vf4.sh) · [`scripts/diagnostics/play_vf1.py`](scripts/diagnostics/play_vf1.py) · [`scripts/diagnostics/eval_vf1_track.py`](scripts/diagnostics/eval_vf1_track.py) · [`tests/test_vf4_constant_speed.py`](tests/test_vf4_constant_speed.py)
- **架构图与历史归档谱系**：[`docs/vf4_architecture_overview.png`](docs/vf4_architecture_overview.png) · [`docs/vf4_ee_closed_loop.png`](docs/vf4_ee_closed_loop.png) · [`docs/vf3_architecture_overview.png`](docs/vf3_architecture_overview.png) · [`docs/vf1_training_method.png`](docs/vf1_training_method.png) · [`releases/vf4_constant_speed_current/README.md`](releases/vf4_constant_speed_current/README.md) · [`releases/vf3_split_track_stop_current/README.md`](releases/vf3_split_track_stop_current/README.md)
