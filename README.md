# Unitree B2 + ROKAE AR5（VE1）全身协同地面焊缝追踪

本分支（`VE1`）面向 **Unitree B2 四足底盘 + 珞石 ROKAE AR5-5_07R-W4C4A2 机械臂 + 1.1 m 空心焊枪 + Helios 16 激光雷达 + LightCab 控制箱**（19 DOF，整机质量 `91.58 kg`），在 Isaac Lab 2.2.1 / Isaac Sim 5.0 中提供完整的**隔离分阶段 AMP + PPO 训练、200 Hz 确定性门控评测与 GUI 可视化回放框架**。

> 本分支所有 VE1 任务、资产、奖励、对称性与检查点均完全独立于历史 B2 + Z1（VD1–VD22）工作线，全量回归测试 **596 passed / 655 subtests passed**（VD1–VD22 零回归）。

---

## 当前归档策略（Stage 3 `track`）

- **推荐权重**：[`releases/ve1_track_current/model_4500.pt`](releases/ve1_track_current/model_4500.pt)（SHA256: `fddd14a758936e42c8b6b3ffdd85d5c40b23239916c5401333ef7291b2104c5b`）
- **发布包详情**：[`releases/ve1_track_current/README.md`](releases/ve1_track_current/README.md) · [`profile.json`](releases/ve1_track_current/profile.json) · [`params/`](releases/ve1_track_current/params)
- **完整训练谱系**：
  `gait (v5 model_1000)` → `arm-small25 (v3 model_1499)` → `arm-mid25 (c6 model_1494)` → `arm-full25 (c1 model_249)` → `arm-full50 (c1 model_249)` → `arm-full75 (c1 model_249)` → **`track (v1 model_4500)`**

### 200 Hz 确定性实测表现（`model_4500.pt`）

| 测试模式 | 存活 | 速度 `vx` | 机身 `base_z p2p` | `pitch / roll` | 节拍 `beat` / 复踏 | TCP 误差 `p50 / p95` | 焊枪轴角 | 管口离地 `mean (min)` | 触地力 | 全杆自碰余量 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`hold`**（直线 35 mm 余量） | 4/4 | 0.202 m/s | 10.9 mm | 1.22° / 0.45° | 0.50 / 0.0% | 10.2 / 13.5 mm | — | — | 0.0 N | 18.5 mm |
| **`move`**（±20~60 mm 横摆） | 4/4 | 0.202 m/s | 11.9 mm | 1.37° / 2.35° | 0.50 / 0.0% | 11.0 / 14.9 mm | — | `gain=1.02, lag=5.6°` | 0.0 N | 18.3 mm |
| **`seam`（`κ=0.5 1/m` 双弯 28 s）** | **4/4** | **0.199 m/s** | **12.2 mm** | **1.63° / 2.64°** | **0.50 / 0.2%** | **10.7 / 18.8 mm** | **0.6°** | **11.6 (2.8) mm** | **0.0 N** | **19.3 mm** |
| **`seam` 零样本（`κ=1.0 1/m` 三弯 48 s）** | 4/4 | 0.199 m/s | 13.4 mm | 2.28° / 3.74° | 0.50 / 1.1% | 11.5 / 45.3 mm | 0.8° | 11.2 (1.4) mm | 0.0 N | 18.8 mm |

### 当前能力边界与已知限制

- **开箱高精度区**：平地上曲率 `κ ≤ 0.5 1/m`（转弯半径 `R ≥ 2.0 m`）的任意切线连续曲线（直线、圆弧、S 弯、样条），1 cm 级稳态跟缝、零触地、标准 `1-2-1-2` 对角小跑。
- **急弯泛化区**：`κ = 0.5~1.0 1/m`（`R = 1.0~2.0 m`）可零样本全程稳走不触地，但大角度（`40°~45°`）急弯顶点存在 `30~60 mm` 瞬时滞后误差；当前分支已将 `track` / `track_rear_fov` 契约升级至 `κ = 1.0 1/m`（`3` 弯、`60 s`），可直接基于 `model_4500.pt` 继续微调压低急弯误差。
- **尚未验证项**：当前仅在纯平地（`terrain_type="plane"`）与真值/理想几何观测下完成仿真验证，尚未完成 Stage 4 后置 D435i 视野约束训练、起伏地形课程与真机闭环验收。

---

## 快速开始

### 1. 环境依赖与安装

- **测试环境**：Ubuntu 22.04 · Isaac Sim 5.0 · Isaac Lab 2.2.1 · Conda 环境 `env_isaaclab`
- **安装扩展包**：

```bash
git clone -b VE1 git@github.com:yu-dondon-z/b2_z1.git
cd b2_z1
python -m pip install -e source/b2_z1
```

> 所有 VE1 脚本默认将 Omniverse 云资产路径重定向到本地 `/home/dong/isaacsim_assets/Assets/Isaac/4.5`，支持完全离线训练与回放；如本地路径不同，请按需调整 `scripts/train_ve1.sh` 和 `scripts/play_ve1.sh` 中的 `--kit_args`。

### 2. GUI 可视化回放

GUI 模式下默认**无限循环播放**（关闭窗口或按 `Ctrl+C` 退出），自动渲染**高亮橙红色连续地面真值曲线带**（单条约 `27 m`）与枪尖位姿框，已隐藏机身中心速度/航向箭头与多余散点：

```bash
bash scripts/play_ve1.sh \
  --stage track --exercise seam --real-time --seed 42 \
  --checkpoint releases/ve1_track_current/model_4500.pt
```

常用可选参数：
- `--exercise {hold|move|seam}`：指定直线定枪 / 横摆练习 / 弯道焊缝追踪模式；
- `--curvature 0.5` 或 `--curvature 1.0`：临时覆盖测试曲率（单位 `1/m`）；
- `--seed 43`：切换不同左右弯道随机样本；
- `--duration 60`：设定固定播放秒数（`0` 为无限循环）。

### 3. 200 Hz 确定性门控与弯道评测

```bash
# Stage 3 多权重全模式（hold + move + 4 条双/三弯 seam）200 Hz 对比评测
PYTHONPATH="$PWD/source/b2_z1" python scripts/diagnostics/eval_ve1_track.py \
  --stage track --num-envs 4 --seed 42 \
  --checkpoints releases/ve1_track_current/model_4500.pt \
  --output-json outputs/ve1_track_eval.json \
  '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5'

# Stage 2 单权重硬门控验收（步态节拍、机身平坦度、正弦横摆增益/相位、自碰余量）
PYTHONPATH="$PWD/source/b2_z1" python scripts/diagnostics/eval_ve1_gate.py \
  --stage arm-full75 --modes hold,move --seeds 42,43 \
  --checkpoint <path/to/model.pt> \
  '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5'
```

### 4. 分阶段训练与离线续训

```bash
# 基于归档 model_4500.pt 在新 1.0 1/m（R=1.0 m、3 弯）曲率下继续微调 Stage 3
bash scripts/train_ve1.sh track \
  --ve1-from releases/ve1_track_current/model_4500.pt \
  --run_name ve1_track_curv10 --max_iterations 4000 \
  agent.algorithm.learning_rate=2.0e-5

# 切入 Stage 4：后置 D435i 真实可见视野约束下的纯弯道焊缝追踪
bash scripts/train_ve1.sh track-rear-fov \
  --ve1-from releases/ve1_track_current/model_4500.pt \
  --run_name ve1_track_rear_fov_v1 --max_iterations 6000 \
  agent.algorithm.learning_rate=2.0e-5

# Stage 2 门控自动递进（arm-mid25 -> arm-full25 -> arm-full50 -> arm-full75，带回滚保护）
bash scripts/run_auto_ve1_arm.sh --start-ckpt <arm_small25_ckpt.pt>
```

### 5. 运行单元测试

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_ve1_ar5.py tests/test_vd22_staged.py
# 全量回归测试（596 passed）
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/
```

---

## VE1 系统规格与分阶段课程

### 机器人与控制接口

| 项目 | 规格 |
|---|---|
| 机器人 URDF | [`source/b2_z1/b2_z1/assets/b2_z1/b2_ar5_ve1.urdf`](source/b2_z1/b2_z1/assets/b2_z1/b2_ar5_ve1.urdf)（校验清单 [`b2_ar5_ve1.manifest.json`](source/b2_z1/b2_z1/assets/b2_z1/b2_ar5_ve1.manifest.json)） |
| 自由度与工作臂 | 19 DOF（12 腿 + 7 臂）；锁定冗余旋转关节 `joint3, joint5`（`action_scale = 0.0`），以 5 个正交工作轴 `J1/J2/J4/J6/J7` 实现全工作空间无零空间空转覆盖 |
| 观测 / 动作维度 | Policy `73` · Critic `105` · AMP `43` · Action `19`（`50 Hz` 控制，`200 Hz` 物理仿真） |
| 焊枪几何与保护 | `1.1 m` 空心圆管刚性夹持于 `ar5_link7`；全杆解析防自碰软余量 `20 mm`；工作离地余量 `35 mm`（`hold/move`）/ `5 mm`（`seam`） |
| 对称性增强 | [`ve1_symmetry.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/ve1_symmetry.py)：19 DOF 镜像反射 + 腿部左右对称一致性约束 |

### 分阶段任务一览（`b2_ar5_ve1_staged_amp`）

| 阶段命令 | Gym Task ID | `hold / move / seam` 配比 | 曲率 / 路径配置 | 目标 |
|---|---|---|---|---|
| `gait` | `Unitree-b2ar5-VE1-Gait` | `100 / 0 / 0%` | 直线，`30 s` | 建立稳健载枪对角小跑步态 |
| `arm-small25` | `Unitree-b2ar5-VE1-ArmSmall25` | `75 / 25 / 0%` | 直线，横摆 `±5~10 mm` | 启动末端精细追踪且保持步态节拍 |
| `arm-mid25` | `Unitree-b2ar5-VE1-ArmMid25` | `75 / 25 / 0%` | 直线，横摆 `±10~30 mm` | 建立主动正弦横摆响应（`gain ≥ 0.75`） |
| `arm-full25/50/75` | `Unitree-b2ar5-VE1-ArmFull{25,50,75}` | `75/25 → 50/50 → 25/75%` | 直线，满幅 `±20~60 mm` | 满幅动态横摆与整机防侧倾耦合 |
| `track` | `Unitree-b2ar5-VE1-Track` | `20 / 15 / 65%` | **`κ = 1.0 1/m`，3 弯，`60 s`（`13.4 m`）** | 多弯道底盘循迹 + 5 mm 离地焊缝追踪 |
| `track-rear-fov` | `Unitree-b2ar5-VE1-TrackRearFov` | `0 / 0 / 100%` | **`κ = 1.0 1/m`，3 弯，`60 s` + 后置 D435i FOV** | 后视真实视野约束下的纯弯道焊缝追踪 |

---

## 核心文件导航

- **契约与资产**：[`ve1_contract.py`](source/b2_z1/b2_z1/assets/ve1_contract.py) · [`ve1_ar5_asset.py`](source/b2_z1/b2_z1/assets/ve1_ar5_asset.py) · [`ar5_description/`](source/b2_z1/b2_z1/assets/b2_z1/ar5_description) · [`sensors/`](source/b2_z1/b2_z1/assets/b2_z1/sensors)
- **环境与奖励**：[`b2_ar5_ve1_env_cfg.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/b2_ar5_ve1_env_cfg.py) · [`ve1_rewards.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/ve1_rewards.py) · [`ve1_symmetry.py`](source/b2_z1/b2_z1/tasks/manager_based/b2_z1/mdp/ve1_symmetry.py)
- **训练与回放脚本**：[`scripts/train_ve1.sh`](scripts/train_ve1.sh) · [`scripts/auto_ve1_arm.py`](scripts/auto_ve1_arm.py) · [`scripts/play_ve1.sh`](scripts/play_ve1.sh) · [`scripts/diagnostics/play_ve1.py`](scripts/diagnostics/play_ve1.py)
- **门控与评测工具**：[`scripts/diagnostics/ve1_gate_metrics.py`](scripts/diagnostics/ve1_gate_metrics.py) · [`scripts/diagnostics/eval_ve1_gate.py`](scripts/diagnostics/eval_ve1_gate.py) · [`scripts/diagnostics/eval_ve1_track.py`](scripts/diagnostics/eval_ve1_track.py)
- **测试套件**：[`tests/test_ve1_ar5.py`](tests/test_ve1_ar5.py)
- **历史 B2 + Z1 文档（VD1–VD22）**：[`docs/README.md`](docs/README.md) · [`scripts/README.md`](scripts/README.md) · [`releases/vd22_current/README.md`](releases/vd22_current/README.md)

---

## 后续计划

1. 基于 `releases/ve1_track_current/model_4500.pt` 在新曲率 **`κ = 1.0 1/m`（`R = 1.0 m`）** 下短训微调，将急弯 `p95` 追踪误差从 `45 mm` 压回 `≤ 20 mm`。
2. 进入 Stage 4（`Unitree-b2ar5-VE1-TrackRearFov`），在后置 D435i 可见视野约束下完成纯弯道焊缝追踪收敛。
3. 按实际作业场地需求评估是否引入轻度不平地面/摩擦域随机化课程，并导出 TorchScript 策略对接部署侧闭环验证。
