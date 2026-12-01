# 当前 VF2 闭环策略归档（Stage 4 `track-rear-fov` — B2 + ROKAE AR5）

本发布包归档了 `VF2` 分支的 **PI 点到直线闭环控制策略**（74 维策略输入 / 112 维非对称 Critic / 重力对齐水平机身系 `H` / 有界漏积分 `I_t` / 底盘倾角稳定门控 `g_base`），包含面向实机与后置 D435i 视觉部署的 **Stage 4 主权重**以及用于理想几何对照的 **Stage 3 参考权重**。

## 包含文件

- **`model_2500.pt`**（主部署权重，Stage 4 `track-rear-fov`）：
  - 来源：`logs/rsl_rl/b2_ar5_vf1_closed_loop_amp/2026-12-01_14-52-25_vf2_rear_fov_v1/model_2500.pt`
  - SHA256：`325f157339a64274be476f9aa6d8b80aff95d44a47d2a5bc4b17635bc56d8441`
- **`stage3_model_5000.pt`**（Stage 3 `track` 理想几何参考权重）：
  - 来源：`logs/rsl_rl/b2_ar5_vf1_closed_loop_amp/2026-12-01_10-17-22_vf2_track_v1/model_5000.pt`
  - SHA256：`01d41c6c9e3a0b45932ac0d4c20a61d3ed553802262e5eca9f590dc00eb64a0d`
- **`params/env.yaml`、`params/agent.yaml`**：Stage 4 训练完整配置快照。
- **`profile.json`**：部署对接契约（74 维观测切片顺序、缩放系数、`H` 系与漏积分参数、19-DOF 关节顺序与默认角、TCP 变换和 200 Hz 实测指标）。
- **`eval/`**：Stage 3 四模式对比、Stage 4 洁净后摄 FOV 对比、Stage 4 强延迟/噪声/掉帧压力测试与 `hold/move` 遗忘检查的完整原始 JSON 报告。

## 训练谱系

`VE1 releases/ve1_track_current/model_4500.pt (73D/105D 开环)`
→ 比例迁移（`73→74 / 105→112`）→ **`VF2 Stage 3 track (vf2_track_v1/model_5000.pt)`**
→ 后置 D435i 可见直线拟合 + 40–100 ms 延迟微调 → **`VF2 Stage 4 track-rear-fov (vf2_rear_fov_v1/model_2500.pt)`**

## 200 Hz 确定性闭环实测指标（`κ = 1.0 1/m` 三弯道 28 s，全部 4/4 存活、0.0 N 触地）

### 主权重：`model_2500.pt`（Stage 4 `track-rear-fov`）

| 测试工况 | 存活 | 速度 `vx` | 横向 `lat p50/p95` | 高度 `z p50/p95` | 3D 线距 `p50/p95` | 节拍 `beat` / 复踏 | 俯仰 / 横滚 `p2p` | 管口离地 `mean (min)` | 自碰余量 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 后摄 FOV 洁净 `seam` | 4/4 | 0.192 | **3.6 / 14.4 mm** | 8.0 / 12.7 mm | 9.4 / 17.6 mm | 0.48 / 1.5% | 1.43° / 2.11° | 11.5 (5.0) mm | 14.6 mm |
| 后摄 FOV 洁净 `seam_bias (+40mm)` | 4/4 | 0.194 | **3.0 / 15.2 mm** | **1.8 / 4.6 mm** | **4.1 / 15.4 mm** | 0.48 / 1.7% | 1.59° / 2.22° | **25.0** (19.0) mm | 15.0 mm |
| 后摄 FOV + 40–100 ms 延迟/6 mm 噪声/6% 掉帧 `seam` | 4/4 | 0.194 | **5.1 / 17.9 mm** | 3.9 / 10.8 mm | 8.4 / 19.8 mm | 0.48 / 0.9% | 1.58° / 2.20° | 36.0 (11.4) mm | 13.7 mm |
| 后摄 FOV + 40–100 ms 延迟/6 mm 噪声/6% 掉帧 `seam_bias` | 4/4 | 0.193 | **4.1 / 13.3 mm** | **1.9 / 5.5 mm** | **5.3 / 13.8 mm** | 0.48 / 1.5% | 1.55° / 2.23° | **24.9** (16.8) mm | 14.7 mm |
| 直线 `hold` / 横摆 `move`（遗忘检查） | 4/4 | 0.197 / 0.198 | 6.3/10.1 · 6.0/13.3 mm | 1.6/3.8 · 1.7/3.8 mm | — | 0.48 / 0.7% · 1.6% | 1.12° / 0.70° | 31.4 (27.2) mm | 15.5 mm |

### 参考权重：`stage3_model_5000.pt`（Stage 3 `track` 理想局部曲线）

- **`hold`**：4/4 存活，`vx = 0.197`，`lat = 1.5 / 2.8 mm`，`z = 3.6 / 5.3 mm`，`beat = 0.47`，`rep = 0.4%`，`clr = 23.1 mm`
- **`move`**：4/4 存活，`vx = 0.195`，`lat = 2.0 / 4.9 mm`，`z = 3.4 / 5.7 mm`，`beat = 0.47`，`rep = 2.6%`，`clr = 22.9 mm`
- **`seam`**：4/4 存活，`vx = 0.200`，`lat = 1.9 / 4.6 mm`，`z = 6.5 / 9.6 mm`，`line = 7.0 / 10.2 mm`，`beat = 0.50`，`rim = 10.1 (min 4.5) mm`，`clr = 19.4 mm`
- **`seam_bias (+40mm)`**：4/4 存活，`vx = 0.198`，`lat = 1.9 / 4.4 mm`，`z = 1.2 / 3.1 mm`，`line = 2.6 / 4.9 mm`，`beat = 0.50`，`rim = 23.9 (min 18.3) mm`，`clr = 19.4 mm`

## GUI 回放与续训

```bash
# 1. GUI 回放 Stage 4 主权重（后置 D435i 可见点直线拟合 + 急弯跟缝）
bash scripts/play_vf1.sh --stage track-rear-fov --exercise seam --real-time --seed 42 \
  --checkpoint releases/vf2_rear_fov_current/model_2500.pt

# 2. GUI 回放 +40 mm 未知横向偏置闭环消偏演示
bash scripts/play_vf1.sh --stage track-rear-fov --exercise seam_bias --real-time --seed 42 \
  --checkpoint releases/vf2_rear_fov_current/model_2500.pt

# 3. 基于本权重继续微调 Stage 4
bash scripts/train_vf1.sh track-rear-fov --vf1-from releases/vf2_rear_fov_current/model_2500.pt \
  --run_name vf2_rear_fov_cont --max_iterations 3000
```
