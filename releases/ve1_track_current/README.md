# 当前 VE1 策略归档（Stage 3 `track` — B2 + ROKAE AR5-5_07R-W4C4A2）

来源：`b2_ar5_ve1_staged_amp/2026-11-27_18-04-12_ve1_track_v1/model_4500.pt`。

- `model_4500.pt`：Stage 3 弯道与地面焊缝追踪训练检查点，SHA256 `fddd14a758936e42c8b6b3ffdd85d5c40b23239916c5401333ef7291b2104c5b`。
- `params/env.yaml` / `params/agent.yaml`：该训练运行保存的环境与算法配置（训练时 `max_curvature_per_m = 0.5 1/m`；后续仓库已将 `track` / `track_rear_fov` 契约曲率加倍至 `1.0 1/m`、`3` 弯、`60 s`）。
- `profile.json`：19-DOF 关节顺序、默认姿态、锁定冗余关节（`joint3, joint5`）、VE1 焊枪 TCP 变换与 200 Hz 确定性评测指标。

## 训练谱系

`gait (v5 model_1000)` → `arm-small25 (v3 model_1499)` → `arm-mid25 (c6 model_1494)` → `arm-full25 (c1 model_249)` → `arm-full50 (c1 model_249)` → `arm-full75 (c1 model_249)` → **`track (v1 model_4500)`**。

## 200 Hz 确定性实测指标（`model_4500.pt`）

- **`hold`（直线 35 mm 管口余量）**：4/4 存活，`vx = 0.202 m/s`，`base_z p2p = 10.9 mm`，`pitch/roll = 1.22°/0.45°`，`beat = 0.50`，`rep = 0.0%`，`err = 10.2 / 13.5 mm`，自碰余量 `18.5 mm`。
- **`move`（±20~60 mm 横摆）**：4/4 存活，`vx = 0.202 m/s`，`base_z p2p = 11.9 mm`，`pitch/roll = 1.37°/2.35°`，`beat = 0.50`，`rep = 0.0%`，`gain = 1.02`，`phase = 5.6°`，`|y_err| = 2.6 mm`，自碰余量 `18.3 mm`。
- **`seam`（`κ = 0.5 1/m`，4 条双弯道 28 s，5 mm 管口离地）**：4/4 存活、零触地（`fz = 0.0 N`），`vx = 0.199 m/s`，`base_z = 12.2 mm`，`pitch/roll = 1.63°/2.64°`，`beat = 0.50`，`rep = 0.2%`，`err = 10.7 / 18.8 mm`，焊枪轴角 `0.6°`，管口离地 `11.6 (min 2.8) mm`，自碰余量 `19.3 mm`。
- **`seam` 零样本（`κ = 1.0 1/m`，4 条三弯道 48 s）**：4/4 存活、零触地（`fz = 0.0 N`），`vx = 0.199 m/s`，`base_z = 13.4 mm`，`err = 11.5 / 45.3 mm`，焊枪轴角 `0.8°`，管口离地 `11.2 (min 1.4) mm`。

## GUI 回放与续训

```bash
# GUI 无限回放（高亮橙红真值曲线，按 Ctrl+C 或关闭窗口退出）
bash scripts/play_ve1.sh --stage track --exercise seam --real-time --seed 42 \
  --checkpoint releases/ve1_track_current/model_4500.pt

# 基于本权重在新曲率 1.0 1/m 下继续训练 track 或进入 track-rear-fov
bash scripts/train_ve1.sh track --ve1-from releases/ve1_track_current/model_4500.pt \
  --run_name ve1_track_curv10 agent.algorithm.learning_rate=2.0e-5
```
