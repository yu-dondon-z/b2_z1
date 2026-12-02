# 当前 VF3 腿臂双分支解耦闭环策略归档（Stage 3 `track` — B2 + ROKAE AR5）

本发布包归档了 `VF3` 分支的 **腿臂双分支解耦点到直线闭环策略（P+I 反馈）**（对外保持标准 `74 → 19` 接口；内部腿部子网 `66 → 12` 物理切除 8 维 `ee_line_error`，机械臂子网 `74 → 7` 保留完整观测；同时开启真实足地弹性随机化 `max + (0.0, 0.20)` 与收紧的底盘平稳惩罚）。

## 包含文件

- **`model_4250.pt`**（主部署权重，综合精度与平稳度最优）：
  - 来源：`logs/rsl_rl/b2_ar5_vf3_split_closed_loop_amp/2026-12-02_09-22-33_vf3_split_track_v1/model_4250.pt`
  - SHA256：`5f437c47a381daee0eedbb7665de6dee982babaffd38d325302ec61b77c19824`
- **`model_4000.pt`**（极致机身俯仰平稳备选权重，MuJoCo RHANet `pitch_p2p = 0.91°`）：
  - 来源：`logs/rsl_rl/b2_ar5_vf3_split_closed_loop_amp/2026-12-02_09-22-33_vf3_split_track_v1/model_4000.pt`
  - SHA256：`3067567a36cb6e8f9e8caff7797ab6ec311d737f68e049a1a515c4fbde9fae67`
- **`params/env.yaml`、`params/agent.yaml`**：VF3 Stage 3 训练完整配置快照。
- **`profile.json`**：VF3 双分支架构契约、Sim2Sim 参数、SHA256 与 Isaac Sim / MuJoCo 实测摘要。
- **`eval/eval_200hz_candidates.json`**：`model_2500 / 3750 / 4000 / 4250.pt` 四模式 200 Hz 确定性评测原始报告。

## 训练谱系

`VE1 releases/ve1_track_current/model_4500.pt (73D/105D 开环)`
→ 双分支零泄漏迁移（`leg 66→12 / arm 74→7 / critic 112→1`）
→ **`VF3 Stage 3 track (vf3_split_track_v1/model_4250.pt)`**

## 实测指标（主权重 `model_4250.pt`）

### 1. Isaac Sim 200 Hz 确定性四模式评测（全部 `4/4` 存活，`0.0 N` 触地）

| 工况 | 速度 `vx` | 横向 `lat p50/p95` | 高度 `z p50/p95` | `bz_p2p` | 俯仰 / 横滚 `p2p` | 管口离地 `mean (min)` | 自碰余量 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hold`（直线） | 0.207 | **1.3 / 2.8 mm** | 2.5 / 5.2 mm | 12.4 mm | 1.06° / 0.96° | 35.9 (29.7) mm | 18.6 mm |
| `move`（横摆） | 0.207 | **2.1 / 5.2 mm** | 2.5 / 5.7 mm | 14.1 mm | 1.37° / 2.23° | 36.1 (29.6) mm | 18.5 mm |
| `seam`（`κ=1.0` 三弯道） | 0.213 | **1.5 / 4.5 mm** | 11.5 / 17.8 mm | 15.2 mm | 1.76° / 4.07° | 16.0 (3.7) mm | 15.8 mm |
| `seam_bias`（`+40mm` 偏置） | 0.210 | **1.6 / 4.5 mm** | 5.6 / 10.3 mm | 14.7 mm | 1.97° / 3.71° | 29.5 (19.9) mm | 15.5 mm |

### 2. MuJoCo 完整 20 阶段纯视觉 RHANet 闭环实测（`0.0 N` 触地）

| 工况 | `vx` | `base_z_p2p` | `pitch_p2p` | `roll_p2p` | 真实焊缝横向 p50/p95 | 高度误差 `ez` p50/p95 | 最低枪尖 `rim_min` | 最小间隙 `clr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `κ = 0.50 1/m` | 0.280 | **15.1 mm** | **1.52°** | 2.91° | **3.3 / 9.1 mm** | **1.8 / 6.3 mm** | 14.8 mm | 17.0 mm |
| `κ = 1.00 1/m` | 0.283 | **14.7 mm** | **1.62°** | 2.93° | **4.0 / 11.7 mm** | **2.2 / 6.7 mm** | 15.8 mm | 14.7 mm |
| `κ = 0.50 + 40mm 偏置` | 0.279 | **15.0 mm** | **1.67°** | 2.88° | **3.4 / 9.0 mm** | **1.9 / 6.7 mm** | 15.3 mm | 16.8 mm |

## GUI 回放与微调

```bash
# 1. GUI 回放 VF3 主权重（1.0 1/m 三弯道）
bash scripts/play_vf3.sh --stage track --exercise seam --real-time --seed 42 \
  --checkpoint releases/vf3_split_track_current/model_4250.pt

# 2. 基于本权重继续微调
bash scripts/train_vf3.sh track \
  --vf3-from releases/vf3_split_track_current/model_4250.pt \
  --run_name vf3_split_track_ft --max_iterations 2000
```
