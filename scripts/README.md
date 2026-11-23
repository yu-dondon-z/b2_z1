# 训练脚本

## VD22：三阶段训练

- [train_vd22.sh](train_vd22.sh) 的第一个参数是 `gait`、`arm` 或 `track`；跨阶段显式指定前阶段检查点。
- `arm-soft-descent` 是 [机械臂阶段的独立单项对照](../docs/VD22_ARM_SOFT_DESCENT_20261119.md)，默认加载已核对的原 `arm` 750 轮；与原阶段分别保存、分别续训。
- [play_vd22.sh](play_vd22.sh)：模拟回放与 200 Hz 状态／接触记录；[课程、训练、恢复和验收](../docs/VD22_STAGED_CURRICULUM_20261118.md)。

## VD21：前进与持续侧漂分开计分

- [train_vd21.sh](train_vd21.sh)：默认从已核验的 VD20 1000 迁移；256 环境、10000 轮，完整续训只加载 VD21。
- [训练、TensorBoard、中止续训与验收边界](../docs/VD21_SPLIT_VELOCITY_20261118.md)。

## VD20：机身斜行与枪轴侧偏修正（已停，保留证据）

- [train_vd20.sh](train_vd20.sh)：从 VD14 5999 迁移，256 环境、10000 轮；独立保存，恢复默认只匹配正式 `vd20_alignment_long`。
- [修改、真实程序检查、TensorBoard与续训](../docs/VD20_ALIGNMENT_20261118.md)。旧 VD19 代码和策略不改，不将程序短检当作行为验收。

## VD19：从 VD14 5999 温和改善净空/侧偏（当前训练候选）

- [train_vd19.sh](train_vd19.sh)：默认固定 VD14 5999 迁移，256 环境、10000 轮，每 250 轮保存，不删检查点；`--resume` 自动移除迁移参数并完整续训。
- [两项新增、训练/TensorBoard/恢复及验收边界](../docs/VD19_FROM_VD14_REFINEMENT_20261118.md)。不套用 VD15/16 整套奖励、不改默认角或部署 actor；正式长训尚未启动。

## VD18 低速/枪尖任务信号修正（此前候选保留；本轮改选 VD14→VD19）

- [train_vd18.sh](train_vd18.sh)：默认从头、256 环境、20000 轮；仅接受同版本完整恢复，不从 VD17 站立模型续接。
- [修改、实际任务日志、训练/TensorBoard/恢复](../docs/VD18_DENSE_TRACKING_20261117.md)。只改两处任务奖励，不增加步态补丁，不自动更换 actor。

## VD17 AMP-reference（7000 轮试跑未合格，保留对照）

- [train_vd17.sh](train_vd17.sh)：默认从头、256环境、20000轮、每500轮保存；不默认迁移任何旧actor。
- [对照证据、精简项、AMP日志、训练和完整恢复](../docs/VD17_AMP_REFERENCE_20261117.md)。旧版本不改名、不删除，不用管线检查模型作为正式训练起点。

## VD16负载／步态平衡候选（当前末次6599）

- [play_vd16.sh](play_vd16.sh)：`bash scripts/play_vd16.sh --viewer --real-time`，固定实际6599；名义／mixed均完成30秒。[MuJoCo双视觉入口与实测](../../rl_sar_b2_z1/docs/reports/vd16/VD16_PLAY_MUJOCO_20261117.md)：重复步改善，但净空偏低，连续视觉未通过。
- [train_vd16.sh](train_vd16.sh)：默认从VD15正式7999迁移，固定256环境／10000轮，不从管线测试模型开始，不替换旧部署。
- [修改、训练、TensorBoard与中断恢复](../docs/VD16_LOAD_BALANCE_TRAINING_20261116.md)。

当前6599来自3600恢复后追加3000轮，不是原计划完整10000轮，不据此宣称收敛或自动续训。

## VD15步态候选（8000轮完成，最终7999）

- [play_vd15.sh](play_vd15.sh)：`bash scripts/play_vd15.sh --viewer --real-time`，固定7999；[实际结果与双视觉MuJoCo入口](../../rl_sar_b2_z1/docs/reports/vd15/VD15_PLAY_MUJOCO_20261116.md)。抬脚提高，冲击仍偏大，不等于验收。
- [train_vd15.sh](train_vd15.sh)：从保留的VD14最终5999迁移，独立8000轮；补25mm摆脚净空和左右交换／长期不迈步软代价，不更换部署。
- [完整训练、TensorBoard和中止恢复](../docs/VD15_SWING_RHYTHM_TRAINING_20261116.md)。

## VD14姿态对照（最终5999）

- [play_vd14.sh](play_vd14.sh)：`bash scripts/play_vd14.sh --viewer --real-time --duration 30`；固定VD14最终模型，真实视频及200Hz日志。
- [train_vd14.sh](train_vd14.sh)：从保留的VD13最终6199开始，只加强水平姿态和前脚横向最小站距代价；独立实验，不改旧模型／增益／AMP。
- [长训练、TensorBoard、中止恢复和验证范围](../docs/VD14_POSTURE_TRAINING_20261116.md)。
- [实际Play／MuJoCo命令与结果](../../rl_sar_b2_z1/docs/reports/vd14/VD14_PLAY_MUJOCO_20261116.md)：姿态改善、两端30秒；双视觉2.66秒接地保护，未验收。

## 保留VD13对照

- [play_vd13.sh](play_vd13.sh)：固定最终6199，真实Isaac Play／视频／200Hz日志；窗口播放用`bash scripts/play_vd13.sh --viewer --real-time --duration 30`。
- [train_vd13.sh](train_vd13.sh)：75cm夹持点、0.95m工作点的固定配置长训练。已训练到6199，本次不重训。
- [训练／TensorBoard／中止恢复](../docs/VD13_MOUNT75_TRAINING_20261115.md)。
- [rsl_rl/train.py](rsl_rl/train.py)、[rsl_rl/play.py](rsl_rl/play.py)：共用训练与播放实现，保持原路径。

[VD13实际结果与MuJoCo入口](../../rl_sar_b2_z1/docs/reports/vd13/VD13_PLAY_MUJOCO_20261116.md)：Play与真值回放均完成30秒；双视觉2.24秒支撑不足停止，尚未验收。下面的VD12脚本不等同于VD13部署。

## 保留的对照与诊断

| 用途 | 入口 |
| --- | --- |
| VD12最终5999 Play | [play_vd12_final.sh](play_vd12_final.sh) |
| VD12阶段／VD11穿模复核 | [play_vd12_checked.sh](play_vd12_checked.sh)、[play_vd11_checked.sh](play_vd11_checked.sh) |
| 已完成的VD12禁区检查 | [probe_vd12_guard.sh](probe_vd12_guard.sh)，无需为整理重复运行 |
| 离线轨迹、落脚与训练分析 | [diagnostics/README.md](diagnostics/README.md) |
| 环境基础工具 | [list_envs.py](list_envs.py)、[zero_agent.py](zero_agent.py)、[random_agent.py](random_agent.py) |
| 历代训练／VD3 Play入口 | [archive/README.md](archive/README.md) |

历史shell已按版本归档，原 `scripts/train_vd*.sh`／旧VD3 Play路径保留兼容软链接；原训练参数不变，不代表建议重新训练。共用Python、任务配置、资产和测试不按版本号删除。

测试见 [tests/README.md](../tests/README.md)，归档和恢复见 [维护记录](../docs/maintenance/README.md)。新离线分析放入 `scripts/diagnostics/`，生成结果放入 `outputs/`。
