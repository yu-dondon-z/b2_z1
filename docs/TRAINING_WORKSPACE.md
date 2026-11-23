# 训练工作区

只在 `/home/dong/b2_z1_VD2` 训练；MuJoCo工作区为 `/home/dong/rl_sar_b2_z1`。历史目录名不代表当前任务版本，不另建同名训练副本。

2026-11-18 新候选 **VD22**：[三阶段课程、训练与逐级验收](VD22_STAGED_CURRICULUM_20261118.md)，已验证程序，尚未正式长训。

**VD21 独立计前进速度和持续侧漂**，从 VD20 1000 迁移，[训练与完整续训入口](VD21_SPLIT_VELOCITY_20261118.md)已验证，正式运行本次未改动。VD20 由用户停止，末次保存 2500，已[复现走慢](VD20_FIXED_STRAIGHT_REVIEW_20261118.md)。保留旧策略及配置；以下 VD19“正在运行”是此前 4250 轮阶段快照。

2026-11-18 **VD19正在正式训练，从用户选定的 VD14 5999 迁移**。只新增较轻的摆动峰值净空和带 ±10° 自由区的工作枪轴偏航约束，原 VD14 奖励/模型/驱动/PPO/AMP/视觉不改。[修改、10000轮预算、TensorBoard与完整续训](VD19_FROM_VD14_REFINEMENT_20261118.md)。本次固定4250轮CPU MuJoCo完成30秒，但左前脚有效摆动不足、重复步和枪尖稳定性不合格，[阶段检查](../../rl_sar_b2_z1/docs/reports/vd19/VD19_STAGE_REVIEW_20261118.md)。训练继续，不改奖励、不更换部署。VD15/16/17/18和全部检查点保留。

2026-11-17 的 VD18 任务信号方案仅作管线验证，未正式长训；本轮用户改选 VD14 基线，不再将 VD18 列为当前推荐。[原方案](VD18_DENSE_TRACKING_20261117.md)保留。

2026-11-17 **VD16当前末次保存6599，已做好Play／MuJoCo入口**：原正式模型保存到3600，再恢复追加3000轮，并非完整10000轮预算。Isaac名义／mixed和MuJoCo真值均30秒完成，重复迈腿改善、净空偏低；双视觉9.12秒工作点跳变停止，未验收。[命令与实测](../../rl_sar_b2_z1/docs/reports/vd16/VD16_PLAY_MUJOCO_20261117.md)。[原负载／步态平衡修改、训练与恢复](VD16_LOAD_BALANCE_TRAINING_20261116.md)。VD16配置与模型保留作对照，不续训或改写；新候选见上方VD17，不替换默认actor。

2026-11-16 **VD15步态候选已完成8000轮，最终7999**：针对低抬脚和同侧重复补步，继承VD14模型／姿态／枪尖稳定约束。已做好Play与RHANet双视觉MuJoCo独立入口：[命令与实际结果](../../rl_sar_b2_z1/docs/reports/vd15/VD15_PLAY_MUJOCO_20261116.md)。抬脚提高，冲击仍偏大，未替换旧默认actor；不自动追加训练。[原训练、TensorBoard和恢复命令](VD15_SWING_RHYTHM_TRAINING_20261116.md)。VD14及其部署全部保留。

此前对照为 **VD14最终5999：75cm夹持点／0.95m工作距离**。已完成6000轮和两端30秒动作回放；后部下沉／前脚过窄明显改善，原双视觉2.66秒接地保护的后续修正及完成样本均见下方VD14记录。`CODE_VERSION.json` 记录的是VD5已同步基线，不能用它推断当前候选。

姿态奖励与恢复方式见[VD14训练说明](VD14_POSTURE_TRAINING_20261116.md)，[本次Play与视觉证据](../../rl_sar_b2_z1/docs/reports/vd14/VD14_PLAY_MUJOCO_20261116.md)。VD13原模型／配置保留；连续视觉未验收，不为视觉接口问题盲改奖励或续训。

## 日常入口

- [VD16负载／步态平衡候选：训练设置、长训与恢复](VD16_LOAD_BALANCE_TRAINING_20261116.md)，入口 [scripts/train_vd16.sh](../scripts/train_vd16.sh)。
- [VD15步态候选：固定配置8000轮、TensorBoard和中止恢复](VD15_SWING_RHYTHM_TRAINING_20261116.md)。
- 当前独立播放：[scripts/play_vd16.sh](../scripts/play_vd16.sh)；[VD16双视觉MuJoCo及结果](../../rl_sar_b2_z1/docs/reports/vd16/VD16_PLAY_MUJOCO_20261117.md)。VD15保留：[scripts/play_vd15.sh](../scripts/play_vd15.sh)；[原结果](../../rl_sar_b2_z1/docs/reports/vd15/VD15_PLAY_MUJOCO_20261116.md)。
- [VD14姿态候选：训练、TensorBoard和中止恢复](VD14_POSTURE_TRAINING_20261116.md)。
- [VD13配置、训练、TensorBoard和中止恢复](VD13_MOUNT75_TRAINING_20261115.md)。
- VD14保留对照：[scripts/play_vd14.sh](../scripts/play_vd14.sh)；[实际结果与MuJoCo命令](../../rl_sar_b2_z1/docs/reports/vd14/VD14_PLAY_MUJOCO_20261116.md)。
- 保留的训练入口：[scripts/train_vd13.sh](../scripts/train_vd13.sh)，本次没有追加训练。
- [文档索引](README.md)、[脚本索引](../scripts/README.md)、[测试说明](../tests/README.md)。
- [新安装验证与训练决定](../../rl_sar_b2_z1/docs/reports/vd13/VD13_MOUNT75_DECISION_20261115.md)。

## 保存位置

`source/` 保存任务与资产，`scripts/rsl_rl/` 保存共用训练实现，`logs/rsl_rl/` 保存训练日志和检查点，`outputs/` 保存诊断结果。全部保留；不要在训练期间切换／恢复其他源码版本。

旧版本方案见 [历史归档](archive/README.md)。旧训练shell已移入 `scripts/archive/<版本>/`，原路径保留兼容软链接。存在历史入口不等于建议重训，也不能把旧模型直接用于新安装。

## 历史迁移记录

原工作区合并、源码快照、VD3复现及旧目录映射的完整记录保存在 [2026-11-05迁移记录](archive/workspace/TRAINING_WORKSPACE_20261105.md)。本次整理与原文备份见 [维护记录](maintenance/README.md)。

仿真验收须检查枪尖摆动、落脚冲击和双视觉跟踪。当前未替换默认actor；未经新授权不做板载同步或实机运动。
