# B2+Z1 训练文档

**VD22**：[步态→机械臂→焊缝跟踪的课程、训练与验收](VD22_STAGED_CURRICULUM_20261118.md)。原机械臂阶段和 [减弱落脚前惩罚实验](VD22_ARM_SOFT_DESCENT_20261119.md) 的最终策略均未通过步态验收。新 [机械臂精简奖励对照](VD22_ARM_REWARD_LITE_20261119.md) 已验证入口，未开训。

**VD21**：从 VD20 1000 迁移，拆分前进跟踪和持续侧漂惩罚，保留枪轴、AMP、步态奖励、模型和保护。[长训、TensorBoard 与续训](VD21_SPLIT_VELOCITY_20261118.md)。正式训练已启动，本次未改动。VD20 由用户中途停止，末次保存 2500；[固定直线复现走慢](VD20_FIXED_STRAIGHT_REVIEW_20261118.md)，不沿用 2500 续训。下方 VD19“正在运行”为此前阶段快照。

**2026-11-18，VD19正式训练正在运行，从 VD14 5999 迁移**。只新增较轻的25mm摆动峰值净空及±10°工作枪轴偏航软约束，保留VD14的落脚/姿态/TCP、PPO/AMP和视觉链路；不使用VD15/16整套奖励，也不修改默认关节角。[训练、TensorBoard、续训和边界](VD19_FROM_VD14_REFINEMENT_20261118.md)。固定4250轮CPU MuJoCo完成30秒，但前腿摆动和枪尖稳定性不合格，[阶段结果](../../rl_sar_b2_z1/docs/reports/vd19/VD19_STAGE_REVIEW_20261118.md)。训练继续、奖励未改，旧VD14部署保持不变。

此前 VD18 低速/枪尖任务信号候选保留，未启动正式长训，本轮不采用该从头训练路线。[原方案](VD18_DENSE_TRACKING_20261117.md)及 [VD17 原对照证据](VD17_AMP_REFERENCE_20261117.md)不删除。

**2026-11-17，VD16当前末次保存6599，Play与MuJoCo独立入口已做好**：名义／mixed的Isaac和MuJoCo真值动作均完成30秒；重复迈腿改善，但抬脚偏低、冲击未全面改善。双视觉9.12秒因工作点跳变停止，未验收。[命令与实测](../../rl_sar_b2_z1/docs/reports/vd16/VD16_PLAY_MUJOCO_20261117.md)；[原训练与恢复说明](VD16_LOAD_BALANCE_TRAINING_20261116.md)。未达原10000轮预算，不据此宣称收敛，不自动续训或更换默认actor。

**VD15正式8000轮已完成，最终7999**：已提供Play与RHANet双视觉MuJoCo独立入口，两端动作和双视觉30秒样本完成。抬脚提高，但砸地仍未解决，不替换旧默认actor。[启动命令与实际结果](../../rl_sar_b2_z1/docs/reports/vd15/VD15_PLAY_MUJOCO_20261116.md)；[训练、TensorBoard和中止恢复](VD15_SWING_RHYTHM_TRAINING_20261116.md)。现有VD14播放／部署保留作对照。

此前 **VD14最终5999（75cm夹持点）** 保留对照。两端姿态回放改善；视觉接口修正后挥杆减轻，支持不足零行走等待／恢复的60秒样本完成，未完成验收。目录名 `b2_z1_VD2` 不代表只包含VD2；`CODE_VERSION.json` 保留VD5历史基线，不代表当前候选。此前源码与模型见 [VD14 GitHub快照](VD14_GITHUB_SYNC_20261116.md)，本次VD15尚未上传。

| 用途 | 入口 |
| --- | --- |
| VD16末次6599：Play、MuJoCo动作／真实双视觉 | [启动命令、实测与未解决问题](../../rl_sar_b2_z1/docs/reports/vd16/VD16_PLAY_MUJOCO_20261117.md) |
| VD15最终7999：Play与双视觉MuJoCo | [启动命令、实跑和边界](../../rl_sar_b2_z1/docs/reports/vd15/VD15_PLAY_MUJOCO_20261116.md) |
| 当前VD14：Play、MuJoCo及双视觉实跑结果 | [启动命令与实际结果](../../rl_sar_b2_z1/docs/reports/vd14/VD14_PLAY_MUJOCO_20261116.md) |
| VD14姿态候选：已完成6000轮，最终5999 | [修改、训练、TensorBoard、中止恢复](VD14_POSTURE_TRAINING_20261116.md) |
| 当前VD13：Play、MuJoCo命令与真实结果 | [播放／视觉记录](../../rl_sar_b2_z1/docs/reports/vd13/VD13_PLAY_MUJOCO_20261116.md) |
| 当前VD13：配置、训练、TensorBoard、中止恢复 | [VD13训练说明](VD13_MOUNT75_TRAINING_20261115.md) |
| 新安装验证与为什么需要训练 | [VD13候选报告](../../rl_sar_b2_z1/docs/reports/vd13/VD13_MOUNT75_DECISION_20261115.md) |
| 两个工作区、保存位置与日常入口 | [工作区说明](TRAINING_WORKSPACE.md) |
| VD12最终模型与视觉失败对照 | [最终Play](../../rl_sar_b2_z1/docs/reports/vd12/VD12_FINAL_PLAY_MUJOCO_20261114.md)、[双视觉记录](../../rl_sar_b2_z1/docs/reports/vd12/VD12_VISION_DEPLOYMENT_20261114.md) |
| 历代训练方案／VD5发布记录 | [历史归档](archive/README.md) |
| 各版本效果与失败证据 | [阶段评估](../../rl_sar_b2_z1/docs/reports/README.md) |
| 脚本、共用工具与测试 | [脚本索引](../scripts/README.md)、[测试说明](../tests/README.md) |
| 曲线跟踪设计背景 | [base_curve_tracking.md](base_curve_tracking.md) |
| 本次整理、备份与恢复 | [维护记录](maintenance/README.md) |

当前VD14只在训练前修改姿态奖励，后续没有再改奖励或追加短训。部署侧已补传感器局部运动补偿、像素证据、四元数符号连续性及后视等待／恢复；动作回放和有限视觉样本不代表连续视觉、砸地或收敛验收通过。默认actor未替换，不涉及板载操作；VD13条目保留作对照。

日常说明放在 `docs/`；阶段评估放在 `docs/reports/<版本>/`；已被替代的方案放在 `docs/archive/<版本>/`。历史记录的“当前”“已同步”等表述只对应原日期。
