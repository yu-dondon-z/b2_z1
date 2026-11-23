# 独立训练分析

这些工具从主 `scripts/` 移入此目录，按需运行。以下命令从项目根目录执行，依赖原有 Python 环境和输入数据。

| 脚本 | 用途 |
| --- | --- |
| [play_vd22_checked.py](play_vd22_checked.py)、[review_vd22_stage.py](review_vd22_stage.py) | VD22 阶段和练习检查、首回合 200 Hz 评估，区分沿线实速、净空、落脚冲击与枪尖横摆；非视觉部署 |
| [play_vd20_checked.py](play_vd20_checked.py)、[review_vd20_straight.py](review_vd20_straight.py) | VD20 保存策略的 Isaac 回放和 VD14/VD20 固定直线对照；`--fixed-straight` 仅用于诊断，保留启动与原保护；[结果](../../docs/VD20_FIXED_STRAIGHT_REVIEW_20261118.md) |
| [review_vd20_alignment.py](review_vd20_alignment.py) | 既有200Hz root／实际编码器FK及50Hz命令的机身斜行、枪轴偏航和旧轨迹奖励量级复算；不跑物理／训练，复算不冒充新策略效果 |
| [vd19_play_contract.py](vd19_play_contract.py) | VD19独立MuJoCo诊断的真实实验／奖励profile／模型与课程校验；固定阶段4250轮，未通过步态检查，不是双视觉部署 |
| [audit_amp_reference.py](audit_amp_reference.py) | 只读对照 `dual_cmd`、已有TensorBoard奖励和19个专家动作的判别评分；明确区分奖励率／混合后每步贡献，不从平均D伪造历史风格奖励 |
| [play_vd16_checked.py](play_vd16_checked.py)、[vd16_play_contract.py](vd16_play_contract.py) | 从`../play_vd16.sh`启动；固定实际6599，核对真实实验、保存的balance／gait／姿态奖励及完整模型／课程／驱动，旧入口不变 |
| [review_vd16_balance.py](review_vd16_balance.py) | 既有200Hz首次episode的实际18轴FK管体COM／任务横向偏差、roll及左右真实飞行阶段基座高度；缺失证据不填零，MuJoCo原生力相位对齐 |
| [review_vd15_stage.py](review_vd15_stage.py) | VD15／VD16已有日志的摆动净空／重复／落脚事件及枪尖高频比较，仿真内部共同窗口，不重跑旧基线；[VD16结果](../../../rl_sar_b2_z1/docs/reports/vd16/VD16_PLAY_MUJOCO_20261117.md) |
| [replay_vd15_gait.py](replay_vd15_gait.py) | 用VD15同一接触事件逻辑分析既有200Hz足端日志；不启动物理／训练，缺速度命令时明确假设移动门控，不冒充精确训练回报 |
| [play_vd14_checked.py](play_vd14_checked.py)、[vd14_play_contract.py](vd14_play_contract.py) | 从`../play_vd14.sh`启动；固定最终5999，额外核对VD14实际姿态奖励及profile，复用不变的75cm物理模型 |
| [review_vd14_play.py](review_vd14_play.py) | 离线比较已有30秒连续首次episode：完整URDF FK、机身系有符号前脚宽、髋高度／倾角、枪尖频带与相位对齐落脚，不重跑物理 |
| [play_vd13_checked.py](play_vd13_checked.py)、[vd13_play_contract.py](vd13_play_contract.py) | 从`../play_vd13.sh`启动；最终6199／75cm安装，复用已测试Play循环，先校验VD13专用模型、TCP和完整地面课程 |
| [analyze_vd8_training.py](analyze_vd8_training.py) | VD8 TensorBoard 标量与检查点阶段统计 |
| [analyze_vd9_training.py](analyze_vd9_training.py) | VD9 TensorBoard 标量与检查点阶段统计 |
| [evaluate_vd2_mujoco.py](evaluate_vd2_mujoco.py) | 历史 VD2 检查点开环速度评估，依赖 `/home/dong/b2_z1/scripts/vision` |
| [play_vd12_checked.py](play_vd12_checked.py) | 从`../play_vd12_checked.sh`启动；真实VD12 Isaac评估，保留课程／终止及200 Hz pre-reset日志，不训练或导出 |
| [analyze_vd12_play.py](analyze_vd12_play.py) | CPU分析上述日志；使用明确的WORLD频带和触地协议，无匹配基线不宣称改善或部署 |
| [render_vd12_recorded_play.py](render_vd12_recorded_play.py) | 完整实际18轴与root状态的CPU FK简化视频；仅展示姿态，不冒充实时Isaac或MuJoCo动力学 |

```bash
python scripts/diagnostics/analyze_vd9_training.py --help
python scripts/diagnostics/analyze_vd8_training.py --help
```

仿真探测脚本仍位于 `scripts/rsl_rl/`，见 [脚本索引](../README.md)。静态资产测试已统一到 `tests/`。
