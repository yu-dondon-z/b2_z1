# 训练回归测试

VD22：三阶段练习配比、实际路线曲率、动臂目标、跨阶段迁移和同阶段恢复：

```bash
/home/dong/anaconda3/envs/env_isaaclab/bin/python -B -m unittest discover -s tests -p test_vd22_staged.py -v
```

VD21：前进与侧向解耦、零均值侧摆与持续漂移、分环境重置、旧奖励不变及迁移身份：

```bash
/home/dong/anaconda3/envs/env_isaaclab/bin/python -B -m unittest discover -s tests -p test_vd21_split_velocity.py -v
```

VD20：±3°枪轴容差、前向／侧向不同尺度、非零侧移指令、VD14模型与PPO/AMP不变、VD19净空目标保留、严格迁移／保存／恢复及真实pre-reset指标：

```bash
/home/dong/anaconda3/envs/env_isaaclab/bin/python -B -m unittest discover -s tests -p test_vd20_alignment.py -v
```

[修改与训练说明](../docs/VD20_ALIGNMENT_20261118.md)。程序检查不是动作改善或收敛证明。

VD19：±10° 自由区、偏航/俯仰解耦和四元数翻号、竖直退化不逃避惩罚、真实净空事件计量、VD14 原配置不变、严格迁移/完整恢复及 pre-reset 日志：

```bash
/home/dong/anaconda3/envs/env_isaaclab/bin/python -B -m unittest discover -s tests -p test_vd19_refinement.py -v
```

程序检查不替代步态或视觉验收；[当前 VD14→VD19 训练说明](../docs/VD19_FROM_VD14_REFINEMENT_20261118.md)。

VD18：低速站立收益、远近两尺度 TCP 信号、真实 pre-reset/全程与稳态样本统计、AMP 实际 runner 日志及同版本严格恢复：

```bash
/home/dong/anaconda3/envs/env_isaaclab/bin/python -B -m unittest discover -s tests -p test_vd18_tracking.py -v
```

仅验证程序，不代表训练效果。[训练与恢复说明](../docs/VD18_DENSE_TRACKING_20261117.md)。

VD17：显式20项奖励白名单、19个专家文件/AMP观察顺序与上游一致、真实混合奖励账目、旧版本兼容及严格恢复：

```bash
/home/dong/anaconda3/envs/env_isaaclab/bin/python -B -m unittest discover -s tests -p test_vd17_reference.py -v
```

管线检查不是步态／收敛验收；[训练说明](../docs/VD17_AMP_REFERENCE_20261117.md)。

VD16：任务相对管体质心、左右摆动频率／占空比／阶段高度、缺失阶段证据、停止门控、真实200Hz计量及严格保存／恢复：

```bash
/home/dong/anaconda3/envs/env_isaaclab/bin/python -B \
  -m unittest discover -s tests -p test_vd16_balance.py -v
```

实际启动／恢复检查与验收边界见 [VD16训练说明](../docs/VD16_LOAD_BALANCE_TRAINING_20261116.md)，不代表效果或收敛验收。

2026-11-17：VD12～VD16 CPU回归204项通过。VD16新增播放入口的真实实验／保存奖励／旧模型拒绝与双窗口默认等9项检查位于MuJoCo仓库 `tests/test_vd16_play_entries.py`，已通过；[当前6599实跑](../../rl_sar_b2_z1/docs/reports/vd16/VD16_PLAY_MUJOCO_20261117.md)中连续视觉仍未通过，不能用单元测试替代动态验收。

VD15：实际200Hz接触的摆动识别、峰值净空、重复摆动、停止门控、事件计量、版本迁移／同版本恢复及启动参数：

```bash
/home/dong/anaconda3/envs/env_isaaclab/bin/python -B \
  -m unittest discover -s tests -p test_vd15_gait.py -v
```

启动／恢复及不学习回放记录见[VD15训练说明](../docs/VD15_SWING_RHYTHM_TRAINING_20261116.md)，不代表效果收敛。

现有 `test_*.py` 覆盖 AMP、曲线跟踪、课程状态、VD3–VD9 奖励与模型契约，属于可重复的回归检查，按原路径保留。它们需要的依赖不同，应按相关变更选择测试。

VD10 静态资产测试已从 `scripts/test_vd10_hollow_gun_asset.py` 移到本目录，使用带 `trimesh` 的 Python 环境：

```bash
python -m unittest discover -s tests -p 'test_vd10_hollow_gun_asset.py' -v
```

这类单元检查不启动训练，也不代表已通过完整仿真或实机验证。新回归测试放在 `tests/`；手动诊断和一次性分析放到 [scripts/diagnostics/](../scripts/diagnostics/README.md)。

VD13的10项独立检查覆盖75cm法兰偏移、平行轴惯量、旧模型保留、TCP、启动参数与同版本恢复契约：

```bash
/home/dong/anaconda3/envs/env_isaaclab/bin/python -B \
  -m unittest discover -s tests -p test_vd13_mount75.py -v
```

实际保存／恢复还做过8环境2+1轮管线检查，非收敛评估；见[训练说明](../docs/VD13_MOUNT75_TRAINING_20261115.md)。

VD14的18项CPU检查覆盖姿态奖励、坐标变换、独立配置、加载互斥、检查点保存和恢复，另有5项离线Play姿态测量测试（共23项）；实际Isaac／MuJoCo和视觉失败记录见[最终Play](../../rl_sar_b2_z1/docs/reports/vd14/VD14_PLAY_MUJOCO_20261116.md)。

```bash
/home/dong/anaconda3/envs/env_isaaclab/bin/python -B \
  -m unittest discover -s tests -p 'test_vd14*.py' -v
```
