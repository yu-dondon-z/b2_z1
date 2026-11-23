# Task-Prioritized Whole-Body Learning 对 VD22 的借鉴

> 参考论文：**Reinforcement Learning Based Multi-Terrain Adaptive Whole-Body Control for a Quadruped Manipulator**
> （Yanzhou Jin 等，arXiv:2610.23548）
> 核心配方：**任务优先级（soft priority）+ 领域随机化 + 重力参考的末端姿态**，全程无 AMP、无参考运动。

---

## 1. 对 "arm 摆动搞坏步态 + AMP 失效" —— 最有价值的一条

论文的核心机制叫 **task-prioritized whole-body learning**：

```
优先级：身体调节 ≻ 运动 ≻ 操作（Body ≻ Loco ≻ Mani）
```

实现是**软门控**，不是硬删除：

- `λ_upright = min( max(-gᵀe_z, 0) / c₀, 1 )` —— 身体越歪，运动 + 操作奖励同时被压低
- `λ_loco = min( R_loco / c₁, 1 )` —— 运动表现越差，操作奖励被压低
- 最终奖励：`r = R_body + λ_upright·R_loco + λ_upright·λ_loco·R_mani`

这直接回应了"删掉步态惩罚是不干扰 AMP"的本义：结果是步态失去了唯一锚点。论文的做法正好相反 —— **保留 body 项（足清空、接触力、身体姿态、动作平滑、关节限位、力矩），并且永远权重 1**，而是让"操作奖励"在底盘被扰动时**自动让位**：不是让 arm 的需求盖过底盘，而是 arm 的需求主动退后。

**落到 VD22：**

- 与其把 `vd9 / vd20 / vd14 / vd12` 删掉，不如恢复 body 项，给 `R_mani`（TCP 跟踪）乘上 `λ_upright·λ_loco` 门控。
- 底盘稳时 arm 全力跟踪焊缝；底盘一被 arm 摆歪，TCP 奖励自动降权，策略会先稳住底盘再抓焊缝。
- 与"不能减少摆幅、不能加参考 clip"的约束完全兼容。

---

## 2. 对 "偏着走 / 路径重生导致 cross-track 信号为零" —— 两处可借鉴

### 2.1 末端位置用 body frame，姿态用 gravity/world frame

- 末端位置用 **body 系**：不依赖全局定位、随底盘移动仍保持可到达。
- 末端姿态锁 **重力系 / world 系**：防止底盘一歪，枪头跟着歪。
- VD22 的焊缝跟踪若 EE 目标全在 world 系（还要 8–10s 重生），正是"偏着走"的温床。
- **姿态锁重力系**这条对焊接枪尤其关键（枪轴要始终朝下 / 朝焊缝）。

### 2.2 速度指令用显式 xy + yaw 的指数跟踪

- 用标准 Isaac Lab 式的 **xy + yaw 指数跟踪**，而不是 xy 联合范数。
- 对应教训：`track_lin_vel_xy std=0.5` 把前向速度搞得不敏感，去掉 `PersistentLateralDrift` 后失去侧向控制。
