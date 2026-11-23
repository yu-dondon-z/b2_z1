# 当前VD22策略

来源：`b2_z1_vd22_staged_amp/2026-11-20_11-02-00_vd22_track_rear_fov_from_mid25_999/model_5000.pt`。

- `model_5000.pt`：原始训练检查点，SHA256 `9f087690e4f2ddb158f840879aa458fe523828315393c8c47dfe05fdabb4cb62`。
- `policy.pt`：当前部署候选包中的TorchScript actor，70维输入、18维动作输出；不是直接驱动力矩。
- `params/env.yaml` / `params/agent.yaml`：该训练运行保存的环境与算法配置。
- `profile.json`：当前部署包使用的观测/动作与工具配置元数据，不是完整控制程序。

这是当前选用策略的归档，不代表带枪实机完整流程验收通过。当前展收臂SDK测试不运行该actor。克隆后如继续训练，应明确传入本检查点路径并核对任务及恢复方式；不要把其当作任意阶段的默认起点。
