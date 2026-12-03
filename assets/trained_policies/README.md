# 预训练策略

默认使用已重新评测的单 GPU APPO；本地 Crazyflow 同步 PPO 与原始 CrazyRL 作为两个冻结参照单独保留。2026-12-04 新候选未通过替换标准，保留原 APPO 权重与 TB，详见[完整复验](../../docs/verification-20261204.md)。

| 文件 | 用途 | 来源 |
| --- | --- | --- |
| [`appo/policy.npz`](appo/policy.npz) | 默认 JAX / MuJoCo 模型 | [APPO 训练、耗时与配对评测](appo/README.md) |
| [`appo/policy.pt`](appo/policy.pt) | 同次导出的 Torch / Isaac 模型 | [完整来源与文件哈希](appo/source.json) |
| [`crazyflow/policy.npz`](crazyflow/policy.npz) | JAX / MuJoCo | [训练与评测说明](crazyflow/README.md) |
| [`crazyflow/policy.pt`](crazyflow/policy.pt) | 同一策略的 Torch 导出 / Isaac | 与 NPZ 配对 |
| [`baseline/model_36825.pt`](baseline/model_36825.pt) | CrazyRL 原始 Torch 检查点 / Isaac | [来源、配置与曲线](baseline/README.md) |

三组策略 actor 均为 344 维输入、4 维原始姿态动作，各自携带自身归一化，不能互换统计。接口定义见[任务设计](../../docs/task-design.md)。

附带 Crazyflow PPO 模型与当前 APPO 任务均使用 `esdf_speed_v1`；动力学与 MDP 保持一致，训练算法与进度分别记录。`crazyflow/policy.npz`、`crazyflow/policy.pt` 及其来源记录保持冻结，APPO 部署时使用自身同次导出的 NPZ/PT 与归一化。三组原始或已明确纠正横轴的真实 TensorBoard 均随各自模型保存。四组本次完整训练状态留在忽略目录 `outputs/`，旧的无用中间状态按已核验的清单清理，历史日志与必要源码另行归档。

运行命令见[主 README](../../README.md)。
