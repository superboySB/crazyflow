# 预训练策略

仅保留一组经评测的 Crazyflow NPZ/PT，以及原始 CrazyRL baseline。

| 文件 | 用途 | 来源 |
| --- | --- | --- |
| [`crazyflow/policy.npz`](crazyflow/policy.npz) | JAX / MuJoCo | [训练与评测说明](crazyflow/README.md) |
| [`crazyflow/policy.pt`](crazyflow/policy.pt) | 同一策略的 Torch 导出 / Isaac | 与 NPZ 配对 |
| [`baseline/model_36825.pt`](baseline/model_36825.pt) | CrazyRL 原始 Torch 检查点 / Isaac | [来源、配置与曲线](baseline/README.md) |

两策略 actor 均为 344 维输入、4 维原始姿态动作，各自携带自身归一化，不能互换统计。接口定义见[任务设计](../../docs/task-design.md)。

附带 Crazyflow 模型和默认训练配置均使用 `esdf_speed_v1`，默认预算对应本模型第 12,750 次更新的保存进度。后续评测通过后，成对替换 `crazyflow/policy.npz`、`crazyflow/policy.pt` 并更新来源记录。本模型的原始 TensorBoard 曲线保存在 [`crazyflow/tensorboard/`](crazyflow/tensorboard/)；完整训练状态与中间模型保存在忽略目录 `outputs/`。

运行命令见[主 README](../../README.md)。
