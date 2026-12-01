# Crazyflow ToF 策略

本目录保存上轮已评测的 `esdf_speed_v1` 策略：`policy.npz` 为原生 JAX 文件，`policy.pt` 为同一模型的 Torch actor/critic 与各自归一化导出。它们用于推理；恢复 Optax 训练需要输出目录中的完整 `checkpoint.msgpack`。

## 训练来源

| 项目 | 数值 |
| --- | --- |
| 初始化 | 随机 seed 42；未加载 baseline 权重、轨迹或归一化 |
| 动力学 | 原生 `cf21B_500`，43.4 g，RPM / RK4，未做实机辨识 |
| 时序 | 策略 15 Hz / 物理 150 Hz |
| PPO | 2048 环境 × 120 步；16 minibatches × 5 epochs |
| 保存位置 | 第 12,750 次更新，3,133,440,000 次交互 |
| 地图 | 28 张固定混合密度地图，无课程 |
| 网络 | Actor 344→256→256→128→64→4，ELU；critic 输入 434 |
| 归一化 | 仅自身在线采样，约一亿样本后冻结 |
| 资源 | RTX PRO 5000 72GB；约 3.0 小时；观测训练进程峰值 1782 MiB |

此版本速度项为 `e=(speed−target_speed)/reset_speed`、`−0.75×where(e>0,e,e²)`。其余奖励组为进展、ESDF 净空、动作平滑与终止。当前 [`config/training.yaml`](../../../config/training.yaml) 已采用 `esdf_brake_v2` 改善超速制动，不能用它逐位复现本快照。当前接口与随机化见[设计文档](../../../docs/task-design.md)。

## 完整回合评测

| 评测 | 本模型 | Baseline |
| --- | --- | --- |
| Crazyflow 两张新地图 | 495/512 | — |
| Isaac 配对，42–46 | 152/160 | 155/160 |
| Isaac 新留出，14201–14203 | 91/96 | 95/96 |

Isaac 使用原始任务默认起始间距 1.5 m；每种子 32 个首回合、共享一张地图，并核验初始场景哈希。没有超时或失稳，失败均为碰撞。仍观察到超速和更多近障碰撞，不能把接近的成功率解释为所有控制行为相同。视频包含失败案例，见[主 README](../../../README.md)。

机器可读的训练信息、逐种子结果和模型 SHA256 见 [`source.json`](source.json)。后续更好的模型评测完成后，应同时替换 NPZ/PT 并更新该记录；中间模型和完整训练状态不放入此目录。
