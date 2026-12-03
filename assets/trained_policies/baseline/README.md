# CrazyRL 官方 baseline

`model_36825.pt` 来自 CrazyRL 的 `assets/replementation/rl/model_36825.pt`，来源快照为 `9333442c18fa15799adac7e02988a978aeaf97b9`。本项目保留原始权重，未重新训练 baseline；资产未记录当初训练启动时的代码 commit。

SHA256：`7c3ecc53bf468989789b1deee0c3efd6856438604aa5b0f19e35693527d15cc3`。

## 模型如何训练

Isaac Lab / RSL-RL **PyTorch PPO**，`static_goals` 任务、26,000 环境、每环境 120 步、200 minibatches、5 epochs，使用障碍密度与悬停课程。Actor 为 344 维输入、四维原始姿态动作；critic 输入 434；ELU 网络 `[256,256,128,64]`，经验归一化与自适应学习率，配置初值 `5e-4`。

检查点 `iter=36825`，对应历史 TensorBoard 的累计记录时间约 **731,635 秒（203.23 小时）**。此时在线成功指标约 92.77%，不是离线评测成绩。日志共有 35 个标量标签，最后迭代 36845；日志末尾与该模型保存时刻不同。原始 GPU 型号及峰值显存未记录。

保存配置上限 `max_iterations=100000`，存在旧恢复选择字段，无法仅凭配置证明所有历史迭代均从随机网络开始。TensorBoard 是日志工具；该策略由 PyTorch 训练，并非 TensorFlow。

## 配置与来源证据

| 内容 | 文件 |
| --- | --- |
| 原始完整 RSL 检查点 | [`model_36825.pt`](model_36825.pt) |
| 原始完整 TensorBoard 事件 | [`tensorboard/`](tensorboard/)；81,883,824 bytes，保留原始字节 |
| 保存的训练配置 | [`agent.yaml`](agent.yaml)、[`env.yaml`](env.yaml)；USD 路径已改为仓库内资产 |
| 原始面板截图 | [`evidence/rl.png`](evidence/rl.png) |
| 全历史曲线与标量 | [`training-curves.png`](evidence/training-curves.png)、[`tensorboard.json`](evidence/tensorboard.json)、[`tensorboard-scalars.csv`](evidence/tensorboard-scalars.csv) |
| 检查点与训练细节 | [`checkpoint.json`](evidence/checkpoint.json)、[`training.json`](evidence/training.json) |
| 历史媒体说明 | [`media.json`](evidence/media.json)、[`historical-play.png`](evidence/historical-play.png) |
| 部署文件清单、大小和哈希 | [`source.json`](source.json)；历史上游归档清单见 [`manifest.json`](evidence/manifest.json) |

![原始训练面板截图](evidence/rl.png)

全历史曲线未平滑，虚线为检查点 36825：

![完整历史训练曲线](evidence/training-curves.png)

原始权重及原始完整事件随 Git、Docker 与 wheel 分发；两者没有重新训练或重写。事件 SHA256 为 `2f7a310383d85593b93c5aae13390289f6f31e9de23088446b79a93e91ebf6d5`，共 35 个标量标签、1,287,560 条标量记录。

在项目根目录查看原始日志：

```bash
./crazyrl tensorboard --logdir assets/trained_policies/baseline/tensorboard --port 6008
```

普通标签横轴是原始 PPO 迭代索引，`Train/mean_reward/time` 与 `Train/mean_episode_length/time` 两个标签横轴为累计训练秒数；[逐标签单位](evidence/tensorboard.json)保留这一区别。日志包含检查点之后的 20 次迭代，不能把最后一条记录当作该权重的保存时刻。比较每环境策略步时，用[显式转换工具](../../../docs/tensorboard.md)另建视图，不改写原始事件。

历史导入清单记录 10 个上游原始文件、共 91,684,204 bytes；这是当时归档的范围，不是当前部署文件数。运行、推理及查看原始曲线不需要忽略目录中的视频、pickle、ONNX 或重复导出。来源快照标识导入资产版本，无法据此断言历史训练使用了该代码 commit、从随机权重开始，或具有相同的硬件和采样预算。

## 加载与比较

完成独立 Isaac 镜像构建后，在项目根目录运行：

```bash
./crazyrl sim2sim play --policy assets/trained_policies/baseline/model_36825.pt --gui --num-envs 8
```

自己的 PT 与该 baseline 配对比较：

```bash
./crazyrl sim2sim compare --policy outputs/my-tof/policy.pt --num-envs 32 --seed 42 --output outputs/sim2sim/my-tof-seed42
```

完整使用步骤与本次离线成绩见[主 README](../../../README.md)。任务代码与必要资产在 [`sim2sim/reference/`](../../../sim2sim/reference/)，来源、许可证与哈希在 [`provenance.json`](../../../sim2sim/provenance.json)；无需外部工程或其运行环境。
