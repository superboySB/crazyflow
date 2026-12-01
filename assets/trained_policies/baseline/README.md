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
| 保存的训练配置 | [`agent.yaml`](agent.yaml)、[`env.yaml`](env.yaml)；USD 路径已改为仓库内资产 |
| 原始面板截图 | [`evidence/rl.png`](evidence/rl.png) |
| 全历史曲线与标量 | [`training-curves.png`](evidence/training-curves.png)、[`tensorboard.json`](evidence/tensorboard.json)、[`tensorboard-scalars.csv`](evidence/tensorboard-scalars.csv) |
| 检查点与训练细节 | [`checkpoint.json`](evidence/checkpoint.json)、[`training.json`](evidence/training.json) |
| 历史媒体说明 | [`media.json`](evidence/media.json)、[`historical-play.png`](evidence/historical-play.png) |
| 文件清单、大小和哈希 | [`manifest.json`](evidence/manifest.json) |

![原始训练面板截图](evidence/rl.png)

全历史曲线未平滑，虚线为检查点 36825：

![完整历史训练曲线](evidence/training-curves.png)

原始事件、视频、pickle、ONNX 与重复导出归档在 Git 忽略的 `outputs/sim2sim/baseline-reference/`；原始事件复用于 `outputs/sim2sim/tensorboard/`。上述可读证据与必要权重随仓库保留，原始大文件不随 Git 分发。归档清单记录全部 10 个原始文件，共 91,684,204 bytes。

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
