# 蒸馏到不读线速度的 RGB 策略

[DAgger 训练器](../zuanfeng/dagger.py)每一步都请冻结的状态教师给当前动作打标签。随着训练推进，学生执行动作的概率上升，教师逐渐看到更多由学生偏差造成的状态。每轮只用刚采到的轨迹更新学生，验证和回放时由学生独立飞行。

## 与原方法的对应

参考 [Wu 等的 Science Robotics 论文](https://doi.org/10.1126/scirobotics.aeb0180)和[预印本的方法及表 S3](https://arxiv.org/html/2604.05828v2)，同时核对本地 `last_PreciseDroneRL` 的 `f80ae2e`。这里把其中的视觉蒸馏流程移植到 Crazyflow 的窄缝任务，有以下取舍。

| 原代码位置 | 本实现 |
|---|---|
| `distill/pixel_env_wrapper/wrapper.py` 的 `construct_obs_dict` | 沿用关闭线速度的设置。每帧只看 RGB、机体 roll/pitch 和上一条实际执行的四维动作。输入中没有深度、线速度、角速度、真值门姿、参考轨迹或时间索引。 |
| `distill/algorithm/model.py` 的 `PixelRNN` | 用[固定的 8 维 RGB 图像矩](vision.md)替换 CNN，拼上 6 维非图像输入并投影到 128 维。单层 GRU 默认 96 维，输出端再拼一次这 6 维量。每次起飞时清零记忆，初始旧动作是悬停。 |
| `distill/rnn_runner.py` | 选用仓库的 BPTT 状态教师 `refine.npz`。第 1 轮全部执行教师动作，此后每轮乘 `--decay`，默认为 0.9。原代码每帧只抽一次，这里各环境独立抽取。 |
| `distill/algorithm/rnn_dagger.py` 的 `compute_losses` | 在归一化动作空间计算带位置权重的对角高斯负对数似然。保留原来四档权重，按本任务的约 1.5 米起始距离调整分段。 |

学生输出用 `tanh` 限幅，映射为 roll/pitch 各 ±30°、偏航角速度 ±120°/s 和 0–1 油门。采集时仅给学生动作加探索噪声，归一化标准差为 `--noise × (1, 1, 0.15, 0.7)`。验证和推理用确定性的均值。拟合教师时另有四个可学习的全局对数标准差，截断到 −3 至 0.5，独立于探索噪声。

用执行动作之后机体中心到门平面的垂直距离计算训练权重。小于 18 cm 时为 6，18–50 cm 为 4.5，50–100 cm 为 3，其他为 1。损失对四维动作求和后按权重总和归一化。位置只影响训练权重和教师标签。每轮采集 32 步、25 Hz 的整段飞行，按环境打乱，保留段内时序。默认做 3 遍，每遍 4 个小批次，梯度范数裁剪到 3，AdamW 学习率从 0.0004 余弦降至 0.00004。蒸馏时对 GRU 做时间反向传播，采集到的观测和标签停止求导。另行微调时才通过相机和飞行动力学求导。

## 在 Docker 里运行

从仓库根目录执行，`GPU=7` 只让容器使用第 7 号设备。省略该变量可跑 CPU 测试。各次训练需使用新的输出目录。

```bash
./gap build
./gap test -q tests/test_dagger.py
GPU=7 ./gap python -m zuanfeng.dagger \
  --teacher assets/policies/refine.npz --output outputs/rgb2/dagger \
  --steps 512 --batch 512 --seed 42 --interval 64 --val-batch 1024
```

默认开启训练光学随机化，门高在 8–13 cm 间均匀采样。可用 `--no-augment` 关闭额外光学扰动并固定 11 cm 门高，基础曝光和黑电平扰动仍保留。上述命令共采集 8,388,608 条决策样本。短测可改为 `--steps 2 --batch 8 --interval 1 --val-batch 8`，只验证链路。

每个验证点保存 `last.npz`。验证种子固定为 40003，四组成功率按标准场景 40%、窄缝 20%、强扰动 20%、窄缝加较强扰动 20% 加权，最高分另存为 `best.npz` 和 `best.json`。训练参数及教师哈希保存在 `config.json`。查看 `curve.jsonl` 或在另一终端启动 [TensorBoard](tensorboard.md)。

```bash
./gap tensorboard --logdir outputs/rgb2
```

`train/teacher_probability` 记录该轮教师执行概率。`train/action_mae` 是归一化动作平均绝对误差。`train/nll` 可以小于零，因为连续概率密度可以大于 1。`train/grad_norm` 是裁剪前梯度范数。判断蒸馏效果应同时看 `validation/success`、`validation/narrow` 和 `validation/combined`。

## 可选微调与独立评测

可用同一 GRU 接续优化净空与对准误差。保留循环记忆，保持 `--frames` 默认值 0。

```bash
GPU=7 ./gap python -m zuanfeng.rgb_train --init outputs/rgb2/dagger/best.npz \
  --output outputs/rgb2/dagger-ft --steps 1200 --batch 512 --stabilize
```

以下命令评估蒸馏权重。将 `policy` 改成微调后的权重路径即可在相同样本上复核。第一条用训练相机，第二条用相同初态和扰动分别跑解析和 MuJoCo 两路 RGB。最后一条启动交互回放。

```bash
policy=outputs/rgb2/dagger/best.npz
GPU=7 ./gap evaluate --checkpoint "$policy" --episodes 8192 --batch 512 --seed 714203
./gap python -m zuanfeng.camera_check --checkpoint "$policy" \
  --episodes 256 --seed 77431 --output "${policy%.npz}-camera.json"
./gap play --checkpoint "$policy"
```

注意两种相机都只覆盖暗背景下的单个发光框。这个对照能检验换渲染器的影响，无法直接估计实机成功率。

## 本次长训

归档训练使用 `--steps 1024`，即 16,777,216 个决策样本。教师只在这个阶段为学生标注。后续 `recurrent` 和 `robustgru` 等阶段完全由学生闭环微调。全部参数、各阶段的训练曲线与留出测试见[实验记录](rgb2/README.md)。
