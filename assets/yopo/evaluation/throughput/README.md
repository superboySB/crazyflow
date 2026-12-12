# YOPO 训练吞吐实测

在一张共享的 NVIDIA RTX 4070 Ti SUPER 上，按各自默认训练配置，JAX 和 Torch 各处理 28,800 个计时样本，分别用时 **52.81 秒**和 **85.18 秒**。JAX 吞吐提高 61.3%，耗时减少 38.0%。统一批量和代价参数后，每批 16 个样本时 JAX 吞吐高 23.0%，每批 32 个样本时低 3.8%。

本次测量预热后的训练吞吐。批量、训练目标和数据加载方式都会影响结果。没有测量两个模型从随机初始化达到同一避障成功率需要的时间。

## 结果

每行内两个训练器交替运行。各行对应不同时间段，后台负载会变化，应在同一行内比较。最后三行只保留每一对计时期间采样到的后台 GPU 计算进程集合不变的组。这些进程仍可能改变负载。

| 配对范围 | 每批样本数，JAX / Torch | 每方计时样本 | JAX 样本/秒 | Torch 样本/秒 | JAX 吞吐变化 | JAX 更快组数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 全部 | 32 / 16（默认） | 28,800 | 545.4 | 338.1 | +61.3% | 9/9 |
| 全部 | 16 / 16 | 30,400 | 520.9 | 423.3 | +23.0% | 19/19 |
| 全部 | 32 / 32 | 28,800 | 479.8 | 498.8 | −3.8% | 0/9 |
| 后台进程集合不变 | 32 / 16（默认） | 22,400 | 538.8 | 332.3 | +62.1% | 7/7 |
| 后台进程集合不变 | 16 / 16 | 16,000 | 552.9 | 459.8 | +20.3% | 10/10 |
| 后台进程集合不变 | 32 / 32 | 19,200 | 480.1 | 502.8 | −4.5% | 0/6 |

## 计时方法

- **各自默认配置**使用 [JAX 第一阶段](../../../../config/yopo.yaml) 的批量 32、横向权重 0，以及 [YOPO-Simple 训练入口](https://github.com/superboySB/YOPO/blob/efb91d61e6d0ef4d71f91a836831cbc3537b5a85/YOPO/train_yopo.py) 的批量 16 和[源码中的横向权重 0.5](../../../../sim2sim/yopo/upstream/YOPO/loss/guidance_loss.py)。每组 JAX 更新 100 步，Torch 更新 200 步，各处理 3,200 个样本。预热一组后计时 9 组。
- **同批量对照**统一横向权重为 0.5，每组各更新 100 步。每批 16 个样本时共 2,000 步，每批 32 个样本时共 1,000 步。两档均剔除最初 100 步预热。
- 两个训练器在各自容器内运行。先由 JAX 训练一段再由 Torch 训练一段，下一组交换顺序。每段结束时同步 GPU。计时包含数据抽样、前向、轨迹损失、反向传播和参数更新。剔除采集、建图、初始化、首次编译、预热、等待另一训练器、验证和存档。
- 每个训练器的吞吐等于计时样本总数除以其计时总秒数。吞吐变化等于 JAX 吞吐除以 Torch 吞吐再减 1。同样本量的耗时减少比例等于 1 减去 JAX 耗时与 Torch 耗时之比。结果按未舍入的时长计算。
- 每约 0.38 秒采样一次 GPU 计算进程列表，排除两个训练器。没有独占 GPU 的计时组。结果只代表本次共享环境，不能直接外推到其他 GPU 或独占环境。

## 数据与实现

CPU 为 AMD Ryzen 7 9700X。对照版本为 [dani-yopo ea52563](https://github.com/superboySB/crazyflow/tree/ea52563a30898d1b1f95d9245ff143dcbc96e00f) 与 [YOPO-Simple efb91d6](https://github.com/superboySB/YOPO/tree/efb91d61e6d0ef4d71f91a836831cbc3537b5a85)。

- 训练池来自 JAX 采集的 10 张地图，种子 401–410，前三张是柱阵，其余为森林。每图取前 3,556 帧，按原版 `train_test_split(test_size=0.1, random_state=0)` 选 3,200 帧供训练。32,000 张 uint16 深度图和位置逐一相等，姿态矩阵最大绝对误差约 1.19 × 10⁻⁷。两边读取相同的预计算 0.2 m ESDF，详见[输入检查与地图摘要](inputs.csv)。
- **JAX 0.12.0.1 与 Optax 0.2.9** 调用 [train.loops](../../../../crazyflow/yopo/train.py)。NPZ 数据预先加载至 GPU，设备上有放回采样。每次编译后的 `scan` 执行 100 步。卷积使用 `HIGHEST`，区间结束记录汇总值，测速时不写 TensorBoard。
- **PyTorch 2.11.0+cu126** 调用原版 [train_one_epoch](https://github.com/superboySB/YOPO/blob/efb91d61e6d0ef4d71f91a836831cbc3537b5a85/YOPO/policy/yopo_trainer.py)。用共用 ESDF 替代从 PLY 建图，保留原版 PNG、位姿 CSV、4 个 DataLoader 工作进程、打乱后无放回取样、在线状态生成、确定性 cuDNN 设置、允许 TF32 的卷积、fused AdamW、逐步标量同步与事件记录。
- 两边均随机初始化，学习率 0.00015，无起步强化采样，每帧 15 条候选轨迹、每条 30 个 ESDF 查询点。两边共享训练池，每步随机输入与初始参数没有逐项对齐。

## 复核统计

在仓库根目录运行以下命令。使用 [主 README](../../../../README.md) 的 Docker 镜像，只需要 CPU。[复核脚本](recompute.py) 读取计时日志和匿名后台采样，检查配对顺序、区间无重叠、步数、逐组吞吐以及汇总统计，不会重新训练。

```bash
docker run --rm -v "$PWD/assets/yopo/evaluation/throughput:/bench:ro" \
  crazyflow:dani-yopo python /bench/recompute.py
```

| 实验 | 逐组计时 | 汇总 | JAX 计时日志 | Torch 计时日志 |
| --- | --- | --- | --- | --- |
| 默认批量 | [CSV](default.csv) | [JSON](default.json) | [JSONL](default-jax.jsonl) | [JSONL](default-torch.jsonl) |
| 同批量 | [CSV](matched.csv) | [JSON](matched.json) | [JSONL](matched-jax.jsonl) | [JSONL](matched-torch.jsonl) |

JSONL 保留训练输出中的结构化计时记录。每段的 `wall` 是结束时间戳，`seconds` 是本训练器的实际用时。`end_batch` 对应的 `total` 包含等待时间，不用于计算吞吐。[后台采样](background.csv) 中 `set_id` 是进程集合的匿名编号，`count` 是进程数。

## 与历史训练时长的区别

[发布权重的训练记录](../../jax/training.json) 显示，JAX 在 RTX PRO 5000 72GB 上完成 80,000 次更新，每批 32 个样本，到最后一次验证用时 902.53 秒，含加载、编译、验证和中间存档。194,560 帧采集的逐图计时合计约 32.9 秒。

[原版 TensorBoard](../../original/tensorboard) 从文件头到最后一次验证跨度约 2,822.07 秒，硬件不详。按当前入口和事件间隔推算约 281,250 次更新，原版权重的 BatchNorm 累计计数为 1,030,370，历史事件也缺少当前源码中的加速度损失项。两份历史记录的样本量、计时范围和训练条件不同，无法用时长比推算同卡加速比。
