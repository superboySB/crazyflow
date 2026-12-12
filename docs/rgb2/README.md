# 无 VIO 的窄缝飞行实验

## 传感器边界

外部接口为 [`RGBPolicy.predict(rgb, roll, pitch)`](../../zuanfeng/deploy.py)。每 40 ms 输入一张 48 × 36 RGB 和机体横滚角、俯仰角，角度单位为弧度。策略自己保存记忆和上一条指令，起飞时调用一次 `reset()`。高度、位置、线速度、角速度、航向、深度、帧号、门角、门宽和参考轨迹均无需传入。底层姿态控制器仍用角速度反馈。相机、动力学、训练损失及统计模块可以使用仿真状态。部署时仅需 NumPy、[独立推理模块](../../zuanfeng/deploy.py)和一个学生权重，详见[输入约定和回放核对](../deploy.md)。

学生以 RGB 像素的八个[加权图像矩](../vision.md)描述亮框。GRU 的每步输入为 8 个视觉量、2 个姿态角、4 个自身历史指令。隐状态为 96 维，四维输出为期望 roll、pitch、偏航角速度和归一化油门。这里没有估计全局轨迹或用投影真值代替像素。场景假设只有一个青色发光框，背景很暗，内参已知。换成自然光、实拍动态背景或多目标还需验证。

## 两条优化路线

1. 从上一轮 `rgb.npz` 扩展。原来 roll 输出只能到约 ±20°，任务中门角能达到 ±30°。增加零初始化的第二个输出头，沿用底层的姿态限幅，并把额外帧的输入权重初始化为零。开始时行为不变。比较 5、6、10 帧，包含不稳定的探索训练。
2. 从状态教师 `refine.npz` 重新训练学生。借鉴 [Wu 等的视觉蒸馏方法](https://arxiv.org/html/2604.05828v2)，用 DAgger 在线采样，以学生访问的状态向冻结教师查询动作。学生训练用带位置权重的高斯负对数似然，接着让学生自己飞，通过相机、策略记忆和动力学做 BPTT。与原方法的主要差异是这里使用固定 RGB 图像矩、Crazyflow 和本项目的 BPTT 教师。见[蒸馏细节](../dagger.md)。

[微调目标](../../zuanfeng/rgb_train.py)包含原轨迹跟踪代价、穿越时的对中与机体倾斜代价，以及 8 cm 虚拟门内净空不足 5 mm 的代价。倾斜代价使用机体平面两条基轴在门短轴上的投影。对准项用距门平面的距离加权，净空项强调机体与墙重叠期间的最差物理步。权重不反传，避免通过改变速度降低这些权重。真实成功与否仍按原始碰撞判据计算。

开启 `--stabilize` 时，将每条轨迹的总代价 L 改为 `0.4 (sqrt(1 + L / 0.2) − 1)`，限制严重偏离样本对梯度的影响。离门 27 cm 以内以及过门后，亮条常被裁切，此时停止相机位姿到像素的梯度，保留前向图像、姿态、物理过程和策略梯度。该距离只在训练反向传播中使用。推理不需要距离信号。微调训练逐回合采样门高 7.8–12.2 cm，扰动倍率从 0.9 到各实验配置上限。所有条件都在训练范围内，留出检查衡量未见随机场景的泛化。

## 重跑训练

在项目根目录使用 [Docker 入口](../../README.md)，每次选一个未使用的输出目录。下列命令独立运行。第一条只检查训练链路，第二条从归档的状态教师开始复跑推荐路线，第三条包括所有消融。后两条还执行两批 JAX 留出测试和独立 MuJoCo 相机对照。

```bash
GPU=0 scripts/rgb.sh outputs/smoke smoke
GPU=0 scripts/rgb.sh outputs/winner
GPU=0 scripts/rgb.sh outputs/all-rgb all
```

若需重训教师和旧版 RGB，可先运行 `GPU=0 scripts/pipeline.sh outputs/original`，再用 `BASE_POLICIES=outputs/original/policies GPU=0 scripts/rgb.sh outputs/next all`。分阶段的学习率、随机种子、训练步数和初始化权重见[训练脚本](../../scripts/rgb.sh)和[权重哈希与逐点曲线](training.json)。在另一终端运行 `./gap tensorboard --logdir outputs/winner` 监看。不同 GPU、XLA 编译和浮点误差可能改变梯度与最佳步。

## 选模和检验

每个阶段使用固定种子 40003 的 1,024 个验证场景，分别运行四种条件。标准、8 cm、1.5 倍扰动、两者叠加按 40%、20%、20%、20% 加权。保存最高分的首个验证点为 `best.npz`，末轮为 `last.npz`。下表使用的步数是各次实际导出的检查点。训练预算和初始化不同，不能单凭两行差值归因于某一项改动。

以下为种子 714203 的正式测试，每格 8192 次。图中只连接推荐路线选中步之前的验证点。完整 12 组实验累计 362,479,616 个决策样本，240 个验证点均保存在 TensorBoard，包括退化的尝试。

| 策略 | 训练设置 | 导出步 | 标准 | 8 cm | 1.5 倍扰动 | 两者叠加 | 黑屏通过数 |
|---|---|---:|---:|---:|---:|---:|---:|
| [`wide`](../../assets/rgb2/wide.npz) | 5 帧双头 | 100 | 96.97% | 70.42% | 82.89% | 44.23% | 10 |
| [`long`](../../assets/rgb2/long.npz) | 10 帧双头 | 100 | 95.62% | 67.57% | 78.55% | 41.03% | 3 |
| [`controlled`](../../assets/rgb2/controlled.npz) | 6 帧稳定微调 | 1300 | 98.95% | 84.00% | 89.16% | 54.42% | 7 |
| [`balanced`](../../assets/rgb2/balanced.npz) | 10 帧稳定微调 | 1100 | 98.72% | 83.81% | 88.24% | 54.00% | 6 |
| [`hardened`](../../assets/rgb2/hardened.npz) | 6 帧更强扰动 | 1900 | 99.18% | 87.38% | 91.97% | 60.83% | 8 |
| [`dagger`](../../assets/rgb2/dagger.npz) | 教师在线蒸馏 | 1024 | 94.63% | 41.09% | 73.90% | 20.46% | 0 |
| [`recurrent`](../../assets/rgb2/recurrent.npz) | 学生微调 | 1600 | 99.57% | 94.01% | 95.47% | 72.86% | 0 |
| [`robustgru`](../../assets/rgb2/robustgru.npz) | 学生强化净空 | 2300 | 99.82% | 97.12% | 96.95% | 83.14% | 0 |
| [`solid`](../../assets/rgb2/solid.npz) | 50% 实体框 | 2250 | 99.33% | 88.32% | 93.57% | 65.49% | 0 |
| [`transfer`](../../assets/rgb2/transfer.npz) | 25% 实体框切断相机梯度 | 2350 | 44.60% | 13.31% | 24.74% | 6.68% | 0 |
| [`precise`](../../assets/rgb2/precise.npz) | 主点抖动 ±0.055 px | 2000 | 99.82% | 98.23% | 97.72% | 86.52% | 0 |
| [`mixed`](../../assets/rgb2/mixed.npz) | 6.25% 实体框 | 1900 | 99.84% | 97.38% | 97.29% | 81.90% | 0 |

`solid`、`transfer`、`mixed` 三项在第 0 步分数最高，导出末轮反映实际训练效果，避免重复计入上游权重。其余均导出最佳验证步。学习率较大的早期实验也会出现退化。

`--solid` 指定训练批量中用实体框投影替代软光栅的一部分。每像素采样四条射线，考虑门框厚度和侧面遮挡。默认用软相机近似反传，`--detach-solid` 则切断这部分像素的位姿梯度。其余环境继续使用随机模糊、亮条宽度和主点抖动。常规评测的 JAX 相机始终与原实验一致，独立相机测试读取 MuJoCo 原生 8 位 RGB，均未启用训练专属的光栅选项。

推荐模型通过[开发集](selection.json)选定。比较 `robustgru` 和四项相机微调。JAX 验证分数和 MuJoCo 开发分数各占一半，后者用 158134 号种子的 256 个场景，按相同四项权重计分。开发集用 `--suite --seeds 158134 --episodes 256` 复验。最终选择第 2300 步的 `robustgru`，两项分数分别为 95.53% 和 88.98%。`precise` 在解析相机上更强，但 MuJoCo 开发分数只有 81.09%。正式测试未用于改选权重。

### 对姿态误差的敏感度

[补充测试](sensors.json)固定第二批标准场景，只改变给视觉策略的 roll 和 pitch，保持内环反馈不变。理想姿态通过 8180/8192。每回合给两个角度独立采样 ±0.5° 的均匀固定偏差，再逐帧叠加标准差 0.3° 的独立高斯噪声，通过 8160/8192。直接把两个角度清零仅通过 36/8192。黑屏且保留正确姿态时通过 0/8192。策略依赖这两种输入。这项测试没有覆盖时间不同步、漂移或真实运动模糊。

```bash
GPU=0 ./gap python -m zuanfeng.sensors --checkpoint assets/rgb2/robustgru.npz \
  --seed 851027 --batch 512 --batches 16 --output outputs/sensors.json
```

### 复核报告与曲线

训练、评测、回放和 TensorBoard 都在容器内运行。两批留出测试用相同的 batch=512 和每种条件 8192 回合。第一批 seed=714203 便于和原版同场比较。第二批 seed=851027 用于复核所选策略。黑屏对照保持标准工况和 roll、pitch 不变，连续 32 帧全部置黑，验证策略对视觉的依赖。MuJoCo 用四个种子，每种条件共 1024 回合，两个策略逐帧分别重新闭环。所有失败计入分母。

```bash
policy=assets/rgb2/robustgru.npz
GPU=0 ./gap compare --output outputs/rgb-test --seed 714203 --episodes 8192 --batch 512 \
  assets/policies/rgb.npz assets/rgb2/*.npz
GPU=0 ./gap compare --output outputs/rgb-fresh --seed 851027 --episodes 8192 --batch 512 \
  assets/policies/rgb.npz "$policy"
./gap python -m zuanfeng.camera_check --checkpoint assets/policies/rgb.npz "$policy" \
  --seeds 77431 81137 94207 94651 --episodes 256 --suite --output outputs/rgb-camera.json
./gap python scripts/verify_rgb.py --episodes outputs/rgb-test --fresh outputs/rgb-fresh
./gap python scripts/rgb_plot.py --root docs/rgb2 --best robustgru --output outputs/rgb.png
./gap tb-export --output outputs/rgb-tb --evaluation docs/rgb2/summary.json docs/rgb2/training.json
./gap tensorboard --logdir docs/rgb2/tensorboard
```

只用归档时直接运行 `./gap python scripts/verify_rgb.py`。校验器检查检查点来源、哈希、每一个 TensorBoard 标量、测试行和相机成功样本编号。可选参数会重新核对逐回合通过条件，并报告和归档的数值差异。归档的事件由真实日志按相对训练时间重建，在实际导出步加上 `test/` 数据。训练过程中原始事件在各实验目录的 `tensorboard/` 中，含原始墙钟时间。

[常规测试](summary.csv) · [独立种子](fresh.csv) · [双相机对照](camera.csv) · [相机逐场景结果](camera.json) · [TensorBoard](../tensorboard.md)
