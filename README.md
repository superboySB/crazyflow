# dani-yopo · JAX 训练 YOPO，MuJoCo 与原生森林配对评测

从一帧深度图和当前运动状态预测 15 条候选五次轨迹，每次执行预测代价最低的一条。采集、ESDF、全网络反向传播和优化都在 JAX 内完成。随附模型从随机参数开始训练。原版 [YOPO-Simple](https://github.com/superboySB/YOPO/tree/efb91d61e6d0ef4d71f91a836831cbc3537b5a85) 的 `epoch50.pth` 只用作对照。

**想先看效果**，完成第 1 节的 `./yopo setup` 后直接运行 `./yopo play`。所有命令从项目根目录执行，权重、树木点云和原生仿真所需源码在仓库内。原有 ToF 任务见 [dani-crazyrl 使用说明](README-crazyrl.md)。

## 1. 配置 Docker

在 Linux x86-64 上使用 Docker。GPU 运行依赖宿主已有的 NVIDIA 驱动和 NVIDIA Container Toolkit。无需在宿主安装 Python、CUDA Toolkit、ROS、MuJoCo、Torch 或 JAX。GUI 需要 X11 或 XWayland，训练和批量评测无显示器也能运行。

构建采集、训练和 MuJoCo 镜像，在容器里实际执行一次 JAX 计算。

```bash
./yopo setup --device gpu
```

构建独立的 YOPO 原生仿真镜像，并用原版模型重复飞行、核对轨迹。

```bash
./yopo sim2sim build
./yopo sim2sim test
```

两个镜像为 `crazyflow:dani-yopo` 和 `crazyflow:dani-yopo-native`。启动脚本只暴露一张卡，默认编号 0。多卡机器可先 `export YOPO_GPU=7`。需要 CPU 调试时在非原生命令中使用 `--device cpu`，原生传感器需要支持 CUDA 12.8 的 NVIDIA GPU。仓库以只读方式挂进容器，自定义输出路径请放在 `outputs/` 内。

## 2. 机体尺寸、ESDF 与碰撞

训练直接优化轨迹，不需要辨识质量、惯量、推力或电机延迟。MuJoCo 用运动学轨迹更新位姿，提供深度、距离判定和渲染。只有原生 sim2sim 端加载 YOPO 原来的动力学和跟踪控制器。

| 量 | 数值 | 在哪里使用 |
| --- | --- | --- |
| 机臂长度 + 桨半径 | 0.26 + 0.062 = **0.322 m** | YOPO 几何的保守球包络，另报触碰结果 |
| 采样最小距离 | 0.5 m | 生成深度图时排除离障碍过近的相机位置 |
| 感知体素 / ESDF 体素 | 0.1 / 0.2 m | JAX 光线查询 / 可微距离查询 |
| 安全项 | `mean(exp((1.2 - d) / 0.6))` | 每条轨迹 30 点，直接查询中心的有符号距离 d |
| 原生碰撞 | 中心进入占据体素 | 对齐 YOPO-Simple 原始碰撞计数器 |

0.6 m 是安全项的衰减尺度。训练没有把 0.322 m 再扣一次。两套评测都同时记录中心碰撞和球包络接触。具体公式、数据分布、JAX 固定网格与 PCL 点云边界的差异见[建模与验证](docs/yopo.md)。

## 3. 用 JAX 从头训练

**第一阶段**用 10 张森林训练，另留出一整张森林验证。每张地图采集 8,192 帧，训练 60,000 次更新。参数见 [yopo.yaml](config/yopo.yaml)。

```bash
./yopo collect --seed 101 --maps 11 --frames 8192 --output outputs/yopo-data
./yopo train --config config/yopo.yaml --data outputs/yopo-data --output outputs/stage1
```

**第二阶段**重新采集 4 张柱阵、12 张训练森林和 1 张验证森林。加载第一阶段的网络与 BatchNorm 状态，重新初始化 AdamW，再更新 20,000 次。每 32 个训练样本含 4 个静止起步、4 个低速状态，余下 24 个和验证集沿用原分布。横向位移权重从 0 调到 0.35，安全项保持不变。参数见 [yopo-launch.yaml](config/yopo-launch.yaml)。

```bash
./yopo collect --seed 601 --maps 17 --pillars 4 --frames 6144 --output outputs/yopo-launch-data
./yopo train --config config/yopo-launch.yaml --data outputs/yopo-launch-data \
  --initial outputs/stage1/step-60000.npz --output outputs/my-yopo
```

两阶段共采集 **194,560 帧**，训练中每次抽帧后在线重采样状态与目标，累计 **80,000 × 32 = 2,560,000 个训练样本**。随附权重在一张 RTX PRO 5000 72GB 上的两段训练分别用时约 677 秒和 225 秒，计至各自最后一次验证，合计约 **15 分钟**。不含镜像构建、数据采集和额外调参。不同 GPU、编译缓存和依赖会影响时间与数值。

### 与原版 YOPO-Simple 的训练速度对照

在同一张共享的 RTX 4070 Ti SUPER 上交替运行两个训练器。按各自默认配置，各处理 28,800 个计时样本，JAX 用时 **52.81 秒**，原版 Torch 用时 **85.18 秒**，节省 **38.0%**。统一批量后，JAX 在每批 16 个样本时更快，在每批 32 个样本时略慢。

| 每批样本数，JAX / Torch | JAX 样本/秒 | Torch 样本/秒 | JAX 吞吐变化 | JAX 更快的组数 |
| --- | ---: | ---: | ---: | ---: |
| 32 / 16（各自默认） | 545.4 | 338.1 | +61.3% | 9/9 |
| 16 / 16 | 520.9 | 423.3 | +23.0% | 19/19 |
| 32 / 32 | 479.8 | 498.8 | −3.8% | 0/9 |

每行独立配对，行间后台负载不同。计时排除预热、首次编译和验证。默认配置还包含横向权重差异，不能据此推断达到相同避障成功率所需的训练时间。详见[评测方法、逐组数据与复核命令](assets/yopo/evaluation/throughput/README.md)。

### 训练输出

训练目录需使用新路径。采集可用相同参数重新运行以复用已完成分片。建议为上述两阶段数据和检查点预留 10 GB 以上。每段训练结束自动导出以下文件。

| 文件 | 用处 |
| --- | --- |
| `policy.npz` | JAX 和 MuJoCo 推理 |
| `policy.pth` | 原生 YOPO-Simple 的 Torch state dict，可直接严格加载 |
| `step-*.npz` | 中间权重，可作下一阶段的 `--initial`，不含优化器动量 |
| `tensorboard/`、`metrics.jsonl`、`run.json` | 原始事件、逐次指标与运行配置 |

要单独转换某次保存的权重，可运行下列命令。脚本会重新读回文件，逐项核对 70 个参数和 63 个缓冲区。

```bash
./yopo convert outputs/stage1/step-60000.npz outputs/stage1/step-60000.pth
```

在同一验证森林、相同的 1,024 次固定抽样上，对照自训权重和原版权重。

```bash
./yopo validate --data outputs/yopo-launch-data --config config/yopo-launch.yaml \
  assets/yopo/original/epoch50.pth outputs/my-yopo/policy.npz
```

### TensorBoard

查看附带权重的两段训练曲线，打开 [localhost:6007](http://localhost:6007)。

```bash
./yopo tensorboard --logdir assets/yopo/jax/tensorboard --port 6007
```

切到自己的日志时先停掉同端口服务。原版训练日志也已保留在 `assets/yopo/original/tensorboard`。

```bash
./yopo tensorboard --stop --port 6007
./yopo tensorboard --logdir outputs/my-yopo/tensorboard --port 6007
```

横轴为各阶段优化器更新次数。训练点取 100 次更新的均值，验证点每 1,000 次更新记录一次。两段验证集和横向权重不同，应分别看趋势。可用 `./yopo curves --device cpu` 从随附事件重画。

![两阶段 JAX 训练的轨迹代价与评分损失](assets/yopo/media/training.png)

## 4. MuJoCo 本地闭环与 GUI

分别打开附带的 JAX 模型、原版模型或自己训练的模型。两种文件都在 JAX 里推理。

```bash
./yopo play
./yopo play --checkpoint assets/yopo/original/epoch50.pth
./yopo play --checkpoint outputs/my-yopo/policy.npz
```

`Space` 暂停，`C` 切换跟随和俯视，`R` 或 `Backspace` 原场景重开。橙色为已飞轨迹，绿色为当前选中的预测轨迹，右下角显示相机深度。可用 `--seed` 切换地图，用 `--episodes` 连续运行。

在无显示器的容器里录制一段飞行。

```bash
./yopo play --headless --video --seed 25 --output outputs/yopo-video
```

下面是附带模型在开发种子 25 上的 MuJoCo 录屏。仿真用时 10.40 秒，机体中心到最近障碍的最小距离为 0.672 m。可下载 [MP4](assets/yopo/media/mujoco.mp4) 或查看[单次飞行数据](assets/yopo/media/mujoco.json)。

![JAX 预测轨迹与 MuJoCo 柱阵飞行](assets/yopo/media/mujoco.gif)

运行 50 张留出柱阵的配对评测。每张图都要求直飞路径被阻挡。默认与原版模型在相同初始深度下对比。

```bash
./yopo evaluate --checkpoint assets/yopo/jax/policy.npz --workers 4 \
  --seed 5001 --episodes 50 --output outputs/yopo-mujoco
```

## 5. 回到 YOPO-Simple 做 sim2sim

在 [YOPO 原生仿真](sim2sim/yopo/README.md) 内加载两套 `.pth`。原版地图、CUDA 深度、Torch 网络和规划回调、HGDO、SO3 控制与飞行器积分器均参与闭环。为避免 ROS 调度和丢帧影响配对，容器内直接按固定仿真时钟调用这些组件，从配平悬停开始。GUI 是原生深度和状态窗口，不含 RViz 和自动起飞。

```bash
./yopo sim2sim compare --policy assets/yopo/jax/policy.pth --maze-type 5 \
  --seed 4001 --episodes 100 --workers 4 --save-traces --output outputs/yopo-native
```

评测自己的权重时把 `--policy` 换成 `outputs/my-yopo/policy.pth`。独立查看原版和新模型的原生深度图，可分别运行以下命令。

```bash
./yopo sim2sim play --policy assets/yopo/original/epoch50.pth --seed 3 --gui
./yopo sim2sim play --policy assets/yopo/jax/policy.pth --seed 3 --gui
```

检查两个报告的完整性、初始哈希、碰撞与超时计数，输出配对胜负及共同成功回合的中位用时。

```bash
./yopo report outputs/yopo-mujoco/report.json outputs/yopo-native/report.json
```

## 6. 附带权重与实测结果

| 文件 | 来源与用途 |
| --- | --- |
| [policy.npz](assets/yopo/jax/policy.npz) · [policy.pth](assets/yopo/jax/policy.pth) | 同一次 JAX 训练，分别用于 MuJoCo 和原生仿真 |
| [训练记录](assets/yopo/jax/training.json) · [两阶段 TensorBoard](assets/yopo/jax/tensorboard) | 配置、步数、显卡、用时、文件摘要与原始标量 |
| [epoch50.pth](assets/yopo/original/epoch50.pth) · [原版 TensorBoard](assets/yopo/original/tensorboard) | 取自 [YOPO-Simple 的 YOPO_1](https://github.com/superboySB/YOPO/tree/efb91d61e6d0ef4d71f91a836831cbc3537b5a85/YOPO/saved/YOPO_1)，附[许可](assets/yopo/original/LICENSE) |

### 预留场景的闭环结果

每张地图各飞两次，两套权重共享地图、初始状态、初始深度和 25 秒时限。只要按相应口径发生过接触，即使最终到达也计为碰撞。以下各行都没有超时，用时仅统计该行两个模型共同成功的地图。

| 环境及种子 | 判定 | JAX 成功 | 原版成功 | 共同成功 | 中位用时，JAX / 原版 |
| --- | --- | ---: | ---: | ---: | ---: |
| [MuJoCo 柱阵 5001–5050](assets/yopo/evaluation/mujoco.json) | 中心 | 50/50 | 50/50 | 50 | 8.830 / 8.615 s |
| MuJoCo 同组 | 0.322 m 球 | 50/50 | 50/50 | 50 | 8.830 / 8.615 s |
| [原生森林 4001–4100](assets/yopo/evaluation/native.json) | 中心 | 94/100 | 97/100 | 94 | 9.085 / 8.770 s |
| 原生同组 | 0.322 m 球 | 73/100 | 73/100 | 69 | 9.090 / 8.720 s |

原生森林里直飞会有 76 次中心碰撞、99 次球接触。两模型各有 27 次球接触，其中 22 张图在起点就有接触，全部保留在分母内。按球判定，仅 JAX 成功和仅原版成功各 4 次。按中心判定，JAX 多碰撞 3 次，共同成功时中位用时长约 3.6%。

本次预先设定的工程判据是每套引擎、每种碰撞口径下，JAX 成功率比原版低不超过 5 个百分点，且共同中心成功的中位用时不超过原版的 1.2 倍。两套引擎都通过。有限样本只说明这些场景的观测结果接近，不能证明统计等效或实飞安全。

### 原生森林里的三次配对飞行

下面按正式评测保存的 100 Hz 位姿，在同一张原生地图上用 CUDA 相机每 0.1 秒重算深度，按 2 倍速回放。左边是 JAX 训练后导出的模型，右边是原版。颜色越接近红色，障碍越近。某一侧先结束时停在最后一帧。[下载 MP4](assets/yopo/media/native.mp4)

![YOPO-Simple 原生相机并排深度回放](assets/yopo/media/native.gif)

- **4001** 直飞路线被挡住，双方都绕过了障碍。
- **4040** JAX 在 3.00 秒发生球接触，3.08 秒发生中心碰撞。原版在 8.81 秒到达。
- **4023** 双方中心均通过，原版在 4.98 秒发生球接触。这个例子展示了两种判据的差异。

### 离线验证与调参过程

在[验证森林 617](assets/yopo/evaluation/validation.json) 上固定抽取 1,024 个样本，JAX 与原版的平均轨迹代价分别为 3.2904 和 3.2647，安全项为 2.0410 和 1.9815。这里两模型都使用第二阶段的横向权重 0.35 计算代价。两者原始训练目标有差异，闭环效果以上表为准。

首轮候选从第一阶段第 30,000 步开始，按 [混合场景配置](config/yopo-mixed.yaml) 再训练 12,000 步。[MuJoCo 3001–3050](assets/yopo/evaluation/mixed-mujoco.json) 两项均为双方 50/50，但在[原生森林 2001–2100](assets/yopo/evaluation/mixed-native.json) 中，中心为 97/100 对 100/100，球包络为 71/100 对 80/100，未通过。保留该轮[离线验证记录](assets/yopo/evaluation/mixed-validation.json)，不附这份旧权重。最终模型延长第一阶段训练并增加静止与低速采样，用上表的新种子独立评测。

再将最终模型放回[首轮 100 张原生森林](assets/yopo/evaluation/replay-native.json)，原版的地图、初始观测和轨迹哈希逐次复现。JAX 中心通过数从 97 升到 98，球包络通过数从 71 升到 79，原版分别为 100 和 80。共同中心成功时的中位用时为 9.160 / 8.795 秒。这批地图用于分析首轮问题，和预留场景分开报告。

```bash
./yopo sim2sim compare --seed 2001 --episodes 100 --workers 4 --output outputs/yopo-replay
./yopo report --device cpu outputs/yopo-replay/report.json
```

### 检查本地副本

```bash
./yopo test
./yopo verify --device cpu
```

第一条在容器的虚拟显示器里运行 YOPO 测试，包括 GUI、离屏渲染、JAX 与上游 Torch 前向、轨迹代价与梯度对照。本次 GPU 测试中，原版和新模型的前向最大绝对误差分别为 1.22 × 10⁻⁶ 和 1.91 × 10⁻⁶，代价对网络输出的梯度最大绝对误差为 2.96 × 10⁻⁶ 以内。第二条核对源码和模型摘要、两种格式的 133 个张量、训练事件、验证集及配对报告，无需重新训练。

若只想检查采集、更新和两种权重的导出流程，可以先用两张小数据分片做两次更新。这组参数仅用于检查流程。

```bash
./yopo collect --maps 2 --frames 64 --batch 16 --output outputs/yopo-check-data
./yopo train --data outputs/yopo-check-data --output outputs/yopo-check-train \
  --batch-size 4 --updates 2 --log-every 1 --validate-every 2 --save-every 2
```
