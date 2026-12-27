# 六架 Crazyflie 打排球

**[三种 BPTT 与原生 MAPPO，五个配对种子](docs/bptt.md)**

每种方法、每个种子训练 524,288 个球权。标准防守下四种方法全部获胜。加入阵风与连续变化的防守站位后，**在线 SuperMimic 风格 BPTT 赢 78.63%，原生 MAPPO 赢 78.59%，MA-BPTT 赢 76.91%，直接物理 BPTT 赢 75.74%**。五个训练种子之间的波动大于这些均值差。MA-BPTT 训练最快，每个种子平均 16 秒，包含世界模型采集与拟合。

[四屏回放 · 标准防守](docs/media/bptt/serve.mp4) · [反向阵风](docs/media/bptt/gust.mp4) · [不同结局](docs/media/bptt/contrast.mp4) · [训练曲线](docs/media/bptt/learning.png) · [触球后预测落点](docs/media/bptt/placement.png) · [权重和 TensorBoard](release/bptt)

[![四种策略在同一初态下的第一回合](docs/media/bptt/replay.png)](docs/media/bptt/contrast.mp4)

[上一版实验](docs/comparison.md)保留了 262,144 次训练球权的结果。MAPPO-WM 用来观察在同一个冻结模型上改用 PPO 会出现什么变化，独立于本次四种主方法的排名。

## 六机对打演示

在 12 × 6 m 球场，蓝橙两队各用一架飞机接发、一架二传、一架进攻。每局从端线高处放球开始，最长 15 秒。使用发布权重，三个配合场景各 256 局都完成了双方三触回击。加快扣球、允许提前选边防守后，256 局中有 139 局分出胜负。

![对角进攻，来自逐帧 MuJoCo 回放](docs/media/preview.gif)

| 完整视频 | 看哪里 | 发球过网 | 接发队完成三触回击 | 双方完成三触回击 | 场均合法触球次数 |
|---|---|---:|---:|---:|---:|
| [中路相持](docs/media/central.mp4) | 发球过网，观察两侧的一传、二传和扣球 | 256 | 256 | 256 | 11.00 |
| [对角回击](docs/media/diagonal.mp4) | 攻手把球送向边角，一传从中路移向边线 | 256 | 256 | 256 | 12.00 |
| [反向阵风](docs/media/gust.mp4) | 每两秒风向翻转，质量、旋翼响应和球弹性也有变化 | 256 | 256 | 256 | 11.53 |
| [战术对抗](docs/media/duel.mp4) | 橙队扣球落在蓝队空当，5.76 秒得分 | 256 | 256 | 125 | 7.98 |

每组统计全部 256 局。发球队的 1 号先把球发过网，对方按 1 → 2 → 3 顺序接传攻并再次过网，就计一次回击。发球队接着也做完三触并过网，才计入双方完成。这个指标衡量协作连续性。**比赛胜负另算**，强攻直接得分时无需打满七触。首次犯规或落地就判分，到时仍在对打记平局。详见[完整计数、触球数分布与视频编号](release/metrics.json)。

- 三个配合场景都打满 15 秒。固定相同初态、战术和引导，关闭学到的残差后，完成双方回击的局数分别降至 **7、2、17**。阵风组的质量扰动为 ±6.5%，旋翼响应 ±14%，水平风加速度逐轴 ±0.60 m/s²。
- 战术对抗把扣球到边角的目标时间从 1.38 秒缩短到 1.04 秒。蓝队胜 59 局，橙队胜 80 局，117 局打满平局。双方从同一个混合策略独立抽样，蓝队发球 139 次。四组使用相同的初态序列。

本分支移植 [HCSP 的三对三任务](https://github.com/thu-uav/HCSP/tree/009961b8f5702dd0c1c943cef0e01e09dfcd138d)，飞行器采用 [dani](https://github.com/superboySB/crazyflow/tree/7285978c51ff9bb16c3796e8ea6fb4beef07c5ea) 的 Crazyflow 第一性原理模型。训练与评测使用 JAX，视频由 MuJoCo 读取真实闭环轨迹渲染。复现范围包括发球、角色分工、三触回击、左右攻防和判分。我们自建了击球接触模型、BPTT 控制策略与有限战术博弈，未复现原论文的整套策略群训练流程，也没有导入 Iris 权重。这里没有实飞或相机感知验证。

## 1. 从空目录配置 Docker

使用 Linux x86-64，宿主已有 Docker Engine 且当前用户能运行 Docker。以下命令用容器下载仓库，宿主无需安装 Git、Python、CUDA 工具链、Isaac Sim 或显示服务。首次构建需联网。GPU 加速需要宿主已有 NVIDIA 驱动和 Container Toolkit。

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" -w /work alpine/git@sha256:9715cfe170c5ace9f686bf65e325bca30296b8ad7ba20a910e4db2df17a224d5 \
  clone --depth 1 --single-branch --branch dani-hcsp https://github.com/superboySB/crazyflow.git dani-hcsp
cd dani-hcsp
./dani setup
./dani test
```

已有分支检出时，从 `./dani setup` 开始。启动器优先检测 GPU，CPU 模式可在命令前加 `CF_DEVICE=cpu`。多卡机用 `CF_DEVICE=gpu CF_GPUS=device=0 ./dani train` 显式选一张卡。镜像关闭了 JAX 显存预分配。脚本只允许容器写入 `outputs/`，代码与发布结果只读。

[镜像定义](.devcontainer/Dockerfile)与 [CPU](requirements-cpu.lock) / [GPU](requirements-gpu.lock) 依赖锁定在仓库里。测试覆盖模型参数、碰撞反冲、先后手、第一终止帧、判分、策略混合与发布权重选择。还可运行 `./dani reference` 在线重建 PyTorch 基准。已核验的 1,024 组输入中，JAX 与原函数的近侧胜、远侧胜和同时犯规标志逐项一致。[判罚核对](docs/parity.md)说明了检验边界。

复测多智能体高层策略用下面的命令。完整训练、短窗消融、物理梯度检查和各预算的定义见[四方实验手册](docs/bptt.md#三在-docker-中复现)。

```bash
./dani compare study --source release/bptt --output outputs/recheck
CF_DEVICE=cpu ./dani compare film --output outputs/recheck
CF_DEVICE=cpu ./dani compare overview --source release/bptt --output outputs/recheck
./dani tensorboard release/bptt
```

## 2. 先飞一次发布权重

```bash
./dani evaluate
CF_DEVICE=cpu ./dani record
./dani plot
./dani tensorboard
```

1. 评测加载 [best.npz](release/best.npz)、[战术分布](release/strategy.json)以及训练时固定的机体与控制器参数。默认对四组各跑 256 局，再使用相同初态把网络输出置零重跑，计数写入 `outputs/eval/metrics.json`。
2. 回放在 `outputs/movies/` 输出四段 1280 × 720、25 fps 的 H.264 视频。只录一组可用 `CF_DEVICE=cpu ./dani record --case gust`。主视图黄线只画球的过去轨迹，右侧特写使用 Crazyflow 的 CF21B 网格。拍面半径 0.2 m，机体尺寸保持原比例。右侧俯视图与接触时间由同帧数据生成。
3. `./dani plot` 从事件文件与战术矩阵重建 `outputs/training.png`。在浏览器打开 [TensorBoard](http://127.0.0.1:6006)，按 Ctrl+C 停止。端口冲突可用 `TB_PORT=16006 ./dani tensorboard`。

默认训练和评测拒绝覆盖已有目录。再次评测可用 `./dani evaluate --output outputs/eval2`，再用 `CF_DEVICE=cpu ./dani record --input outputs/eval2 --output outputs/movies2`。仅需快速验证链路时可传 `--episodes 8`，更改样本数会改变随机序列。

## 3. 从零训练与攻防对局

```bash
./dani train
./dani solve
./dani evaluate --run outputs/train --output outputs/retrained
CF_DEVICE=cpu ./dani record --input outputs/retrained --output outputs/retrained-movies
./dani plot --run outputs/train --output outputs/retrained.png
./dani tensorboard outputs/train/tensorboard
```

| 环节 | 本次设置 | 核查材料 |
|---|---|---|
| 低层 BPTT | 种子 424，6,000 次更新，每次 1,024 个 0.62 s 截击窗口，每窗 310 个物理步 | [配置](release/config.json) · [设备、耗时与物理步数](release/training.json) |
| 选择权重 | 固定验证种子 17315，起始、1、5、10 步和之后每 50 步检查一次，保存验证损失最低的一份 | [选择记录](release/selection.json) · [TensorBoard](release/tensorboard) |
| 高层求解 | 种子 8004，左右攻击与左中右预站位组成六种战术，36 对组合各打 128 局 | [4,608 局的收益矩阵与混合策略](release/strategy.json) |
| 测试 | 独立种子 91917，每组 256 局，同一组初态配对重测 | [结果](release/metrics.json) · [测试逻辑](hcsp/evaluate.py) |

本次在一张 NVIDIA RTX PRO 5000 72GB Blackwell 上跑了 **1,904,640,000 个机体物理步**，低层训练含编译和验证用时 493 秒。第 5,950 步验证损失最低，从初始 1.70924 降至 **0.13424**，平均末态位置误差 1.32 cm、法向速度误差 0.054 m/s。战术求解选出的“进攻 / 预站位”混合比例为左 / 中 49.49%、右 / 左 49.29%、右 / 中 1.21%。

![训练与验证损失、截击误差同时达标比例、战术博弈收益](docs/media/training.png)

图中间的比例衡量单次截击末态能否同时满足位置误差小于 0.12 m、法向速度误差小于 0.2 m/s、单位法向量差的模小于 0.025。右图每格是行战术相对列战术的净胜率，L、C、R 分别表示左、中、右。硬件与浮点运算顺序可能影响接触时机、终止帧和最优轮次。

## 4. 策略如何控制六架飞机

```mermaid
flowchart TD
    S["六机与球的当前状态"] --> P["分配接球角色，按本队战术选落点"]
    P --> B["弹道预测与反解碰撞冲量"]
    B --> N["共享残差网络 22 → 64 → 64 → 3"]
    P --> H["其余五机回位或预站位"]
    N --> A["倾角与总推力指令 100 Hz"]
    H --> A
    A --> C["角速度反馈与四电机分配"]
    C --> D["Crazyflow cf21B_500 动力学 500 Hz"]
    D --> I["六个拍面检测，球与机体反冲"]
    I --> R["过网、触球顺序与判胜"]
    R -->|继续| S
    R -->|终止| M["逐局计数与 MuJoCo 回放"]
    D -->|训练时反传末态误差| N
```

策略读取仿真状态。分工、回位与接触目标由解析算法计算，学习部分负责在电机延迟、风和质量变化下控制截击末态。物理步调用 Crazyflow 的 [dynamics](crazyflow/dynamics/first_principles/dynamics.py) 和 [Euler 积分](crazyflow/sim/integration.py)。每架飞机连续演化位置、四元数、速度、角速度和四路转速。**发球后不会重新摆放飞机或球**。球的速度改变只来自重力与实际拍面冲量。

[算法与复现边界](docs/method.md)包含任务来源、动作空间、冲量公式、误差指标、扰动区间、选片方式和复现差异。上游代码与贡献者见 [HCSP](https://github.com/thu-uav/HCSP)、[HCSP 许可](docs/HCSP-LICENSE)及 [Crazyflow](https://github.com/learnsyslab/crazyflow)。

## 5. 按实机重新辨识

使用发布的仿真模型时可跳过。硬件变化后，按[测量与日志采集手册](docs/identification.md)采集训练和独立验证数据，查看[机体与控制器参数表](config/README.md)。可先用明确标注的合成日志检查工具。

```bash
./dani identify check
./dani identify drag-check
./dani identify init
```

把质量、惯量、机械 RPM、质心 IMU 和两段独立飞行日志填入 `outputs/measurements/`，核实后再确认测量。仅在外力和阻力可忽略的片段使用以下命令。具备目标 RPM 瞬态日志时可改用 `identify rotor`，没有可信 RPM 时不能从姿态记录推断全部参数。

```bash
./dani identify flight --negligible-drag
./dani train --model-params outputs/measurements/physical.toml --output outputs/fitted
./dani solve --run outputs/fitted
./dani evaluate --run outputs/fitted --output outputs/fitted-eval
```

物理表与控制器表独立。倾角反馈见 [plant.py](hcsp/plant.py)，电机分配读取 [controller.toml](config/controller.toml) 的 `[force_torque]`，可通过 `--controller-params` 指定已校准文件。当前虚拟球拍不计额外质量，实装后必须重新测量总质量、惯量、气动和接触响应。实机辨识工具本身不能验证这个球拍设计。
