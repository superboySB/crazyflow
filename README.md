# RAPTOR 在 Crazyflow 上飞八字

[复现命令](#从空目录复现) · [场景视频](docs/videos.md) · [官方权重](docs/official.md) · [固件与 SITL](docs/firmware.md) · [CTBR 调参](docs/ctbr.md) · [训练协议](docs/protocol.md) · [参数辨识](docs/identification.md)

同一架 43.4 g 的 Crazyflie 在同一套第一性原理动力学下跟踪水平八字。左侧为官方 RAPTOR，中间为 CTBR，右侧为 JAX 重新训练的电机策略。点击动图看完整视频。

[![官方 RAPTOR、CTBR 与 JAX BPTT 的标称轨迹](release/videos/preview.gif)](release/videos/nominal.mp4)

**100 Hz 标称八字**，官方 RAPTOR 的三维 RMSE 为 15.29 cm，原 CTBR 为 8.47 cm，调参 CTBR 为 2.59 cm。随机初始化的 JAX BPTT 达到 **0.36 cm**，将同一权重编入 PX4 v1.18.0 后为 **0.363 cm**。

**换工况要重新看完成率。** 高频专项在 PX4 500 Hz 下将误差从 3.65 cm 降至 0.48 cm，同时大幅降低电机抖动。把单圈缩短到 4 秒并放大轨迹后，主选权重提前失稳，长延迟专项完成了三圈。以下保留失败和所有训练种子，便于按任务选模型。

## 如何选择权重

| 用途 | 权重或参数 | 对照 |
|---|---|---|
| 原始模型 | [RAPTOR](release/official/raptor.npz) | [RLtools 公开模型](https://github.com/rl-tools/raptor/tree/2c789dfcf16cc96fe697704492b3bf79dd2cc5a0)，原始 Python、PX4 张量、JAX 和 C++ 交叉检查 |
| 100 Hz 精度 | [JAX BPTT](release/selected.npz) | 随机初始化，完全通过 Crazyflow 物理反传训练，按[验证分数](release/selection.json)选出 |
| 保留官方起点 | [Fine-tune](release/finetune.npz) | 从官方权重微调 |
| 先模仿后训练 | [Distill](release/fresh.npz) | 从随机权重模仿教师再做物理反传 |
| 长时延 | [Lag BPTT](release/lag.npz) | 引入更长的状态和指令延迟 |
| 低频控制 | [Rate BPTT](release/rate.npz) | 在 50 与 100 Hz 交替训练 |
| 高频动作稳定性 | [HF BPTT](release/stability/actor.npz) | 对真实的 500 Hz 中间动作反传，单独评测 |
| 传统控制 | [CTBR 默认](raptor/plant.py) 与 [CTBR tuned](release/ctbr/best.json) | 同一角速度内环与分配器，后者用交叉熵法搜索八个增益 |

标称初态与参考也用于验证。跨场景结果单独用保留的随机初态、载荷、风、时延和更快轨迹检验。主权重、延迟专项、双频专项和高频专项按各自固定验证标准保存。所有结果均为仿真或软件在环，未验证实机安全与飞控板实时性。

![从共同状态经电机策略或角速度控制器回到 Crazyflow](release/charts/architecture.png)

本分支从 [thu-simpleflight](https://github.com/superboySB/crazyflow/tree/thu-simpleflight) 继承机体、CTBR 反馈与辨识工作流。移除预瞄和加速度前馈，控制器只读取当前目标和同源的延迟状态。实际控制输入分别为四路机械转速，或总推力与三轴角速度经 Mellinger 内环和混控产生的转速。所有模型经过同一非线性电机响应，仿真积分为 2 kHz。批量评测用 JAX，PX4 另走真实 mc_raptor 和 uORB 消息链路。

## 视频与可交互记录

[下载离线回放页](release/videos/replay.html) 后用浏览器打开，可自由切换策略、同步拖动轨迹、定位最大高度偏差与检查转速。所有视频为 MuJoCo 离屏录制。横向八字标称半幅为 1 m 和 0.5 m，单圈 6 秒。快速测试将周期缩到 4 秒，X 半幅增至 1.28 m。

| 任务 | 视频 |
|---|---|
| 控制频率 | [50 Hz](release/videos/slow.mp4) · [100 Hz](release/videos/nominal.mp4) · [500 Hz](release/videos/fast.mp4) |
| 时序变化 | [全状态延迟](release/videos/sense.mp4) · [指令延迟](release/videos/actuation.mp4) · [电机变慢](release/videos/inertia.mp4) |
| 鲁棒性 | [载荷与阵风](release/videos/gust.mp4) · [复合干扰](release/videos/compound.mp4) · [快速三圈与失稳](release/videos/rapid.mp4) |
| 专项复核 | [双频训练](release/videos/slow-training.mp4) · [高频减振](release/videos/high-training.mp4) · [两套 PX4 固件与 CTBR](release/videos/sitl.mp4) |

## 各频率下的跟踪精度

表中为八字计分两圈的三维 RMSE，单位 cm。频率指策略求值或 CTBR 外环频率。CTBR 角速度内环固定 500 Hz。神经控制器在 200 Hz 及以上仍按 100 Hz 提交记忆，50 Hz 是低频压力测试。

| 控制器 | 50 Hz | 100 Hz | 200 Hz | 400 Hz | 500 Hz |
| --- | ---: | ---: | ---: | ---: | ---: |
| RAPTOR | 15.47 | 15.29 | 15.26 | 15.25 | 15.25 |
| CTBR | 8.48 | 8.47 | 8.47 | 8.47 | 8.47 |
| JAX BPTT | 7.18 | 0.36 | 2.12 | 3.05 | 3.65 |
| CTBR tuned | 2.59 | 2.59 | 2.59 | 2.59 | 2.59 |
| Fine-tune | 5.34 | 1.23 | 1.67 | 3.70 | 4.82 |
| Distill | 5.59 | 2.25 | 3.78 | 5.22 | 6.38 |
| Lag BPTT | 4.50 | 3.88 | 3.82 | 3.79 | 3.93 |
| Rate BPTT | 0.79 | 0.95 | 1.08 | 1.97 | 2.07 |
| HF BPTT | 6.32 | 0.49 | 0.48 | 0.48 | 0.48 |

![同一轨迹的水平误差、垂直误差和电机指令变化率](release/charts/tracking.png)

### 100 Hz 下逐轴检查

| 控制器 | X RMSE · cm | Y RMSE · cm | Z RMSE · cm | Z 峰峰值 · cm | 四路平均 TV/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| RAPTOR | 8.317 | 12.686 | 1.880 | 2.107 | 0.035 |
| CTBR | 3.721 | 7.610 | 0.130 | 0.552 | 4.692 |
| JAX BPTT | 0.272 | 0.237 | 0.039 | 0.178 | 0.072 |
| CTBR tuned | 1.275 | 2.256 | 0.041 | 0.176 | 4.201 |
| Fine-tune | 0.793 | 0.934 | 0.039 | 0.158 | 0.021 |
| Distill | 1.619 | 1.555 | 0.144 | 0.537 | 0.080 |
| Lag BPTT | 2.308 | 3.122 | 0.091 | 0.253 | 0.023 |
| Rate BPTT | 0.711 | 0.619 | 0.109 | 0.409 | 0.044 |
| HF BPTT | 0.396 | 0.275 | 0.072 | 0.273 | 0.049 |

## 跨场景检验

每个单元格依次为完成数与包含失败惩罚的平均误差，单位 cm。终止后每个缺失计分样本按 1 m 误差计入。计分从第 6 秒开始，所有航次先检查预热段是否失稳。这里统一使用 100 Hz。

| 控制器 | 机体与阵风 | 再加随机延迟 | 快速大圈 | 时延网格 |
| --- | ---: | ---: | ---: | ---: |
| RAPTOR | 64/64 · 15.93 | 60/64 · 25.92 | 26/64 · 69.14 | 8/30 · 79.48 |
| CTBR | 64/64 · 8.93 | 36/64 · 48.11 | 31/64 · 59.26 | 6/30 · 81.75 |
| JAX BPTT | 64/64 · 0.55 | 49/64 · 17.67 | 6/64 · 83.59 | 13/30 · 57.11 |
| CTBR tuned | 64/64 · 2.79 | 50/64 · 25.77 | 64/64 · 6.82 | 6/30 · 80.43 |
| Fine-tune | 64/64 · 1.58 | 43/64 · 32.87 | 64/64 · 6.72 | 11/30 · 62.96 |
| Distill | 64/64 · 2.49 | 55/64 · 11.63 | 31/64 · 53.08 | 13/30 · 57.12 |
| Lag BPTT | 64/64 · 4.19 | 64/64 · 3.60 | 64/64 · 15.24 | 24/30 · 22.57 |
| Rate BPTT | 64/64 · 1.31 | 64/64 · 3.88 | 4/64 · 92.76 | 19/30 · 37.82 |
| HF BPTT | 64/64 · 0.66 | 38/64 · 38.12 | 19/64 · 59.90 | 11/30 · 61.41 |

![控制频率、线速度滞后、电机响应和扰动](release/charts/conditions.png)

**鲁棒性需要分项看。** 在 100 Hz 下，主模型通过全部 64 次机体与阵风测试，平均误差 0.55 cm。再叠加混合时延就只完成 49 次，快速大圈只完成 6 次。延迟专项在这三组各完成 64 次，快速大圈误差 15.24 cm。只追求快速大圈精度时，官方微调与调参 CTBR 同样完成 64 次，平均误差分别为 6.72 和 6.82 cm。

把误差差值按同一扰动编号配对，主模型在 64 次混合延迟中有 46 次误差低于延迟专项。但加入未完成的惩罚后，主模型平均误差反而高出 14.07 cm，配对重采样 95% 区间为 6.85–21.70 cm。该结果针对这组固定权重。换种子后的波动见训练表。

### 分开改变反馈和电机响应

下表同样用 100 Hz。全状态延迟包含姿态和角速度。线速度延迟只影响线速度。指令延迟增加目标转速的排队时间。最后一项把原机体的升降速系数都减半。表中为三维 RMSE，单位 cm。

| 控制器 | 全状态 10 ms | 线速度 30 ms | 指令 10 ms | 指令 20 ms | 电机系数 ×0.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RAPTOR | 21.26 | 12.65 | 22.00 | 终止 | 15.28 |
| CTBR | 8.91 | 6.87 | 9.25 | 终止 | 8.49 |
| JAX BPTT | 1.04 | 1.47 | 0.37 | 0.86 | 1.53 |
| CTBR tuned | 2.21 | 1.43 | 2.59 | 终止 | 2.60 |
| Fine-tune | 1.31 | 终止 | 1.23 | 1.43 | 2.30 |
| Distill | 2.17 | 5.22 | 2.37 | 4.15 | 3.12 |
| Lag BPTT | 3.39 | 3.62 | 3.88 | 3.88 | 4.49 |
| Rate BPTT | 1.30 | 6.03 | 0.96 | 0.96 | 1.19 |
| HF BPTT | 1.34 | 终止 | 0.49 | 1.49 | 1.06 |

标称悬停转速约 15,900 RPM。对四路同时加减 2,000 RPM，达到变化量 63.2% 的时间分别为 56.0 和 65.5 ms。系数减半后变成 112.0 和 131.5 ms。完整[阶跃时间](release/motors.csv)包含六组升降速。

![五种频率的观测与指令延迟网格](release/charts/delay.png)

每个格点是一条 18 秒仿真。横轴为指令排队时间，纵轴为全状态延迟，深色叉号代表提前终止。网格用来定位失稳区域，不能把单格当成真实飞行的安全阈值。[逐航次 CSV](release/metrics.csv)还包含单独丢帧、逐拍提交 GRU 记忆以及每台电机的指令变化率和饱和统计。[原生转速下限复测](release/native-ctbr.csv)为 CTBR 取消了共用的最低持续转速约束。

## 多开环境与长训

每行展示三颗训练种子各自最优检查点的 100 Hz 独立复测，数字为三个种子的均值 ± 样本标准差，单位 cm，计入失败。每种子采样量只计本阶段的跟踪训练。各配置详情见[实验协议](docs/protocol.md)。

| 配置 | 并行环境 | 每种子亿步 | 标称 | 机体与风 | 混合延迟 | 快速大圈 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| compact | 2,048 | 16.78 | 1.54 ± 0.31 | 1.71 ± 0.16 | 30.09 ± 2.45 | 7.29 ± 0.50 |
| main | 8,192 | 16.78 | 3.06 ± 0.02 | 3.40 ± 0.03 | 10.78 ± 1.25 | 16.66 ± 0.96 |
| wide | 32,768 | 16.78 | 5.87 ± 0.00 | 6.28 ± 0.00 | 7.05 ± 0.02 | 24.60 ± 0.24 |
| large | 32,768 | 67.11 | 3.06 ± 0.02 | 3.39 ± 0.02 | 10.99 ± 0.73 | 14.45 ± 3.36 |
| plain | 8,192 | 16.78 | 3.27 ± 0.49 | 3.77 ± 0.47 | 21.80 ± 5.44 | 30.92 ± 6.65 |
| long | 8,192 | 67.11 | 2.07 ± 0.06 | 2.22 ± 0.07 | 30.72 ± 4.57 | 9.17 ± 0.19 |
| fresh | 4,096 | 16.78 | 2.47 ± 0.33 | 2.77 ± 0.43 | 15.87 ± 3.67 | 40.76 ± 10.67 |
| random | 4,096 | 33.55 | 0.55 ± 0.22 | 0.77 ± 0.23 | 15.68 ± 5.19 | 83.50 ± 5.24 |
| rate | 2,048 | 4.19 | 1.18 ± 0.26 | 1.50 ± 0.17 | 4.08 ± 0.20 | 89.34 ± 3.73 |
| lag | 4,096 | 16.78 | 3.90 ± 0.03 | 4.25 ± 0.06 | 3.64 ± 0.07 | 15.28 ± 0.15 |

![并行度、样本预算和验证曲线](release/charts/training.png)

基础矩阵累计 817.89 亿个跟踪决策步，另有 25.17 亿个教师蒸馏步。高频减振专项另加 9.44 亿跟踪决策步。总数按每个仿真世界每次决策累加，未计验证、评测和 CTBR 参数搜索。各实验保留验证最佳权重和 TensorBoard，训练记录均可下载。

**环境开得更多，更新次数也要看。** 在同样 16.78 亿步预算下，2,048 个环境给出了最低标称误差，32,768 个环境的混合时延误差更低。把 32,768 环境的更新次数从 1,024 增至 4,096，标称误差从 5.87 cm 降到 3.06 cm，与同样更新次数的 8,192 环境接近。更长训练没有在所有扰动项上同时改善。

注重延迟时，三颗种子的 lag 混合误差都很接近。若已知任务是快速大圈，除了 lag 还应参考 Fine-tune 和 CTBR tuned。高频专项减少标称抖动，但在[高频独立时延测试](release/highrate/summary.csv)的 500 Hz、α = 1 条件中，HF BPTT 完成 22/32，主选完成 27/32，官方完成 29/32。高频平稳不能推导出更大的时延容限。

## 复算成本与执行器边界

[同步计时](release/timing.json)在 Ryzen 7 9700X 的 CPU 容器内完成，预热 300 次，记录 5,000 次单世界 JAX 调用。官方 RAPTOR 的 P95 / P99 为 18.16 / 22.94 μs，主选模型为 22.27 / 26.15 μs，原 CTBR 为 16.77 / 21.73 μs。CTBR 单次测量只含一次外环、一次内环和混控，100 Hz 下每次外环对应五次内环。这些时间不含仿真、通信和渲染。

主对照给所有方法设相同的最低持续机械转速。将 CTBR 的下限换回原生 0 RPM，标称误差不变。在全部 150 个时延格点，原 CTBR 完成数从 30 变成 18，调参 CTBR 从 32 变成 30。主表与附表的电机 TV 分母随可用转速区间不同。

## 权重写入固件后还有多大差别

[构建与复核流程](docs/firmware.md)实际编译四套 PX4 SITL。共 17 次闭环，15 次完成，两次快速八字提前终止。外部给出状态、姿态与目标，飞控原生 mc_raptor 求四路动作，回读 uORB 后驱动 Crazyflow。下表为按相应调用频率记录的固件结果，位置单位 cm，TV 为四个通道每秒平均累计变化量，以完整指令跨度为单位。

| 固件 | 100 Hz RMSE | 100 Hz TV/s | 400 Hz RMSE | 400 Hz TV/s | 500 Hz RMSE | 500 Hz TV/s |
|---|---:|---:|---:|---:|---:|---:|
| RAPTOR | 15.285 | 0.035 | 15.254 | 0.137 | 15.252 | 0.146 |
| JAX BPTT | 0.363 | 0.072 | 3.400 | 9.461 | 3.651 | 10.741 |
| HF BPTT | 0.487 | 0.049 | 0.479 | 0.169 | 0.479 | 0.181 |

![两套原生固件与四路电机](release/sitl/trained/control.png)

500 Hz 直接调用主权重会在两个 GRU 提交时刻之间产生快速变化的电机指令。HF BPTT 在训练中计算这些中间动作，并对指令变化率加入惩罚。100 Hz 主选精度略好，400 和 500 Hz 下高频专项更平稳。固件与批量 JAX 闭环会累积浮点差异，特别是振荡工况。核验时使用同一观测逐步复算动作，详见[固件报告](docs/firmware.md)。

![高频输出与中间指令平滑实验](release/highrate/sweep.png)

[快速三圈](release/videos/rapid.mp4)中，官方和主选权重分别在仿真第 8.913 和 6.288 秒触发 1 m 位置误差阈值。Lag BPTT 在 100 Hz 标称条件下误差为 3.88 cm，快速三圈为 14.74 cm。JAX 和 PX4 两种闭环的首次触发时刻一致。视频时间相对 6 秒预热结束处计时，终止标记按首次缺失采样取整。见[逐次记录](release/rapid/metrics.csv)和[固件输出](release/sitl/lag/fast.json)。

## 从空目录复现

需要 Linux x86-64、Bash 和可运行的 Docker Engine。首次拉取代码、构建镜像和编译 PX4 要联网。CPU 路径就能重跑全部表格、渲染和固件闭环。长训建议使用已支持 GPU 容器的 NVIDIA 主机。宿主不用安装 Python、JAX、MuJoCo、Isaac Lab、PX4 工具链或桌面环境。

### 1. 获取并检查环境

可在 GitHub 下载 raptor 分支 ZIP 后解压。以下用一次性 Docker 容器取代码，在准备好的空目录执行。

```bash
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/checkout" -w /checkout alpine/git@sha256:9715cfe170c5ace9f686bf65e325bca30296b8ad7ba20a910e4db2df17a224d5 \
  clone --depth 1 --single-branch --branch raptor \
  https://github.com/superboySB/crazyflow.git .
export CF_DEVICE=cpu
./dani setup
./dani test
```

[Dockerfile](.devcontainer/Dockerfile)、[CPU 清单](requirements-cpu.lock) 和 [GPU 清单](requirements-gpu.lock) 固定依赖。脚本将代码与 release 只读挂载到 /work，结果写到 outputs。首次构建后，普通测试和发布权重评测不再访问模型仓库。要从上游重新抓取并核验权重，运行 `./dani reference`，对照[官方张量、Python 和 C++ 自检](docs/official.md)。

### 2. 在同一个容器中对跑

```bash
export CF_DEVICE=cpu
./dani evaluate
./dani response
./dani benchmark
./dani highrate
./dani replicates
./dani charts --input outputs/evaluation
```

- `evaluate` 在同一个容器、同一个 Python 进程中运行全部控制器。结果位于 `outputs/evaluation/{metrics.csv,native-ctbr.csv,traces.npz,evaluation.json}`。想先看八个回放工况可另跑 `./dani evaluate --demos --out outputs/quick`。正式表使用默认完整批量。
- `response` 输出 `outputs/motors.csv`，`benchmark` 输出 `outputs/timing.json`。`replicates` 遍历每个训练检查点的独立场景，输出 `outputs/replicates.csv`。
- `charts` 从逐次飞行数据和训练记录生成统计与图表，见 `outputs/charts/`。发布版的[配对差值](release/charts/paired.csv)、[分组汇总](release/charts/summary.csv)、[逐种子表](release/replicates.csv)可用作对照。训练时的验证误差、完整飞行 RMSE 和计入失败的惩罚误差有不同定义，见[协议](docs/protocol.md)。

### 3. 编译并运行 PX4 SITL 闭环

```bash
export CF_DEVICE=cpu
./firmware/reproduce
./dani export --model release/selected.npz --out outputs/policy.hpp
./dani check-export release/selected.npz
```

[固件目录](firmware/)含 PX4 v1.18.0 的构建入口、自定义模块、uORB 桥和闭环校验代码。构建时拉取固定提交和所需子模块，生成原版和自训权重两个主对照 SITL 可执行文件。第二个模型编入原生 mc_raptor。每次飞行都把真实状态和目标送给 PX4，再用 actuator_motors 的回读指令推进 Crazyflow。记录写入 `outputs/px4/{official,trained}`。高频和长延迟专项也会各自编译并运行独立工况。另可用导出的头文件做纯 C++ 数值核验。[固件手册](docs/firmware.md)说明单独换权重、频率和电机响应的方法。

### 4. 导出视频和离线交互回放

```bash
export CF_DEVICE=cpu
./dani movie --input outputs/evaluation/traces.npz
./dani movie --input outputs/evaluation/traces.npz --rate-only
./dani movie --input outputs/evaluation/traces.npz --cases fast --methods 0 2 8 --video-only --no-gif --out outputs/high
./dani evaluate --agile --out outputs/rapid
./dani movie --input outputs/rapid/traces.npz --video-only --no-gif
./dani python -m raptor.media.sitl --input outputs/evaluation \
  --firmware outputs/px4 --out outputs/videos/sitl.mp4
```

打开 `outputs/videos/replay.html`，可在同一时刻查看策略差异、误差、倾角与转速。只想看仓库内的记录，用 `./dani movie --html-only` 即可。视频用 MuJoCo 离屏渲染，物理来自 Crazyflow，回放不会重新求解轨迹。见[视频字段与复现](docs/videos.md)。

### 5. 重新训练与选模

无 GPU 时可先检查反传、事件日志与模型保存。

```bash
CF_DEVICE=cpu ./dani train --init scratch --envs 32 --steps 2 \
  --validation-horizon 40 --out outputs/smoke
```

在可用的 GPU 主机上执行。单条命令只使用指定卡，`device=0` 是示例。第一次可先用 `--only random-17` 跑一条完整路线，再执行全套。脚本验证已经完成的配置并跳过，遇到部分写入的目录会停下，换用新目录可保留旧记录。

```bash
export CF_DEVICE=gpu CF_GPUS=device=0
./dani setup
./dani suite --dry-run
./dani suite --only random-17
./dani suite
./dani suite --select outputs/retrained
```

[训练矩阵](docs/protocol.md)含 10 个配置、每个 3 个种子。并行执行时给每个进程单独的 GPU 和互不重叠的 `--only` 标签。lag 先完成同种子的 main，rate 先完成同种子的 random。用 `./dani tensorboard outputs/runs` 看自己的训练，或另开终端执行 `./dani tensorboard release` 查看仓库附带的事件，浏览器访问 [localhost:6006](http://127.0.0.1:6006)。

```bash
export CF_DEVICE=cpu
./dani evaluate --weights outputs/retrained --model outputs/retrained/selected.npz \
  --out outputs/retrained-eval
./dani replicates --runs outputs/runs --out outputs/retrained-seeds.csv
./dani charts --input outputs/retrained-eval --runs outputs --out outputs/retrained-charts
./firmware/build outputs/retrained/selected.npz
./dani python -m firmware.verify --binary outputs/px4/trained/px4 \
  --model outputs/retrained/selected.npz
```

[CTBR 搜索与消融](docs/ctbr.md)给出重新搜索增益的命令。传 `--gains` 给 evaluate 可换成自己的搜索结果。高频专项的追加训练与评测见[高频协议](docs/protocol.md)，重训后给 evaluate 传 `--hf outputs/stability/actor.npz` 替换默认高频权重。主权重按验证集选出，各专项策略另外保存。所有发布训练只保留最佳权重、配置、验证分数、逐步历史和事件文件。[完整记录](release/runs/)支持对照训练预算与种子波动。

### 6. 换机体与参数辨识

```bash
CF_DEVICE=cpu ./dani identify check
CF_DEVICE=cpu ./dani identify drag-check
./dani identify init
```

前两项使用合成数据检查物理拟合与闭环诊断。第三项只生成测量模板。测量单位、惯量、推力曲线、转子响应、阻力、独立验证和重新训练见[参数辨识教程](docs/identification.md)与[机体参数表](config/README.md)。已发布模型仅经过仿真与 PX4 软件在环验证，未在实机或飞控板上飞行。
