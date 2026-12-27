# 从 Docker 到飞行回放

[返回演示](../README.md) · [算法与协议](method.md) · [全部评测表](results.md) · [参数辨识](identification.md)

## 1. 拿到分支和容器

在代码托管页选择 `thu-flightbench` 分支，下载 ZIP 并解压，或在现有仓库切换到该分支。在含有 `dani` 的目录运行命令。需要 Linux 的 Bash、可用的 Docker Engine 及构建、运行容器的权限。GPU 路线还需要宿主 NVIDIA 驱动和已配置的 NVIDIA Container Toolkit。容器包含 Python、JAX、SciPy、TensorBoard、MuJoCo、OSMesa、FFmpeg 和测试工具。无需在宿主机额外安装这些库、ROS、Unity、Isaac Lab 或图形桌面。

```bash
# 如下载 ZIP 后丢失可执行位
chmod +x dani scripts/identify.sh scripts/flightbench.sh

# 无 GPU 也可以完成模型评测、离屏回放、指标核对和参数辨识
CF_DEVICE=cpu ./dani setup

# 有空闲 GPU 时再构建 GPU 镜像，下例选宿主第 0 卡
CF_DEVICE=gpu CF_GPUS=device=0 ./dani setup
```

`./dani setup` 未指定设备时自动选择。若明确要求 GPU，探测失败会退出并提示检查驱动。模型长训需要足够的空闲算力和显存。`CF_GPUS` 只对当前命令生效，也可用 Bash 的 `export` 固定到当前终端。默认关闭 XLA 显存预分配。容器内仓库 `/work` 只读，`/work/outputs` 和 `/outputs` 都映射仓库中的 `outputs/`，该目录是所有持久化输出的位置。重复训练或评测请指定新目录，避免混用旧检查点。

镜像由 [Dockerfile](../.devcontainer/Dockerfile)、[CPU 锁文件](../requirements-cpu.lock)和 [GPU 锁文件](../requirements-gpu.lock)构建。运行时挂载源码，切换分支后建议先 `setup` 确认镜像匹配。发布训练使用 NVIDIA RTX PRO 5000 72GB Blackwell 和 JAX 0.12.0.1，正式测试在 AMD Ryzen 7 9700X CPU 上完成。设备、并行形状、驱动或编译器不同都可能使浮点轨迹变化。复测先保持默认 batch、种子和样本数。

## 2. 下载并核对原始地图

```bash
CF_DEVICE=cpu ./dani maps
CF_DEVICE=cpu ./dani difficulty
./dani test
```

`maps` 按 [FlightBench 的下载入口](https://github.com/thu-uav/FlightBench/blob/af88801836c4a21c3e80f8a3e2182961afcb73a1/docs/README.md#use-existing-or-custom-scenarios)获取 [scene.zip](https://drive.google.com/file/d/1eBNju9oelVIcZc-yNd5Tm5ABRCHuhc8S/view)。压缩包约 91 MiB，转换后的 `outputs/maps.npz` 约 1.1 MiB。仓库不再分发其原始地图。压缩包 SHA-256 必须为

```text
723b20542af845702c25980a0900d3533ea281e8f5d2df8d0c5e69545e9fd69f
```

若自动下载受限，可以在能访问上游的机器下载后，把原压缩包保存为 `outputs/scene.zip`，再执行以下命令。不要解压或重新打包。

```bash
CF_DEVICE=cpu ./dani maps --archive outputs/scene.zip
CF_DEVICE=cpu ./dani difficulty --archive outputs/scene.zip
```

`difficulty` 还要读取压缩包内的填充点云。默认测试会检查八个航点任务、五个点集、单机与批量积分一致性、碰撞、计时、梯度、MPC、学生输入、已发布的权重与 TensorBoard 选择结果，并运行辨识相关测试。测试不会重跑长训。

## 3. 先试一个模型

```bash
CF_DEVICE=cpu ./dani evaluate --policies robust --seeds 11 --out outputs/quick
CF_DEVICE=cpu ./dani play --scores outputs/quick --run robust_11 \
  --domain storm --cases racing-mid maze-high --gif
```

打开 `outputs/movies/robust_11-storm-racing-mid.mp4`。评测默认使用分支中的 `release/`。所有飞行动力学、扰动和碰撞已经在评测阶段计算。MuJoCo 按记录的位姿回放真实 CF21B 模型。背景用点云垂直合并得到的柱体与盒体近似，地板、黄色航点环只用于示意。渲染几何不会进入碰撞评分。视频 1440 × 900、25 fps，叠加速度、中心到原始三维点集的距离、航点计数和实时轨迹。片尾保留约半秒供阅读。

要复现首图及故障对照，可只评测下列两项。`--run` 使用 `算法_种子`，固定算法只用名称。

```bash
CF_DEVICE=cpu ./dani evaluate --policies route fixed5 --seeds 11 --out outputs/pair
CF_DEVICE=cpu ./dani play --scores outputs/pair --run route_11 --cases racing-mid --gif
CF_DEVICE=cpu ./dani play --scores outputs/pair --run fixed5 --cases racing-mid
CF_DEVICE=cpu ./dani explore --scores outputs/pair --out outputs/pair.html
```

`--repeats 2` 可缩短试运行，但会改变两组风扰动的抽样序列，不能直接对照正式表格。`--seeds` 的顺序决定保存哪一个训练种子的回放。评测记录所选第一个种子在每条航线、每个工况的第一个样本，其他样本全部计入结果。故障案例也会保存。

## 4. 完整复测、图表、视频

```bash
# 默认从 release 读取全部模型，在 CPU 上运行
./dani compare

# 完整批量渲染，依赖上一步生成的回放记录
./dani gallery

# 已发布的结果可直接重画图和汇总表，不需要重新评测
CF_DEVICE=cpu ./dani curves --out outputs/released-plots
```

`compare` 和 `gallery` 由[脚本](../scripts/flightbench.sh)串联常用命令。默认 `compare` 依次执行以下步骤，选择一种方式即可。测试和强风扫描会拒绝已存在的同名结果目录。

```bash
CF_DEVICE=cpu ./dani evaluate --root release --out outputs/test
CF_DEVICE=cpu ./dani evaluate --guard-test --root release --out outputs/guard
CF_DEVICE=cpu ./dani explore --scores outputs/guard --out outputs/guard.html
CF_DEVICE=cpu ./dani stress --root release --out outputs/stress
CF_DEVICE=cpu ./dani shifts --root release --out outputs/shifts
CF_DEVICE=cpu ./dani explore --scores outputs/test --out outputs/explorer.html
CF_DEVICE=cpu ./dani curves --root release --scores outputs/test \
  --stress outputs/stress --out outputs/plots
```

离线打开 `outputs/explorer.html`，点击成功率单元格可切到对应方法与航线。按空格播放或暂停，拖动时间条或点击速度图定位。两侧共用起飞时间，较早结束的轨迹停在最后一帧。可下载[已生成的回放](media/explorer.html)直接使用，网页无需网络。完整重绘要求所有方法、三个训练种子、吞吐与难度数据齐全。单个方法也可以单独执行 `evaluate`、`play` 和 `explore`。

| 文件 | 内容 |
| --- | --- |
| `outputs/test/scores.json` | 测试种子、样本数、每策略和每航线统计、在线延时、样条代价及规划耗时 |
| `outputs/test/outcomes.npz` | `运行名__指标`，每项形状为 [139,8]，行按标称、起飞、阵风、强扰动排列，列为航线 0–7 |
| `outputs/test/运行名.npz` | 回放的 100 Hz 数据，每条为 [时间,13]，按位置 xyz、四元数 xyzw、线速度、线加速度排列 |
| `outputs/stress/stress.npz` | `运行名__指标` 的 [9,32,8] 数组，三个轴为风力档、重复编号、航线 |
| `outputs/shifts/shift.md` | 额外命令延迟、阻力与惯量偏差表，回放可选 `--scores outputs/shifts --domain lag80pred` |
| `outputs/plots/results.md` | 完整数表、每种子最佳步和配对差异 |
| `outputs/plots/*.png` | 结构、训练、效率、风力和运动代价图 |

`outcomes.npz` 中 `start`、`finish`、`stop` 是从零开始的物理步索引。`gate1` 至 `gate4` 是从起飞到达该门的 2 ms 步数，−1 表示未到或该门不存在。`seconds` 对应逐门终止时间。未通过终点判定时，条件速度与运动指标保存为 NaN。可直接在同一 Docker 环境查询。

```bash
CF_DEVICE=cpu ./dani python -c '
import numpy as np
x = np.load("release/test/outcomes.npz", allow_pickle=False)
a, b = (x[k + "__success"][-64:] for k in ["robust_11", "route_11"])
print("both / robust only / route only / neither")
print((a & b).sum(), (a & ~b).sum(), (~a & b).sum(), (~a & ~b).sum())'
```

## 5. 从头训练

以下命令运行全部对照。单卡串行跑各算法，每个更新内部并行展开成千上万架物理世界。`train-all` 默认写入新目录 `outputs/runs`。不想改动已有结果时，直接给出新的目录名。

```bash
CF_DEVICE=gpu CF_GPUS=device=0 ./dani train-all outputs/runs
./dani compare outputs/runs outputs/retrained
./dani gallery outputs/retrained/test outputs/retrained/movies
```

可以先做一次 CPU 小样本检查。以下预算只验证数据流。

```bash
CF_DEVICE=cpu ./dani train --seeds 11 --envs 16 --iterations 3 \
  --horizon 8 --minibatches 4 --epochs 1 --validation-size 16 \
  --out outputs/smoke/route
CF_DEVICE=cpu ./dani evaluate --root outputs/smoke --seeds 11 \
  --policies route --repeats 1 --out outputs/smoke-test
```

如需逐项复现，下面是 `train-all` 所使用的等效训练顺序。各训练入口默认种子为 `11 29 47`。默认 PPO 预算为 8192 环境 × 32 步 × 1200 次迭代，学生为 4096 环境 × 32 步 × 500 次迭代。各组 PPO、教师蒸馏和残差学习之间的依赖见[协议](method.md)。选择手动流程时，先把 `base` 换成新的结果目录。

```bash
export CF_DEVICE=gpu
export CF_GPUS=device=0
base=outputs/manual
CF_DEVICE=cpu ./dani difficulty --out "$base/difficulty.json"
./dani train --out "$base/route"
./dani train --objective robust --out "$base/robust"
./dani train --mode depth --out "$base/depth"
./dani distill --teachers "$base/robust" --mode vision --out "$base/vision"
./dani train --envs 2048 --chunks 4 --out "$base/small"
./dani distill --teachers "$base/robust" --mode imu --out "$base/imu"
./dani scale --out "$base/scale.json"
./dani train --objective robust --transfer --out "$base/transfer"
./dani train --mode vision_rl --priors "$base/vision" --objective robust --out "$base/vision_rl"
./dani train --mode imu_rl --priors "$base/imu" --objective robust --out "$base/imu_rl"
./dani compare "$base" outputs/manual-eval
```

每个训练种子只有推理所需的最佳检查点、配置、选择记录和 TensorBoard 事件。学生还保留 BC 阶段的最佳检查点。没有保存每一轮的优化器状态或训练缓冲区。`best.npz` 用于推理和后续阶段，不能从中逐位恢复中断时的优化器。

## 6. 查看 TensorBoard 和重新核对指标

```bash
# 已发布的训练曲线
./dani tensorboard

# 或者另开终端查看自己的训练
TB_PORT=6007 ./dani tensorboard outputs/runs
```

打开 [本机 6006](http://127.0.0.1:6006) 或 [本机 6007](http://127.0.0.1:6007)。优先看 `validation/quality`、`validation/success`、`validation/progress_speed` 以及 `cases/` 下的逐航线曲线。PPO 的 `train/samples` 为累计决策数，`train/samples_per_second` 使用含当次即时编译的训练更新时间。学生的 `train/teacher_probability` 可以核对从 BC 到完全自主执行的过渡。

如需检查所保存的推理权重，可重放训练时固定的 512 架次验证集。该命令对 BC 和完整训练的检查点分别重放，只生成差异记录，不会重新选择权重。CPU 与 GPU 上的浮点算子、累积积分和离散深度单元选择可能不同。训练曲线和选权以原训练设备的日志为准，正式独立评测全部使用 CPU。

```bash
CF_DEVICE=cpu ./dani recheck --out outputs/recheck-cpu.json
CF_DEVICE=gpu CF_GPUS=device=0 ./dani recheck --out outputs/recheck-gpu.json
```

若要重新合成延迟补偿 GIF，请先执行 `gallery` 生成完整的两段 MPC 录像，再执行 `CF_DEVICE=cpu ./dani delay --scores outputs/shifts --out outputs/movies`。两个视频按相同时间采样，先结束的一侧停在最后一帧。

可选地运行原版评分函数。命令会下载固定提交的 `bag_parser.py`，核对 SHA-256 后只执行三个计算函数，读取本分支生成的内存轨迹。原脚本无需安装 ROS。在离线环境中，可以把[该文件](https://raw.githubusercontent.com/thu-uav/FlightBench/af88801836c4a21c3e80f8a3e2182961afcb73a1/flightbench/script/bag_parser.py)放在 `outputs/`，追加 `--source outputs/bag_parser.py`。

```bash
CF_DEVICE=cpu ./dani parity
```

## 7. 接入自己的机体参数

默认模型直接可用。要更换质量、惯量、电机或阻力参数，先读[参数表](../config/README.md)与[辨识教程](identification.md)。可用两套合成日志验证拟合工具，不需要连接飞行器。

```bash
./dani identify check
./dani identify drag-check
```

完成实测和验证后，将导出的物理表显式传入训练，另存结果。推理会读取权重内的物理和控制器配置。更换校准后不要与默认校准的基线混在同一次 `evaluate` 中。

```bash
./dani train --model-params outputs/measurements/physical.toml \
  --controller-params config/controller.toml --out outputs/my-cf/route
CF_DEVICE=cpu ./dani evaluate --root outputs/my-cf --policies route --out outputs/my-cf-test
```

合成例子只核对软件，飞行视频均为仿真。将策略用于实体飞行前仍要单独验证定位、传感器、执行延迟与安全保护。
