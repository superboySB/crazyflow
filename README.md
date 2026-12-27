# SimpleFlight × Crazyflow · 六类轨迹跟踪

在 [SimpleFlight](https://github.com/thu-uav/SimpleFlight) 的任务中，用 Crazyflow 的 43.4 g Crazyflie、角速率控制器与电机模型以 500 Hz 积分，策略以 100 Hz 发指令。训练时只飞五次多项式和交替折线，测试时加入五角星与三种速度的 8 字。

**8192 环境下，在预览控制器上训练的 BPTT 平均位置误差为 1.98 cm，完成率 99.97%。** 固定控制器为 5.55 cm。完全由网络给出角速率与推力的直接 PPO 长训后达到 2.99 cm，完成率 99.99%。这些结果来自仿真，真实飞行仍需辨识和实测。

[从空目录复现](#从空目录复现) · [任务与对照协议](docs/protocol.md) · [参数辨识](docs/identification.md) · [80 ms 补偿视频](docs/media/fast-stress-80ms.mp4) · [THU-UAV 25 个仓库索引](docs/coverage.md)

![离屏回放与误差曲线](docs/media/preview.gif)

视频中的青色为实际飞行，橙色为目标，红线为同条件下固定控制器的误差。片段取成功局误差的中位样本。全部独立测试数据含失败记录。

| MuJoCo 视频 | 条件 | 指令延迟 | 加速度扰动峰值 | 策略 / 固定控制器平均误差 | 样例编号 |
| --- | --- | ---: | ---: | ---: | --- |
| [高速 8 字](docs/media/fast-stress.mp4) | stress | 10 ms | 1.34 m/s² | 4.22 / 10.36 cm | [第 14 局](docs/media/fast-stress.json) |
| [交替折线](docs/media/zigzag-mixed.mp4) | mixed | 0 ms | 0.57 m/s² | 1.83 / 6.50 cm | [第 73 局](docs/media/zigzag-mixed.json) |
| [五次多项式](docs/media/poly-stress.mp4) | stress | 0 ms | 0.94 m/s² | 2.74 / 7.45 cm | [第 84 局](docs/media/poly-stress.json) |
| [五角星](docs/media/pentagram-nominal.mp4) | nominal | 0 ms | 0.00 m/s² | 1.04 / 3.61 cm | [第 0 局](docs/media/pentagram-nominal.json) |

[验证选出的权重](release/bptt-8192-89/best.npz) · [对应配置](release/bptt-8192-89/config.json) · [逐次训练记录](release/bptt-8192-89/history.jsonl) · [原始 TensorBoard 所在目录](release/bptt-8192-89/)

## 实验结果

下表以厘米给出全程位置误差，均值和样本标准差来自三个训练种子，固定控制器为一次确定性评测。三档条件与各类轨迹等权。数字后缀为并行环境数。成功指飞满 10 秒未触发终止，动作变化越小越平滑。每个种子均按验证集挑选检查点。训练时间按三次运行取均值，含编译和验证，单位为分钟。

| 方法 | 常规 | 混合 | 强扰动 | 三档均值 ± SD | 完成率 | 动作变化 | 分钟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | 4.16 | 5.34 | 7.13 | 5.55 | 100.00% | 0.0159 | — |
| blind-8192 | 31.12 | 31.09 | 31.19 | 31.13 ± 0.28 | 99.81% | 0.0677 | 0.8 |
| direct-8192 | 4.37 | 4.87 | 5.93 | 5.05 ± 0.43 | 99.99% | 0.0191 | 0.9 |
| ppo-2048 | 2.50 | 2.82 | 4.30 | 3.21 ± 0.22 | 99.72% | 0.0240 | 1.7 |
| ppo-8192 | 3.14 | 3.50 | 4.95 | 3.86 ± 0.12 | 99.83% | 0.0217 | 0.8 |
| ppo-32768 | 3.40 | 4.00 | 5.39 | 4.26 ± 0.11 | 100.00% | 0.0189 | 0.7 |
| bptt-8192 | 1.53 | 1.84 | 2.58 | 1.98 ± 0.03 | 99.97% | 0.0284 | 1.8 |
| bptt-32768 | 1.84 | 2.31 | 3.31 | 2.48 ± 0.02 | 99.96% | 0.0308 | 1.1 |
| direct-8192-long | 2.38 | 2.86 | 3.74 | 2.99 ± 0.21 | 99.99% | 0.0177 | 2.6 |
| direct-32768-long | 4.22 | 4.61 | 5.48 | 4.77 ± 0.26 | 99.99% | 0.0209 | 2.1 |
| ppo-8192-long | 2.48 | 2.89 | 4.36 | 3.24 ± 0.33 | 99.77% | 0.0240 | 2.6 |
| freegrad-8192-long | 1.57 | 2.64 | 4.36 | 2.86 ± 0.29 | 99.33% | 0.0259 | 5.6 |
| bptt-8192-lag | 1.67 | 2.02 | 3.06 | 2.25 ± 0.02 | 99.89% | 0.0206 | 1.8 |

![训练曲线与常规预算对照](release/analysis/comparison.png)

### 怎样取舍

1. **预览最重要。** `ppo` 和 `bptt` 都修正同一固定预览控制器。`blind` 对先验和策略同时屏蔽预览点。与同预算 8192 环境 PPO 相比，平均误差增加 27.27 cm。完成率只检查能否飞完整局，不能替代跟踪精度。
2. **并行度有代价。** 常规训练每种子 419,430,400 个控制步。残差 PPO 从 2048 增到 32768 环境，平均时间从 100.3 缩到 43.7 秒，误差从 3.21 增至 4.26 cm。BPTT 从 8192 增到 32768，平均快约 38%，误差多 0.50 cm。相同步数下更大的批次意味着更少的更新。
3. **直接控制值得长训。** `direct` 不加解析控制量。8192 环境训练到 1,677,721,600 步，平均误差从 5.05 降至 2.99 cm，三对种子都改善。若先训练四分之一预算的直接 PPO，再用物理梯度微调，`freegrad` 达到 2.86 cm，三对中两对更好，但完成率下降到 99.33%。表格时间计入前置 PPO。BPTT 的目标含额外距离项，并使用动力学梯度，跨方法的差异不能单独归因于优化器。

### 时延与失效边界

固定 60 ms 时，普通 8192 环境 BPTT 只完成 70.70%。用训练时随机延迟扩展到 60 ms 的 `bptt-8192-lag`，完成率为 99.74%，平均误差 5.79 cm，代价是主表误差增加 0.27 cm。下图扫描了各方法的固定指令延迟。

另用三组普通 BPTT 权重做独立补充试验，每档和每种方法各 1152 架次。80 ms 时，在标称机体上提前模拟待执行的指令，完成率从 31.77% 升至 100%，误差从 57.81 降至 3.98 cm。把 80 ms 误判为 60 或 100 ms，完成率为 99.83% 和 99.05%。这种方法依赖电机、控制器内部状态和额外算力，尚未验证机载实时性。

[高速 8 字 80 ms 视频](docs/media/fast-stress-80ms.mp4) 的红线为相同策略关闭预测后的误差，失效后按终止阈值计。[样例记录](docs/media/fast-stress-80ms.json)

![强扰动下固定指令延迟扫描](release/analysis/latency.png)

## 控制回路

![观测、控制、原生物理与学习信号](release/analysis/architecture.png)

## 从空目录复现

面向 Linux，宿主只需能启动容器的 Docker 与 Bash。CPU 可跑测试、评测和离屏录制。正式训练使用 NVIDIA GPU，宿主的驱动和 Docker GPU 运行时需已可用。无需在宿主安装 Git、Python、CUDA 工具包、Isaac、MuJoCo、FFmpeg 或桌面。以下命令在同一终端运行，首次拉镜像和构建时需要网络。

### 1. 拉取并配置

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" -w /work \
  alpine/git@sha256:9715cfe170c5ace9f686bf65e325bca30296b8ad7ba20a910e4db2df17a224d5 \
  clone --depth 1 --single-branch --branch thu-simpleflight https://github.com/superboySB/crazyflow.git thu-simpleflight
cd thu-simpleflight
export CF_DEVICE=cpu
./dani setup
./dani test
```

[构建文件](.devcontainer/Dockerfile) 和版本清单 [CPU](requirements-cpu.lock) / [GPU](requirements-gpu.lock) 固定运行环境。容器只读挂载项目，写入范围为 `outputs/`。默认测试包括奖励、参考轨迹、动作延迟、策略因果性、辨识、发布权重、TensorBoard 和视频解码。可选 `./dani reference` 会用另一个联网 CPU 容器重新生成上游核验数据。

### 2. 载入验证最佳策略

```bash
read -r BEST < release/analysis/selected.txt
./dani evaluate "release/$BEST" --envs 32 --out outputs/quick
./dani movie "release/$BEST" --out outputs/media
./dani tensorboard release
```

评测自动加入固定控制器。回放默认按正式测试的 256 局重新生成并选取中位成功样本，写入 `outputs/media/`。打开 [TensorBoard](http://127.0.0.1:6006)，先看 `validation/error`、`validation/success`，再看 `train/reward`。横轴是更新次数，跨并行度比较要乘 50 和环境数。用 Ctrl+C 退出，后面的命令在仓库根目录执行。

### 3. 训练和复飞

```bash
export CF_DEVICE=gpu CF_GPUS=device=0
./dani setup
./dani train --method bptt --envs 8192 --steps 1024 --seed 17 --check 128 --out outputs/own
./dani evaluate outputs/own --envs 256 --isolate --latency --out outputs/own-test
```

`CF_GPUS` 指宿主允许 Docker 使用的 GPU，也可设为 `device=GPU-…`。运行时只使用一块卡。无 GPU 时保留 `CF_DEVICE=cpu` 并用 `./dani train --envs 32 --steps 2 --out outputs/smoke` 检查流程。显存不够时可调低环境数，改变并行度后优化轨迹也会变化。训练目录必须为空或使用新名字，防止覆盖已有结果。

### 4. 重算完整对照

```bash
# 只评已发布模型
./dani evaluate release/*/best.npz --isolate --latency --out outputs/published
./dani charts --root release --tests outputs/published --out outputs/report

# 查看全部配置，或只重训选中的策略及其前置模型
./dani suite --dry-run
read -r BEST < release/analysis/selected.txt
./dani suite --only "$BEST" --out outputs/champion

# 从种子开始重训所有方法，然后统一评测和制图
./dani suite --out outputs/repeat
./dani evaluate outputs/repeat/*/best.npz --isolate --latency --out outputs/repeat-test
./dani charts --root outputs/repeat --tests outputs/repeat-test --out outputs/repeat-analysis
```

`suite` 顺序读取每个正式运行的 `config.json`，包括方法、种子、并行度、学习率覆盖、训练时长和验证周期。重训耗时远高于载入策略评测。日志中的 `seconds` 是原训练机器的实测时间。所有权重为 NumPy 数组，无需 pickle。最大并行度为 32768。各组使用相同的留出测试键，硬件与数值库差异会改变逐步结果。

### 5. 换机体与参数辨识

原始基准使用 [vehicle.toml](config/vehicle.toml) 和 [controller.toml](config/controller.toml)。参阅[机体测量与参数辨识教程](docs/identification.md)、[参数字段](config/README.md) 和[辨识方案 PDF](docs/Crazyflie与Crazyflow_BPTT关键问题与辨识方案.pdf)。先验证数据处理流程。

```bash
./dani identify check
./dani identify drag-check
```

以上只生成合成数据。请勿把闭环阻力拟合直接写入一阶原理模型。按教程用独立的实测日志拟合物理参数后，在 `train`、`evaluate`、`movie` 三个命令使用一致的 `--model-params outputs/measurements/physical.toml --controller-params config/controller.toml`。

## 核验入口

| 内容 | 文件 |
| --- | --- |
| 完整任务、动作、奖励和对齐边界 | [实验协议](docs/protocol.md) |
| 配置、最佳 actor、更新编号、逐次记录与 TensorBoard | [全部运行](release/) |
| 逐轨迹指标与逐飞行数组 | [metrics.csv](release/test/metrics.csv) · [flights.npz](release/test/flights.npz) · [评测配置](release/test/test.json) |
| 分组统计与配对差 | [逐种子](release/analysis/seeds.csv) · [汇总](release/analysis/summary.csv) · [配对](release/analysis/contrasts.csv) |
| 飞行器、任务、训练、评测与回放 | [plant](pilot/plant.py) · [task](pilot/task.py) · [train](pilot/train.py) · [evaluate](pilot/evaluate.py) · [movie](pilot/movie.py) |

[补偿前后的逐场景数据](release/test/delay.csv) 和[逐局数组](release/test/delay.npz) 使用另一套种子，保留已知延迟和额外预测开销。复现这项补充测试时，使用三组普通 bptt 权重。

```bash
CF_DEVICE=cpu ./dani python -m pilot.latency \
  release/bptt-8192-17 release/bptt-8192-43 release/bptt-8192-89
```

同一编号规则下生成 80 ms 视频与对应 JSON。

```bash
CF_DEVICE=cpu ./dani movie release/bptt-8192-17 --envs 64 --seed 19216 \
  --cases fast-stress --compensate-ms 80 --out outputs/bonus
```
