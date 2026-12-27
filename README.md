# NeuralIMC × Crazyflow · 预测误差能帮上忙吗

在 [NeuralIMC](https://github.com/thu-uav/NeuralIMC) 的轨迹跟踪任务中，43.4 g Crazyflie 只在多项式与交替折线上训练，再飞五角星和圆形。**加入有符号预测误差后，8192 环境 BPTT 的全程平均位置误差从 7.80 cm 降到 6.10 cm**。三个种子都改善。采用原版误差表示的 BPTT 为 6.29 cm，完成率 100%。固定预览控制器为 15.68 cm。

本分支沿用 Crazyflow 的机体、电机、姿态控制和 500 Hz 一阶原理动力学。策略每 20 ms 给出角速度和推力。结论限于此仿真配置。奖励与轨迹逐项和上游 PyTorch 函数对照，详见[任务与对照协议](docs/protocol.md)。

[从空目录复现](#从空目录复现) · [参数辨识](docs/identification.md) · [80 ms 补偿视频](docs/media/star-stress-80ms.mp4) · [THU-UAV 工作索引](https://github.com/superboySB/crazyflow/blob/thu-simpleflight/docs/coverage.md)

![离屏回放与误差曲线](docs/media/preview.gif)

视频中的青色为实际飞行，橙色为目标，红线为同条件下固定控制器的误差。片段取成功局误差的中位样本。全部独立测试数据含失败记录。

| MuJoCo 视频 | 条件 | 指令延迟 | 加速度扰动峰值 | 策略 / 固定控制器平均误差 | 样例编号 |
| --- | --- | ---: | ---: | ---: | --- |
| [五角星](docs/media/star-stress.mp4) | stress | 40 ms | 3.74 m/s² | 6.55 / 18.38 cm | [第 245 局](docs/media/star-stress.json) |
| [圆形](docs/media/circle-mixed.mp4) | mixed | 0 ms | 2.14 m/s² | 3.81 / 9.90 cm | [第 51 局](docs/media/circle-mixed.json) |
| [交替折线](docs/media/zigzag-stress.mp4) | stress | 0 ms | 3.18 m/s² | 8.89 / 28.80 cm | [第 35 局](docs/media/zigzag-stress.json) |
| [五次多项式](docs/media/poly-nominal.mp4) | nominal | 0 ms | 0.00 m/s² | 1.39 / 1.92 cm | [第 9 局](docs/media/poly-nominal.json) |

[验证选出的权重](release/bptt-8192-89/best.npz) · [对应配置](release/bptt-8192-89/config.json) · [逐次训练记录](release/bptt-8192-89/history.jsonl) · [原始 TensorBoard 所在目录](release/bptt-8192-89/)

## 实验结果

下表以厘米给出全程位置误差，均值和样本标准差来自三个训练种子，固定控制器为一次确定性评测。三档条件与各类轨迹等权。数字后缀为并行环境数。成功指飞满 10 秒未触发终止，动作变化越小越平滑。每个种子均按验证集挑选检查点。训练时间按三次运行取均值，含编译和验证，单位为分钟。

| 方法 | 常规 | 混合 | 强扰动 | 三档均值 ± SD | 完成率 | 动作变化 | 分钟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed | 10.96 | 15.84 | 20.24 | 15.68 | 99.93% | 0.0446 | — |
| plain-8192 | 9.34 | 12.55 | 18.00 | 13.30 ± 0.38 | 99.74% | 0.0558 | 1.1 |
| imc-2048 | 9.66 | 12.51 | 18.77 | 13.65 ± 1.24 | 99.63% | 0.0579 | 2.0 |
| imc-8192 | 8.84 | 12.41 | 20.42 | 13.89 ± 0.71 | 99.53% | 0.0573 | 1.1 |
| imc-32768 | 9.96 | 13.01 | 16.80 | 13.25 ± 0.20 | 99.91% | 0.0517 | 1.0 |
| ppo-8192 | 9.38 | 12.59 | 15.76 | 12.57 ± 0.09 | 99.96% | 0.0495 | 1.1 |
| ablate-8192 | 5.54 | 7.51 | 10.35 | 7.80 ± 0.09 | 99.89% | 0.0490 | 2.4 |
| imcgrad-8192 | 5.55 | 6.10 | 7.23 | 6.29 ± 0.01 | 100.00% | 0.0449 | 2.4 |
| bptt-8192 | 5.58 | 5.88 | 6.85 | 6.10 ± 0.04 | 99.99% | 0.0457 | 2.5 |
| bptt-8192-lag | 6.34 | 6.57 | 7.40 | 6.77 ± 0.03 | 99.99% | 0.0427 | 2.5 |
| plain-8192-aim | 7.79 | 10.50 | 14.81 | 11.03 ± 0.04 | 99.82% | 0.0644 | 2.0 |
| imc-8192-aim | 7.56 | 10.04 | 14.34 | 10.64 ± 0.13 | 99.79% | 0.0631 | 2.0 |

![训练曲线与常规预算对照](release/analysis/comparison.png)

### 如何选用预测误差

- **有物理梯度时**，先看相同预算的 `ablate`、`imcgrad` 和 `bptt`。它们依次屏蔽误差、采用原版一步误差、采用带符号和指数平均的改型。最后一组相对屏蔽组平均下降 1.70 cm。若更看重全程完成，`imcgrad` 在本次主表表现更稳。
- **只用 PPO 时**，相同三组依次为 `plain`、`imc`、`ppo`。在 8192 环境下，原版表示比屏蔽组多了 0.59 cm，有符号改型少了 0.72 cm。额外加入两倍距离惩罚、训练到每种子 8.39 亿步后，原版表示比同预算屏蔽组少了 0.39 cm。原版误差在这一设置下才体现出稳定优势。
- **并行度与时间**，每次常规训练固定为 419,430,400 个控制步。将 `imc` 的环境数从 2048 提到 8192、32768，误差先升后降。32768 相比 8192 在三对中赢了两对。相同步数下增加环境会减少更新次数。BPTT 还可取得模型梯度，训练目标也不同，跨方法结果不能解读成纯算法排名。33 次训练和消融都保留了日志。

### 固定指令延迟

额外在三组普通 BPTT 权重上用标称机体向前模拟队列中的指令，每种延迟和方法各 768 架次。80 ms 时完成率从 97.40% 升至 100%，位置误差从 21.01 降到 10.78 cm。120 ms 时从 25.65% 升至 100%，误差从 224.17 降到 15.90 cm。短延迟则有代价，40 ms 从 6.95 增到 7.70 cm，60 ms 从 8.94 增到 9.84 cm。预测器需要已知延迟、当前电机和控制器状态，每拍都增加计算。下图为未补偿的固定延迟扫描。

[五角星 80 ms 对照](docs/media/star-stress-80ms.mp4) 的红线为同一策略关闭预测后的误差，失败后按终止阈值计。[样例记录](docs/media/star-stress-80ms.json)

![强扰动下固定指令延迟扫描](release/analysis/latency.png)

## 控制回路

![观测、控制、原生物理与学习信号](release/analysis/architecture.png)

## 从空目录复现

面向 Linux，宿主只需能启动容器的 Docker 与 Bash。CPU 可跑测试、评测和离屏录制。正式训练使用 NVIDIA GPU，宿主的驱动和 Docker GPU 运行时需已可用。无需在宿主安装 Git、Python、CUDA 工具包、Isaac、MuJoCo、FFmpeg 或桌面。以下命令在同一终端运行，首次拉镜像和构建时需要网络。

### 1. 拉取并配置

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" -w /work \
  alpine/git@sha256:9715cfe170c5ace9f686bf65e325bca30296b8ad7ba20a910e4db2df17a224d5 \
  clone --depth 1 --single-branch --branch thu-neuralimc https://github.com/superboySB/crazyflow.git thu-neuralimc
cd thu-neuralimc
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
  --cases star-stress --compensate-ms 80 --out outputs/bonus
```
