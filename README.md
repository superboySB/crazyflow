# 三架 Crazyflie 围捕一个会躲避的目标

[多智能体对比](#多智能体对比) · [Docker 复飞](#复飞) · [辨识教程](docs/identification.md)

**BPTT 速度内环加 ES 引导，在四个标准场景全部捕获。** 给初始位置、姿态、机体质量、推力、电机响应和风同时加扰动，在独立种子下复飞 512 个强扰动回合，全部满足捕获条件，且三机在完整 8 秒内都没有触发碰撞或越界判据。改用随机网格重新摆柱后，494/512 捕获，其中 428/512 全程无违规。[查看所有评测数据](release/scores.json)

![强扰动下四场仿真轨迹的 MuJoCo 同步回放](docs/media/stress-0.gif)

红球是逃逸目标，三种颜色的机尾轨迹对应右栏三架飞机。每段视频为 8 秒原速回放，取固定种子 914521 的第 0 组，首捕后继续飞完。视频中的 `CAPTURED` 记录本回合已经捕获过，`IN RANGE` 仅在当前满足判据时亮起。距离条只显示无遮挡的无人机，`Violations` 统计出现违规的任务步数。

| 模拟飞行视频 · 1280×720 | 该视频首捕 | 强扰动全程无违规捕获 | 强扰动平均首捕 |
|---|---:|---:|---:|
| [柱墙 · wall](docs/media/stress-wall-0.mp4) | 2.19 s | 128/128 | 2.09 s |
| [窄缝 · narrow_gap](docs/media/stress-narrow_gap-0.mp4) | 2.39 s | 128/128 | 2.31 s |
| [固定散柱 · random](docs/media/stress-random-0.mp4) | 2.49 s | 128/128 | 2.53 s |
| [双排通道 · passage](docs/media/stress-passage-0.mp4) | 2.27 s | 128/128 | 2.37 s |

[另看随机网格超时案例](docs/media/grid-wall-17.mp4)。这次从 `wall` 的三机位置出发，柱子重新抽样。8 秒内最近距离约 1.00 m，全程无违规，依旧没捕获。GitHub 若未内嵌播放 MP4，可点文件页的下载按钮。

## 多智能体对比

**640 轮追逃长训。** 这次比较原生 MAPPO、直接通过 Crazyflow 机体动力学反传的 BPTT、SuperMimic 风格的在线模型 BPTT，以及复用冻结单机模型的 [MA-BPTT](https://mabptt.github.io/)。五个配对训练种子沿用同一套速度内环、观测、动作和团队奖励，均未加载上文 ES 引导权重。每种子每种方法用 13,107,200 次联合决策做训练采样或想象。单列模型采集、短窗反传、物理重算与用时，并在不同预算上限下重新选模复飞。

**完整预算下，MAPPO 平均全程无违规捕获率最高。** 直接物理 BPTT 和 MA-BPTT 与它相差不到 0.6 个百分点，配对种子的差异更大。在线模型 BPTT 捕获率最高，但把捕获前后的违规也计入后，它在五个种子上都落后于 MAPPO 和 MA-BPTT。

| 每种子独立复飞 768 局 | 全程无违规捕获，均值 ± 样本标准差 | 捕获率 | 平均首捕 | 平均耗时 |
|---|---:|---:|---:|---:|
| MAPPO | 69.06 ± 2.53% | 91.72% | 3.57 s | 112.35 s |
| 直接物理 BPTT | 68.67 ± 2.19% | 91.12% | 3.80 s | 195.27 s |
| 在线模型 BPTT | 66.09 ± 1.39% | 91.95% | 3.66 s | 121.02 s |
| MA-BPTT | 68.49 ± 1.18% | 88.28% | 3.66 s | 54.69 s |

每种子耗时包含采样、训练、验证和冻结模型成本，排除策略预编译。按共同时间上限约 55 秒重新选模后，MAPPO 与 MA-BPTT 的全程无违规捕获率分别为 69.09% 和 68.49%。MA-BPTT 在随机网格为 51.80%，高于 MAPPO 的 48.36%，在强扰动组则低 6.25 个百分点。在冻结模型上只增加末端价值，捕获率从 88.28% 增至 93.05%，全程无违规捕获率从 68.49% 降至 67.86%。五个训练种子和一种三机任务不足以确定普遍排名。

![四个策略在相同旋转场景里的同步对照](docs/media/extended/rotated-passage.gif)

[实验方法与 Docker 复现](docs/extended.md) · [同一冻结模型的末端价值消融](docs/extended.md#frozen-value) · [离线交互式逐局对照](docs/media/extended/explorer.html) · [完整权重与 TensorBoard](release/extended) · [配对评测数据](release/extended/results.json)

| 强扰动 | 随机旋转 | 随机网格 | 混合压力测试 |
|---|---|---|---|
| [柱墙](docs/media/extended/stress-wall.mp4) | [双排通道](docs/media/extended/rotated-passage.mp4) | [散柱初态](docs/media/extended/grid-random.mp4) | [窄缝初态](docs/media/extended/mixed-narrow_gap.mp4) |

视频使用第一个训练种子 73 的验证最优策略，每个面板的红球对本组机群独立反应。图中 Online BPTT 指 SuperMimic 风格的方法。下载交互页后可直接在浏览器离线打开，切换预算、种子和测试组，再点击同一局核对首捕与违规次数。

![独立测试和按预算选模的表现](docs/media/extended/outcomes.png)

完成下方 Docker 配置后，在仓库根目录运行即可重建报告。输出目录为 `outputs/extended-report`。

```bash
CF_DEVICE=cpu ./dani long evaluate --root release/extended
CF_DEVICE=cpu ./dani long evaluate-value --root release/extended
CF_DEVICE=cpu ./dani long diagnostics --root release/extended
CF_DEVICE=cpu ./dani long curves --root release/extended
CF_DEVICE=cpu ./dani long video --root release/extended
```

### 保留的 320 轮实验

[原实验与复现命令](docs/marl.md)保留了 320 轮 MAPPO、截断窗口 1 秒与 8 秒的 MA-BPTT，以及用于分析模型影响的 MAPPO-WM 消融。MAPPO-WM 不进入上面的四方法长训排名。[权重与事件文件](release/marl) · [首次对照视频](docs/media/marl/stress-wall.mp4)

<a id="复飞"></a>

## 1　配置 Docker 并复飞

在空目录运行下面的 Docker 命令下载分支。已检出代码时直接进入仓库根目录，跳到下一段。

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" -w /work alpine/git@sha256:9715cfe170c5ace9f686bf65e325bca30296b8ad7ba20a910e4db2df17a224d5 \
  clone --depth 1 --single-branch --branch dani-pursuit https://github.com/superboySB/crazyflow.git dani-pursuit
cd dani-pursuit
```

以下命令使用 Linux x86-64 的 Bash 和 Docker。无需在宿主机安装 Git、Python、JAX、CUDA 工具包、MuJoCo、FFmpeg、TensorBoard 或 Isaac Sim。首次构建需联网。CPU 可以完成所有步骤，发布版评测和视频均在 CPU 容器中生成。如果改用 [ZIP 下载](https://github.com/superboySB/crazyflow/archive/refs/heads/dani-pursuit.zip)，解压后若无执行权限，先运行 `chmod +x dani scripts/*.sh`。

```bash
CF_DEVICE=cpu ./dani setup
./dani test
CF_DEVICE=cpu ./dani evaluate
CF_DEVICE=cpu ./dani video
```

- `setup` 构建[镜像](.devcontainer/Dockerfile)，检查 JAX 计算、MuJoCo 和机体表。代码和发布包只读挂载，运行结果写入 `outputs/`。
- `test` 会实际执行三机闭环，与 Crazyflow 原生 `Sim.step` 对照，核对上游任务固定样本、辨识流程和发布权重是否对应 TensorBoard 最优验证点。
- `evaluate` 使用[发布权重](release/guidance/best.npz)，生成 `outputs/evaluate/scores.json`。默认每个随机组 4×128 个回合。用 `--per-scene 4` 可以先做小批量检查。
- `video` 重新运行策略，输出 `outputs/video/` 下的四段强扰动视频和四格 GIF。无需 X11。指定 `--scene passage --suite nominal` 只录一段。复现上面的失败例用 `CF_DEVICE=cpu ./dani video --suite grid --scene wall --index 17`。

要检查上游公式，可额外执行 `./dani reference`。独立的 CPU 容器下载固定版本的源码并运行原始 PyTorch 运算，校验后生成对照数据。常规发版测试自带这些数据，不依赖 Torch。[1,024 个状态的函数对照](docs/parity.md)中，3,072 个遮挡标记以及所有捕获、碰撞标记均一致。

## 2　理解策略与动力学

任务来自 [THU-UAV 的 Multi-UAV Pursuit-Evasion](https://github.com/thu-uav/Multi-UAV-pursuit-evasion/tree/c1041e822e3e0fafbaad687de4e5093db0742e0b)。本分支复现其三机追捕、柱体遮挡、目标反应与四种布局，沿用 [dani](https://github.com/superboySB/crazyflow/tree/dani) 的 43.4 g `cf21B_500`、完整旋翼动力学、Mellinger 姿态控制和辨识流程。下图所示的主策略从零训练，使用 BPTT 和进化策略搜索。独立对比实验另行实现了 JAX MAPPO、直接物理 BPTT、在线模型 BPTT 与 MA-BPTT，未移植上游预测网络、Isaac 环境和实机部署。

```mermaid
flowchart TB
  world["三机状态 · 活动柱体 · 逃逸目标"] --> rules["100 Hz 遮挡检测、逃逸受力与捕获计分"]
  rules --> obs["局部观测 · 最近三柱 · 全队最后可见目标"]
  obs --> plan["50 Hz 双翼搜索、拦截与避碰 · 26 个学习参数"]
  plan -->|三维参考速度| net["共享 MLP · 13 → 48 → 48 → 3"]
  net -->|滚转、俯仰、总推力| ctrl["500 Hz 姿态环和电机分配"]
  ctrl -->|四路目标 RPM| physics["Crazyflow cf21B_500 · 刚体和转子"]
  physics --> world
  physics -.速度误差 BPTT.-> net
  rules -.整回合回报 ES.-> plan
  physics -->|实际位置和四元数| movie["MuJoCo 离屏回放"]
```

任意一机与目标的三维中心距**严格小于 0.30 m 且该机视线无遮挡**，团队即捕获。追击机限速 1 m/s。上游代码沿单目标维度归一化逃逸力，目标单轴速度可达 1.3 m/s，合速可达约 2.25 m/s。下表另测了沿三维向量归一化的版本。

控制依赖理想定位、队友状态共享及最近三根柱子的相对位置。目标对全队不可见时，规划只用最后已知位置或初始搜索点。碰撞按几何阈值计分，没有重建 PhysX 碰撞反弹或实机传感器。MuJoCo 根据 Crazyflow 的轨迹渲染机体网格，评测积分由 Crazyflow 完成。[详细计算、训练目标和实现边界](docs/method.md)

## 3　参数辨识与换机体

默认可以跳过此步。机体、控制器和学习参数分别保存在 [vehicle.toml](config/vehicle.toml)、[controller.toml](config/controller.toml)、[training.yaml](config/training.yaml)。先用合成日志验证软件链路。

```bash
./dani identify check
./dani identify drag-check
./dani identify init
```

按[辨识教程](docs/identification.md)在 `outputs/measurements/` 填入最终装机质量、惯量、机械 RPM 和 IMU 等真实测量，保留独立飞行验证集。仅在确认数据且所选片段外力和气动阻力可忽略时，执行以下命令。没有实际日志时不要用合成数据代替测量。

```bash
./dani identify flight --negligible-drag
./dani train --model-params outputs/measurements/physical.toml --output outputs/measured
```

若还有目标与实测转速瞬态，使用 `identify rotor --negligible-drag` 联合拟合。控制器增益和电机分配须独立核实，可额外传 `--controller-params outputs/measurements/controller.toml`。闭环阻力示例使用简化模型，不能替换第一性原理表。参阅[配置对照](config/README.md)与[辨识背景 PDF](docs/Crazyflie与Crazyflow_BPTT关键问题与辨识方案.pdf)。

## 4　从零训练并回放自己的策略

已有 NVIDIA 驱动和 Container Toolkit 的 Docker 主机可运行下列 GPU 训练命令。只用 CPU 时将前两行中的 `gpu` 换成 `cpu`，完整预算耗时会更长。首次可选用 `CF_DEVICE=cpu ./dani train --smoke`，它在 `outputs/smoke` 里对两个阶段各做两次更新，仅检查链路。

```bash
CF_DEVICE=gpu ./dani setup
CF_DEVICE=gpu CF_GPUS=device=0 ./dani train --output outputs/run1
CF_DEVICE=cpu ./dani evaluate --checkpoint outputs/run1/guidance/best.npz --output outputs/run1/eval
CF_DEVICE=cpu ./dani video --checkpoint outputs/run1/guidance/best.npz --output outputs/run1/video
./dani curves --run outputs/run1 --output outputs/run1/training.png
./dani tensorboard outputs/run1
```

最后一条在本机 [6006 端口](http://127.0.0.1:6006) 打开 TensorBoard 服务，按 Ctrl+C 停止。查看随仓库发布的日志可直接运行 `./dani tensorboard`。训练目录不会被自动覆盖，再次训练换用新目录。若只已完成第一段、尚未创建第二段目录，可用 `./dani train --guidance-only --output outputs/run1` 从第一段最佳权重开始第二段。

| 训练阶段 | 完整预算 | 验证选优 | 可下载记录 |
|---|---|---|---|
| 共享速度策略 BPTT | 2,000 次 × 512 环境，每段 40 次策略与 400 次物理步 | 第 2,000 次，`val_loss` 最低 0.35008 | [网络](release/tracking/best.npz) · [配置](release/tracking/config.json) · [TensorBoard](release/tracking/tensorboard) |
| 团队引导策略 ES | 400 代 × 64 对策略 × 4 个初态，共 204,800 个完整三机回合 | 第 360 代，`val/score` 最高 3.47153 | [完整策略](release/guidance/best.npz) · [配置](release/guidance/config.json) · [TensorBoard](release/guidance/tensorboard) |

![从原始 TensorBoard 标量生成的训练与验证曲线](docs/media/training.png)

两段权重都冻结了机体与控制器表。新训练的随机归约、GPU 架构和编译器可能改变最优代数。要核对发布值，请使用发布权重、默认种子和 CPU 评测。选择分与回合任务奖励含义不同，见[验证公式](docs/method.md)。

## 5　阅读评测结果

首捕时间在超时时按 8 秒计入平均。全程无违规捕获要求已经捕获，且全部 800 个采样点都没有触发机间距离、柱体、圆周、顶界和额外地面判据。四种标准布局参与过策略调参。下表记录新种子下的复飞结果，没有把名义起点重复计作独立样本。

| 组别 | 捕获 | 全程无违规捕获 | 平均首捕 | 捕获条件成立时间占比 |
|---|---:|---:|---:|---:|
| 名义四场 `nominal` | 4/4 | 4/4 | 2.32 s | 19.72% |
| 常规扰动 `jitter` | 512/512 | 512/512 | 2.28 s | 14.78% |
| 强扰动 `stress` | 512/512 | 512/512 | 2.33 s | 13.23% |
| 整场随机旋转及常规扰动 `rotated` | 512/512 | 512/512 | 2.33 s | 13.51% |
| 随机抽样柱阵 `grid` | 494/512 | 428/512 | 2.86 s | 17.13% |
| 目标按向量归一化及常规扰动 `vector` | 512/512 | 512/512 | 2.46 s | 8.05% |
| 保留速度网络，26 个引导参数恢复初值，复用强扰动样本 | 410/512 | 392/512 | 4.23 s | 3.14% |

常规扰动独立均匀采样。各机及目标初始平面位置每轴 ±1.5 cm、高度 ±3.5 cm，飞机滚转俯仰 ±0.035 rad、偏航 ±0.08 rad，质量和推力系数分别 ±3%，旋翼响应 ±8%，恒定外力等效加速度各轴 ±0.15 m/s²。强扰动把这些范围乘 1.75。训练第二段使用 1.20 倍，验证使用 1.35 倍。

**随机网格是主要弱点。** 固定散柱 `random` 沿用上游预设图，`grid` 则从 0.2 m 网格重新抽取 4–6 根柱子。上游抽样只排除取整后的占用格，仍可能让柱子距起点不足 0.17 m。本次 512 回合中有 46 回合重置时即违反柱距，全部保留在分母内。只看起点已满足柱距的 466 回合，450 回合捕获，428 回合全程无违规捕获。以上为仿真记录，不能外推为实机通过率。
