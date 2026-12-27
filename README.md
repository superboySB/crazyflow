# FlightBench × Crazyflow

**一架 Crazyflie，八条航线。** 用 [THU-UAV FlightBench](https://github.com/thu-uav/FlightBench/tree/af88801836c4a21c3e80f8a3e2182961afcb73a1) 发布的森林、迷宫和多航点场景，比较按参考路线飞行、从教师学习和预先规划轨迹三种做法。飞行由 Crazyflow 原生 `cf21B_500` 机体和姿态控制器以 500 Hz 仿真，MuJoCo 离屏回放。

[下载离线飞行对照页](docs/media/explorer.html) · [Docker 全流程](docs/docker.md) · [方法和评测协议](docs/method.md) · [全部结果](docs/results.md) · [参数辨识](docs/identification.md)

![路线 PPO 在阵风下依次通过 racing-mid 的四个航点](docs/media/route_11-gust-racing-mid.gif)

上图为 `racing-mid` 的首个阵风样本，路线 PPO 在 **7.63 秒**内按顺序通过全部四个航点。同一初态下，[固定 5 m/s](docs/media/fixed5-gust-racing-mid.mp4) 在 4.232 秒触碰障碍。[观看完整成功视频](docs/media/route_11-gust-racing-mid.mp4)。

## 先复现一段飞行

选择 `thu-flightbench` 分支并下载 ZIP，在仓库根目录执行。宿主需要可用的 Docker 和 Bash，CPU 可完成下列步骤。Python、仿真器、渲染库、训练和评测工具随镜像安装。初次构建和下载官方地图需要网络。

```bash
CF_DEVICE=cpu ./dani setup
CF_DEVICE=cpu ./dani maps
./dani test

CF_DEVICE=cpu ./dani evaluate --policies route fixed5 --seeds 11 --out outputs/pair
CF_DEVICE=cpu ./dani play --scores outputs/pair --run route_11 --cases racing-mid --gif
CF_DEVICE=cpu ./dani explore --scores outputs/pair --out outputs/pair.html
```

打开 `outputs/movies/route_11-gust-racing-mid.mp4` 或 `outputs/pair.html`。如果只想对照结果，直接下载本页的离线 HTML，保存为文件后在桌面或手机浏览器打开。可选两种方法、八条航线和四组扰动，拖动共用时间轴或点击速度图，查看过门、点距与失败时间。网页顶部显示第一架次，底部表格汇总全部种子和架次。

## 主要结果

**八条已知航线中，深度残差 PPO 在 3336 架次正式测试中全部逐门完成，阵风条件下平均飞行速度为 6.06 m/s。** 状态残差 PPO 稍快，强扰动下有一次触碰。两者都不读取预先规划的参考路线，但训练时由可读取路线的鲁棒 PPO 提供教师标签。

| 方法 | 阵风逐门 | 强扰动逐门 | 阵风速度 m/s | 阵风加加速度代价 m/s⁵ | 四组合计逐门 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 定速 3 m/s | 99.61% | 97.46% | 2.98 | 7.9 | 1097/1112 |
| 定速 5 m/s | 87.11% | 85.55% | 4.75 | 9.1 | 961/1112 |
| 曲率限速 | 100.00% | 100.00% | 5.00 | 21.4 | 1112/1112 |
| B 样条 + 反馈 | 100.00% | 100.00% | 2.28 | 1.2 | 1112/1112 |
| B 样条 + MPC | 100.00% | 100.00% | 2.26 | 2.8 | 1112/1112 |
| 路线 PPO · 2048 环境 | 98.76% | 93.88% | 5.47 | 27.6 | 3223/3336 |
| 路线 PPO · 8192 环境 | 99.93% | 95.38% | 5.32 | 37.7 | 3264/3336 |
| 路线 + 深度 PPO | 99.67% | 93.75% | 5.54 | 37.7 | 3235/3336 |
| 鲁棒 PPO | 100.00% | 99.87% | 5.55 | 35.2 | 3334/3336 |
| 半数航线 PPO | 75.59% | 76.50% | 5.77 | 36.6 | 2534/3336 |
| 深度 BC | 73.05% | 57.49% | 5.61 | 32.0 | 2219/3336 |
| 深度 DAgger | 100.00% | 99.02% | 5.54 | 34.7 | 3321/3336 |
| **深度残差 PPO** | **100.00%** | **100.00%** | **6.06** | **31.2** | **3336/3336** |
| 状态 BC | 76.17% | 59.57% | 5.57 | 34.7 | 2330/3336 |
| 状态 DAgger | 100.00% | 98.63% | 5.55 | 34.1 | 3315/3336 |
| 状态残差 PPO | 100.00% | 99.93% | 6.11 | 33.1 | 3335/3336 |

- **速度和运动平滑度有取舍。** 曲率限速和两种 B 样条方案也全程成功。B 样条的飞行速度低，单位路径长度上的加加速度平方积分小得多。只凭成功率无法区分这些方案。
- **采集方式影响表现。** 相同训练预算下，路线 PPO 的 8192 环境组比 2048 环境组多完成 41 架次，但平均速度低 0.15 m/s。两组都在强扰动下出现失败。加大训练扰动、加强安全代价的鲁棒 PPO 只剩两次越界。
- **学生需要在自己的轨迹上训练。** 只用教师轨迹做 BC，强扰动成功率不到 60%。加入学生偏离路线后的教师纠正，两组 DAgger 都达到 98% 以上。再以 PPO 修正动作后，两组速度都超过 6 m/s。最终两组只差一架次，不能据此认定增加深度传感器能普遍提高可靠性。

正式测试使用与训练、选权和开发样本分离的随机种子。每个模型有 1112 架次，分别覆盖 8 个标称、80 个起点偏差、512 个阵风和 512 个强扰动样本。各方法使用相同的起点、风向、阵风相位和质量随机量。学习方法各用三个训练种子，固定算法各跑一组。16 种方法共 38 个模型或固定算法，合计 42,256 架次。相同样本用于配对比较，不能当成独立地图样本。

**逐门成功**要求在 25.6 秒内按顺序进入每个 0.4 m 航点球，期间不越界，机体中心与原始三维点云的距离始终至少 0.15 m。每 2 ms 检查一次。另按上游解析器的 **1.5 m 终点**判定计算速度和运动代价。只到终点可能漏过中间航点，两套数据单独保留。

![配对测试和九档风力扫描](docs/media/wind.png)

**风更强时，给定路线的鲁棒 PPO 比深度残差 PPO 更可靠。** 另用 43,776 架次扫描九档风力。起点和质量使用强扰动分布，各档复用同一批起点，将恒定风和阵风幅度同时缩放。风力为强扰动的 2 倍时，鲁棒 PPO、深度残差 PPO、路线 PPO 的逐门成功率分别为 93.49%、89.97%、78.39%。增加到 3 倍时，三者分别降至 83.20%、61.20%、54.43%。这批样本独立于上表，1 倍风的结果也会略有差异。

![运动代价与速度](docs/media/motion.png)

[逐航线和逐种子结果](docs/results.md)还列出误差、配对双赢/双败、失败原因、在线耗时和离线规划开销。原版 `bag_parser.py` 在 64 架次上与本实现的终点判定完全一致。原脚本在 7 架次的共线三点处产生未定义曲率，其他可比指标的最大绝对误差小于 2 × 10⁻¹³。[查看核对记录](release/parity.json)。

## 换一条没训练过的路线

只用 0、1、3、6 号路线训练并选权，**已见四条在阵风中全部完成，留出的四条只完成 51.17%**。下表是正式测试中每条留出路线的失败率，三种子共 192 架次/路线/工况。

| 留出路线 | 阵风失败率 | 强扰动失败率 |
| --- | ---: | ---: |
| forest-high | 0% | 0% |
| maze-mid | 0% | 0% |
| maze-high | 95.83% | 89.06% |
| racing-mid | 99.48% | 98.96% |

问题集中在两个需要连续过门的任务。随后做了一组**独立的事后诊断**。保持训练权重不变，使用另一批样本，分别限制目标速度和关闭横向、垂向偏移。单独改变其中一项都没有解决问题，两项同时使用时，四条留出路线在阵风下从 390/768 提升到 768/768，强扰动下从 420/768 提升到 768/768。

纯手工曲率限速在同两组中也达到 256/256 和 255/256。两项干预已把动作约束得接近这个基线，不能把恢复效果解释为策略独立学会了陌生地图规划。[完整诊断表](docs/method.md#迁移失败后的独立诊断) · [离线并排回放](docs/media/guard.html) · [原策略](docs/media/transfer_11-gust-racing-mid.mp4) · [关闭偏移并限速](docs/media/center_guard_11-gust-racing-mid.mp4)

## 延迟会改变结论

![同一条迷宫路线，左侧高层指令延迟 80 ms，右侧增加一步预测](docs/media/delay.gif)

两边都用同一条 B 样条、同一个 MPC 和 80 ms 的额外命令延迟。左侧在 4.28 秒撞上障碍。右侧用已经发出的命令和标称模型向前预测一个控制周期，13.624 秒完成两门。GIF 以 2.4 倍速播放，底部数字是八条航线合计结果。[原速无补偿](docs/media/mpc-lag80-maze-high.mp4) · [原速加预测](docs/media/mpc-lag80pred-maze-high.mp4)

| 方法 | 无额外延迟 | 80 ms 延迟 | 80 ms 延迟和预测 |
| --- | ---: | ---: | ---: |
| B 样条 + 线性时变 MPC | 100% | 0.39% | 100% |
| 曲率限速 | 100% | 100% | 100% |
| 路线 PPO | 99.74% | 83.46% | 99.35% |
| 鲁棒 PPO | 100% | 87.50% | 100% |
| 深度 DAgger | 100% | 67.32% | 98.18% |

该表采用另一批阵风样本，每模型每工况 256 架次。预测器可用当前电机转速和控制器历史，假定延迟已知，不读取真实风、质量偏差或未来深度。补偿还需额外的模型积分。[查看阻力、惯量与混合偏差测试](docs/shift.md)。

## 多场景视频

这些视频均使用每组的第一架次，学习方法取训练种子 11。黄色圆环标记航点，右上角显示点云投影和实际轨迹。背景障碍用点云柱体和盒体近似，计分直接查询三维原始点集。全部录像为仿真回放。

| 航线 | 路线 PPO · 阵风 | 鲁棒 PPO · 强扰动 | 其他方法 |
| --- | --- | --- | --- |
| forest-low | [穿越稀疏林](docs/media/route_11-gust-forest-low.mp4) | | |
| forest-mid | [斜穿林区](docs/media/route_11-gust-forest-mid.mp4) | | |
| forest-high | [密林绕障](docs/media/route_11-gust-forest-high.mp4) | [强扰动](docs/media/robust_11-storm-forest-high.mp4) | |
| maze-low | [单目标通道](docs/media/route_11-gust-maze-low.mp4) | | |
| maze-mid | [复杂通道](docs/media/route_11-gust-maze-mid.mp4) | | |
| maze-high | [双航点转向](docs/media/route_11-gust-maze-high.mp4) | [强扰动](docs/media/robust_11-storm-maze-high.mp4) | [B 样条 + MPC](docs/media/mpc-gust-maze-high.mp4) |
| racing-low | [双门爬升](docs/media/route_11-gust-racing-low.mp4) | | |
| racing-mid | [四门越墙](docs/media/route_11-gust-racing-mid.mp4) | [强扰动](docs/media/robust_11-storm-racing-mid.mp4) | [深度 DAgger](docs/media/vision_11-gust-racing-mid.mp4) · [深度残差 PPO](docs/media/vision_rl_11-storm-racing-mid.mp4) |

## 结构与复现范围

![地图、训练、控制器与物理层](docs/media/architecture.png)

- **给定路线**。从上游拓扑生成平滑参考。比较定速、曲率限速、路线 PPO、增加深度的 PPO 和训练时加强安全代价与扰动的鲁棒 PPO。留出实验只用四条路线训练与验证，其余四条在测试时才提供给策略。
- **不提供路线**。鲁棒 PPO 教师给学生标注指令。先做行为克隆，再用 DAgger 补充学生实际飞到的状态。学生可用完整状态估计、当前航点、终点和可选的 45 条深度射线。最后冻结学生，另训 PPO 修正加速度与航向。学生知道绝对坐标，并见过八条训练航线，其结果无法证明陌生地图自主避障。
- **离线规划**。重建 [Fast-Planner 的 B 样条代价](https://github.com/thu-uav/benchmark_fast-planner/tree/6bcb4852131d93a35619a19ecb77c7a64d063e14)，比较反馈跟踪和参考 [bench_mpc](https://github.com/thu-uav/bench_mpc/tree/d09e8a9df17df5c30d50c998beb7392b39cc05b6) 的线性时变 MPC。两者都使用完整地图，离线规划耗时另列。

上游任务、地图、顺序航点和主要指标都保留。这里重新实现了适配 Crazyflie 的控制算法，未移植整套 ROS 在线规划、原版 CTBR 控制、密集视觉或 Unity 碰撞系统。[协议对照](docs/method.md)列出八条路线坐标、TO/VO/AOL 难度、奖励与碰撞差异。不同机体和传感器的成绩不能直接与论文排行榜对比。

## 长训、选权和并行规模

![训练与验证曲线](docs/media/training.png)

训练种子为 11、29、47。PPO 每种子用 1200 次更新、每次 262,144 个决策。主组同时推进 8192 架 × 32 步，低并行组同时推进 2048 架，在相同策略下连续收集四个 32 步片段。两组 GAE 窗长、样本量和优化次数一致，时间相关性不同。学生每种子用 4096 环境 × 32 步 × 500 轮。残差 PPO 在学生完成后单独训练，算总成本时还需计入教师和学生阶段。

全部训练含七组 PPO 和两组 BC → DAgger，每组各跑三个训练种子，共收集 **6,999,244,800 次控制决策**。每次决策包含 40 步动力学积分。BC 的数据已计入学生训练，重复使用的教师权重不重复计算训练量。

验证集固定 512 架次，选取 `30 × 逐门成功率 + 平均有效进度速度` 最高的检查点。BC 另在最初 100 次迭代内选权。验证碰撞采样为 50 Hz，正式测试按 500 Hz 复查原始点云。图中实线是三种子均值，阴影是极值范围。留出组的验证航线和其余组不同。

我们重新加载了 27 份最佳权重和 6 份 BC 权重。[训练卡复测](release/recheck-gpu.json)的成功架次和验证分数与选权记录完全一致。[CPU 复测](release/recheck-cpu.json)中，27 份最佳权重的成功架次数都一致，分数最大绝对差为 0.000672。6 份 BC 权重中有 4 份的成功架次数发生变化，最大差异是深度 BC 种子 29 从 352/512 变为 345/512。正式测试和图表采用同一 CPU 的配对成绩，跨设备重新计算时应保留这项数值差异。

![并行吞吐与相同预算的训练耗时](docs/media/scale.png)

在单张 NVIDIA RTX PRO 5000 72GB Blackwell 上，8192 环境组每种子累计训练更新时间的中位数为 **91.47 秒**，2048 环境组为 **314.13 秒**，前者完成相同样本量约快 3.43 倍。这个时间含当次即时编译，不含验证和容器启动。完整流程还要依次训练教师、学生和残差策略。

另一组[吞吐微基准](release/scale.json)从 128 扩到 32,768 个并行世界，每组预热三次，再同步计时 20 次 PPO 完整更新。每秒决策数从约 8.5 万增到 727 万，包含飞行动力学与 4 轮优化。这项测试随并行度一起增大每次更新的批量，不能据此推出训练效果更好。

### 用发布权重完整复测

```bash
# CPU 运行正式评测、风力扫描、机体偏差、网页和报告
./dani compare
./dani gallery

# 查看已发布权重的训练记录
./dani tensorboard
```

### 单卡重新训练全部方法

```bash
# 仅在目标卡空闲且显存充足时使用，下例选宿主第 0 卡
CF_DEVICE=gpu CF_GPUS=device=0 ./dani setup
CF_DEVICE=gpu CF_GPUS=device=0 ./dani train-all outputs/runs
./dani compare outputs/runs outputs/retrained
./dani gallery outputs/retrained/test outputs/retrained/movies
./dani tensorboard outputs/runs
```

可直接检查[鲁棒 PPO 种子 11 的权重](release/robust/11/best.npz)、[验证选择](release/robust/11/selection.json)与 [TensorBoard 原始事件](release/robust/11/tensorboard/)。默认 TensorBoard 仅监听 [127.0.0.1:6006](http://127.0.0.1:6006)。[Docker 手册](docs/docker.md)包含地图校验、离线包、阶段命令、指标复核、查看失败样本和小规模 CPU 验证。

## 文件索引

| 位置 | 用途 |
| --- | --- |
| [flightbench](flightbench/) | 转换地图、物理步进、训练、评测和回放工具 |
| [release](release/) | 各方法的最佳推理权重、完整配置、选权记录和 TensorBoard 事件 |
| [逐架次结果](release/test/) · [风力扫描](release/stress/) · [延迟及参数偏差](release/shifts/) | 配对统计和可重新汇总的压缩数组 |
| [机体与控制器参数](config/README.md) | 质量、惯量、电机、阻力、混控及姿态控制器配置 |
| [Crazyflie 参数辨识教程](docs/identification.md) | 硬件测量、日志格式、独立验证、合成示例和导出后的训练用法 |

全部结果来自仿真。默认物理表与已辨识的实体机参数应分开验证，视频中的成功率不能直接推断为实机安全性。

## 参考工作

Shu-Ang Yu、Chao Yu、Feng Gao、Yi Wu 与 Yu Wang 的 [FlightBench 论文](https://arxiv.org/abs/2406.05687)给出了任务和指标背景。若在研究中使用这些场景，请按[原项目建议](https://github.com/thu-uav/FlightBench/blob/af88801836c4a21c3e80f8a3e2182961afcb73a1/docs/README.md#citation)引用。Crazyflow 原许可见 [LICENSE](LICENSE)。外部场景与可选指标核对脚本通过用户运行命令从上游取得，参考仓库和版本见[复现边界](docs/method.md#复现边界)。
