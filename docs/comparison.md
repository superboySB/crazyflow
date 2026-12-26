# RGB、深度 YOPO 与 ToF 的配对仿真

[结果、视频和启动命令](../README.md#同场评测) · [统一闭环与评分](../rgb_yopo/compare.py) · [离线汇总](../rgb_yopo/scorecard.py) · [同步录像](../rgb_yopo/reel.py)

## 数据是怎样分开的

[训练器](../rgb_yopo/train.py)只从[在线随机盒采样器](../rgb_yopo/data.py)学习。以下各组不提供优化用图像、航迹或标签。初始结果发现问题后，可以修改算法，因此后续轮次专门保留不同的场景类别。三组的地图摘要、数量和直线可通性有[回归测试](../tests/test_rgb_compare.py)。

| 组别 | 场景结构 | 固定种子起点 | 用途 |
| --- | --- | ---: | --- |
| [dev](../assets/rgb_yopo/development/episodes.csv) | 隔板、窄方桩、叠箱、侧向挡板 | 610000 | 4 × 32。看错误、选第一轮配方和 YOPO 尺度 |
| [test](../assets/rgb_yopo/compare/episodes.csv) | 短程为售货亭、门洞、展品、竹林、车厢、吊架。长程为货场、交错隔墙、遗迹、防风林、吊管、水渠 | 920000 | 12 × 32。首轮冻结后比较 20 组，发现灰色无纹理失效 |
| [confirm](../assets/rgb_yopo/confirm/episodes.csv) | 看台、缆车、转闸、琴房、移动书架、中庭悬廊、船坞、采石场 | 1270000 | 8 × 32。第二轮单独比较 17 组，包含三版 RGB 在四种外观下的记录 |

[第一套生成器](../rgb_yopo/routes.py)和[确认集生成器](../rgb_yopo/confirmation.py)各用一套布置规则。每类第 `j` 条路线的种子为表中起点加 `1000 × 类别序号 + j`，都从 0 起算。偶数直通，奇数受阻。目标与起点等高，起始高度约 0.95–1.70 m。改变起终点偏移、地图朝向、室内外边界、物体长宽高和材质。确认集用额外随机流赋色。没有按模型成败删除路线，或先看哪条能飞过再录制。

每张地图都检查一条等高折线路径。把所有实体的三条半轴各扩大 12.5 cm 后，用线段与包围盒求交确认整条路径无接触，包含半径 10 cm 的球形机体和至少 2.5 cm 余量。直通路线另核对扩大 10 cm 后的直线。受阻路线要求中心直线在进入目标球之前就穿过原始实体。上述路径只是几何可行性证明，不能保证给定控制器和时限可达。传给闭环的是起点、目标和用于测距、成像与接触检查的实体，策略没有绕行指示。所有地图都可等高绕开，定高策略也有解，飞行器可利用垂直空间另找路线。

## 比较边界

- **原始输入各自保留。** 所有方法知道同一目标，使用同一世界的无噪声仿真运动信息。各自的观测编码、测距量程和视场不同。RGB 网络只接收相机、相对运动和规划状态。ToF 和深度 YOPO 通过[共同射线求交](../rgb_yopo/ranging.py)测距，均不读取碰撞标签或可行路径。
- **统一物理与计分。** `cf21B_500` 从稳定悬停、机头朝向终点开始。相同推力效率，无风，控制经 [Crazyflow 旋翼模型](../crazyflow/physics.py)产生实际位移。以首个接触或到达的物理步为终点，事件同拍则接触优先。批量控制器可以在设备上多积分，但计分、轨迹、录像和哈希全部截断在首个事件。短程限时 3,750 步，长程 7,500 步。未到达的航次不因离目标很近而得分。
- **不同训练成本和控制接口。** 比较冻结模型跨任务迁移。未给各分支统一训练预算，不能据此分离硬件、策略结构、传感器或者训练量的贡献。旧任务的训练地图、机体包络和判定条件各异。没有搬用旧成功率，也没有用本任务结论代替原始分支结论。
- **场景边界。** 全部主要对照采用程序生成的刚性静态场景。`splat` 是按实体表面生成高斯并投影渲染，保留原有实体碰撞。这里没有使用 45 个 ScaleNav 原始房间，未覆盖运动障碍、真实里程计误差、机载算力或实机风险。另见[实景 PLY 手册](rgb_splat.md)。

| 命令组名 | 视觉、控制和来源 |
| --- | --- |
| `rgb`、`robust`、`material` | 80 × 48 双帧，10 Hz 规划。依次为初始权重、光照增强、材质增强。`rgb15` 与 `robust15` 把名义速度从 3 降至 1.5 m/s |
| `shade`、`matte`、`splat` | 初始权重。分别增加冷色光带、同时去网格与色彩、改用 8,192 个高斯槽位。给名称加 `robust_` 或 `material_` 可保留外观并换权重 |
| `teacher` | 本分支三阶段模型的第一阶段深度专家，单帧 80 × 48 |
| `yopo5`、`epoch50_5` | [dani-yopo 的两阶段模型和第 50 轮模型](depth_yopo.md)。160 × 90 深度输入，15 选 1。空间尺度 0.5，最大基元长 5 m，名义速度 3 m/s。`yopo5_15` 把两阶段模型改为 1.5 m/s |
| `yopo`、`epoch50` | 同两份深度网络，原始 10 m 基元，名义速度 3 m/s。`yopo15` 是开发集额外测过的两阶段原长 1.5 m/s 版本 |
| `ppo` | [CrazyRL ToF](ppo_tof.md)，前向 8 × 8 加四条辅助射线和 10 帧历史，15 Hz 动作，保留 4 物理步延迟 |
| `scale`、`jepa`、`bc` | [四向 8 × 8 ToF](scale_tof.md)，4 Hz 动作。依次是 ScaleNav 与 Aer-JEPA 共用的部署策略、配对 JEPA、配对 BC。后两项共用训练与校准预算 |

## 重训

先按[容器配置](../README.md#1-从容器开始)创建 GPU 镜像。两次训练都从仓库中同一对专家与迁移权重出发。`--expert` 跳过阶段 I，`--init-rgb` 从已有迁移权重开始阶段 II，阶段 III 接回深度专家的规划头。训练时生成新样本，以下命令不需要评测地图、深度 YOPO 权重或 PLY。

```bash
GPU=0 ./rgb-yopo train --expert assets/rgb_yopo/model/expert.npz \
  --init-rgb assets/rgb_yopo/model/transfer.npz --robust \
  --lr 0.00035 --steps 12000 6400 4000 --batch 96 --splats 12 --seed 1729 \
  --out outputs/paired/refit

GPU=0 ./rgb-yopo train --expert assets/rgb_yopo/model/expert.npz \
  --init-rgb assets/rgb_yopo/model/transfer.npz --robust --materials \
  --lr 0.0005 --steps 12000 9600 4000 --batch 96 --splats 12 --seed 3941 \
  --out outputs/paired/material

./rgb-yopo tensorboard --logdir outputs/paired
```

- `--robust` 将每幅场景的近场物体数在 3–17 之间随机化，另有 24% 的规划样本用 0.45–2.30 m 的近目标，方位覆盖约 ±72°。一对图共用曝光、白平衡和三维光照场。约 24% 的图对保留原有的轻微曝光增强。扰动只作用于像素，深度教师与避障代价仍查询真实几何。
- `--materials` 使约 45% 的射线图对完全切换到灰色光滑材质，20% 在原外观和灰色间混合，35% 保留原外观。高斯图对仍用原先的高斯材质。确认集的灰色渲染类型在第二轮已经见过，独立的是地图、路线和物体布置。两轮的训练步数、种子和学习率也不同，不能单独估计材质开关的因果效应。
- 两个版本分别再做 10,400 和 13,600 次参数更新。TensorBoard 的横坐标给跳过的阶段 I 留出 12,000 步，便于分阶段查看，并非实际新增的更新次数。两版都保留最后一次更新的部署模型，包含 169,094 个参数。只保留用于复现结论的权重和事件。[光照配置与曲线](../assets/rgb_yopo/robust/) · [材质配置与曲线](../assets/rgb_yopo/material/)

第一轮另试过将阶段 III 用于训练终点和入围分类的引导代价加倍。推理沿用固定排序。开发集按常规、冷色阴影、3DGS 各 128 条，比较到达数并同时检查碰撞。普通引导共到达 342 次，双倍引导 329 次，碰撞分别为 9 次和 2 次。最后保留到达较多的普通引导版本。双倍引导的 3DGS 碰撞更少，代价是常规和阴影下更多超时。[开发汇总](../assets/rgb_yopo/development/summary.csv)

```bash
# 复飞刚训练的模型，按覆盖的实际文件记录权重摘要
GPU=0 ./rgb-yopo compare --split dev --cases rgb shade splat \
  --model outputs/paired/refit/policy.npz --out outputs/dev-first

# 若要复算开发集的 progress 行，复用第一轮新生成的阶段 II 参数
GPU=0 ./rgb-yopo train --expert assets/rgb_yopo/model/expert.npz \
  --transfer outputs/paired/refit/transfer.npz --robust --adapt-progress 2 \
  --lr 0.00035 --steps 12000 6400 4000 --batch 96 --splats 12 --seed 1729 \
  --out outputs/paired/progress
GPU=0 ./rgb-yopo compare --split dev --cases rgb shade splat \
  --model outputs/paired/progress/policy.npz --out outputs/dev-progress

# 第二轮另起一套地图，复核重训权重
GPU=0 ./rgb-yopo compare --split confirm --cases material material_shade material_matte material_splat \
  --model outputs/paired/material/policy.npz --out outputs/my-confirm
./rgb-yopo scorecard outputs/my-confirm/episodes.csv --split confirm --out outputs/my-confirm
```

## 怎样复核数据

按[主文档](../README.md#复核同场对照)从随附权重重飞，`--out` 使用空闲路径。默认在固定 GPU 推理精度下每次并行 16 架。`protocol.json` 给出物理参数表和实际使用模型的 SHA-256、设备、精度和时限，`episodes.csv` 给出每场结果。`layout` 是起点、终点、实体几何和颜色的小端 float32 摘要，`trace` 是首次终止前含终止步的 17 维状态序列摘要，不含悬停初态。统计程序校验策略间地图一致、顺序完整、结局和效率自洽。每类保留头两条 NPZ 供回放。其余轨迹可按上述参数重新生成后在本地修改保存条件。

`success_eff` 只平均到达的航次，`weighted_eff` 将失败记零，后者等于前者乘以成功率。`success_seconds` 和 `success_length_m` 只统计成功航次。`clearance_m` 是包含首个终止步的实际物理步最小净空，已减机体半径。`paired.csv` 中每行按左减右，`only_left` 和 `only_right` 统计单边成功，`common_eff_pp` 只比较两边均到达的路线。其余差和区间单位均为百分点。

按路线配对后，先在每个场景类别内求均值，再在短程和长程两个层内各自有放回抽取相同数量的类别，保留整类的所有配对路线。固定种子 7849，重复 10,000 次，取 2.5% 与 97.5% 分位数。区间描述固定训练权重跨类别的变动。只有 12 或 8 个场景类别，区间比较粗，未对多组比较作校正，也没有估计换训练种子带来的方差。

第一轮相对初始模型的常规到达率提高 3.39 个百分点，95% 区间 [0.00, 7.30]。冷色阴影提高 64.06 个百分点，区间 [46.09, 81.51]。确认集灰色表面第二轮对第一轮提高 48.83 个百分点，区间 [32.03, 67.97]。确认集常规光照下只提高 1.56 个百分点，区间 [−1.17, 3.91]。光照和材质试验揭示了外观敏感性。更换地图仍有效和完全消除过拟合是不同强度的结论，当前结果只支持特定条件下的泛化。

## 本次复核范围

在 RTX 4070 Ti SUPER 上，以待提交的文件副本和相同权重重新运行下列八组，第一轮 1,536 场、确认集 1,024 场。逐组 CSV 与第一次运行逐字节一致，含地图、时间、路程及完整物理轨迹的摘要。录像按地图与轨迹摘要重新验证了每一章，主测试 MP4 1,568 帧，确认集 MP4 1,212 帧，均为 20 fps。其他组有完整首轮记录及表格复算，未逐一做二次全量积分。

```bash
GPU=0 ./rgb-yopo compare --split test --cases robust ppo scale yopo5 --out outputs/repeat-first
GPU=0 ./rgb-yopo compare --split confirm --cases material_matte robust_matte ppo yopo5 --out outputs/repeat-second
```
