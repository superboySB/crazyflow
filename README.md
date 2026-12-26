# Crazyflow RGB YOPO · 两帧单目图像如何让 Crazyflie 绕过障碍

[12 类场景同步对飞](assets/rgb_yopo/compare/pairs.mp4) · [8 类新场景材质测试](assets/rgb_yopo/confirm/matte.mp4) · [同场评测](#同场评测) · [容器配置](#1-从容器开始) · [权重与重训](docs/comparison.md) · [离线交互回放](reports/rgb-yopo.html)

| 第一轮 · 12 类新地图，四套策略同场绕障 | 第二轮 · 8 类独立地图，去掉网格和颜色 |
| --- | --- |
| [![同步对飞，青色为光照增强 RGB，黄色为 CrazyRL，蓝色为 ScaleNav，粉色为深度 YOPO](assets/rgb_yopo/compare/pairs.gif)](assets/rgb_yopo/compare/pairs.mp4) | [![灰色表面对照，青色为材质增强 RGB，蓝色为光照增强 RGB，黄色为 CrazyRL，粉色为深度 YOPO](assets/rgb_yopo/confirm/matte.gif)](assets/rgb_yopo/confirm/matte.mp4) |

**RGB 能绕过哪些障碍，又在哪些情况下失效？** 第一轮 384 条路线中，光照增强版 RGB 到达 351 次、零碰撞。CrazyRL ToF 到达 377 次、碰撞 4 次。拿掉表面网格和颜色后，同一个 RGB 模型只到达 23 次。针对这个问题重新训练后，在另 256 条新路线的灰色表面测试中，到达率从 1.2% 提高到 50.0%，仍有 51 次碰撞。**模型明显依赖外观，现有证据不能排除过拟合。**

点击动图看完整 MP4。每类固定取第一条受阻路线，含失败。前 8 秒按 2 倍速、其后按 8 倍速播放，各策略同步，先结束的一侧停在终止帧。右边是青色轨迹实际输入网络的画面。动图只截取早期最小净空附近和结局。

- **第一段第 8 例 Chicane**　连续错位的隔墙前，RGB 和深度 YOPO 都超时，两套 ToF 均到达。看左下角的高度曲线，可以区分侧移和从上方绕过。
- **第二段第 6 例 Atrium**　两套 RGB 策略读取同一种灰色图像。光照增强版 2.13 秒碰撞，材质增强版 6.70 秒到达。单例只解释行为，统计包含该场景全部 32 条路线。

本分支按 [GeoMonoPlan](https://github.com/TJU-Aerial-Robotics/GeoMonoPlan) 的[论文第三节](https://arxiv.org/pdf/2610.26508)和[公开推理代码](https://github.com/TJU-Aerial-Robotics/GeoMonoPlan/tree/a63ff63569ebf894cf398f13a73e57867117ea42)实现单目局部规划。规划器读取相邻两帧 RGB、米制相对位姿、速度、加速度和目标向量，每 100 ms 选一条五次多项式轨迹。**部署模型不读深度、障碍物或地图**。跟踪器在 50 Hz 下发总推力和机体角速度指令，Crazyflow 自带的 **cf21B_500** 在 150 Hz 积分真实旋翼模型，下一帧取自积分后的机位。

- **原六类程序场景**　默认 RGB 模型在射线相机下到达 187/192 次，在同地图的 3DGS 相机下到达 179/192 次。统计包含超时和碰撞，每种场景 32 个种子。
- **额外的真实场地重建**　用 `research` 分支示例的机器人大厅 PLY 做仿真，未校准 RGB 模型到达 0/9 次。在同一大厅采集 2,048 对画面做校准后到达 9/9 次。这项结果单独报告。
- **适用范围**　作者说明完整训练代码还在准备中。这是从零训练的 JAX 方法复现，采用紧凑残差网络、缩放后的基元、仿真真值里程计和本地场景。没有复用上游 PT 权重、原始训练集或实机平台。成绩只反映本分支的闭环仿真。[与原版的逐项差异和分支选择](docs/rgb_method.md)

## 同场评测

**比较给定终点时的闭环避障。** 取 [dani-yopo 的 CrazyRL ToF](docs/ppo_tof.md) 和[两套单帧深度 YOPO](docs/depth_yopo.md)，以及 [ScaleNav 和 Aer-JEPA 的四向 ToF](docs/scale_tof.md)，加载原分支的训练权重重新飞。`dani-jepa` 的任务是 RGB 钻孔，`aer-jepa` 和 `scale-nav` 的语言导航含上层目标估计。这里只测低层到点，不混入钻孔成功率或语言理解分数。

所有策略从同一悬停状态朝向目标，使用同一架 43.4 g 的 Crazyflie、相同三维实体和 150 Hz 旋翼积分。每个物理步先判半径 0.10 m 的机身碰撞，再判进入半径 0.75 m 的目标球。短程约 2.8–5 m 限时 25 s，长程约 8.3–12.6 m 限时 50 s，给慢速四向 ToF 足够直飞时间。机载传感器、决策频率、外环、训练数据与训练预算各自不同。**这是整套系统的同场比较，不能把差距全部归因于 RGB 或 ToF。**

### 12 类场景 · 384 条配对路线

每类 32 条，一半直线通畅，一半在到达目标球前必须绕障。按 150 Hz 实际三维折线计算路程 `L`，起终点直线距离为 `D`。**成功效率**为到达航次的 `min(1, (D − 0.75) / L)` 均值。**全样本效率**把碰撞和超时记为零再平均。这里用到目标球的直线距离作共同下界，绕开实体所必需的额外路程也会扣分，未计算沿可行最短路的 SPL。用时取成功航次平均值。

| 策略 | 到达 / 384 | 成功率 | 碰撞 | 超时 | 受阻到达 / 192 | 成功效率 | 全样本效率 | 用时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 初始 RGB | 338 | 88.02% | 0 | 46 | 153 | 87.42% | 76.95% | 4.43 s |
| 光照增强 RGB | 351 | 91.41% | 0 | 33 | 163 | 86.90% | 79.43% | 4.69 s |
| CrazyRL ToF | 377 | 98.18% | 4 | 3 | 187 | 87.15% | 85.56% | 5.27 s |
| ScaleNav 四向 ToF 部署版 | 373 | 97.14% | 2 | 9 | 181 | 90.12% | 87.54% | 13.69 s |
| 四向 ToF · JEPA | 356 | 92.71% | 3 | 25 | 165 | 83.31% | 77.23% | 15.53 s |
| 四向 ToF · BC | 362 | 94.27% | 3 | 19 | 170 | 84.59% | 79.75% | 14.90 s |
| 深度 YOPO · 两阶段 5 m | 363 | 94.53% | 1 | 20 | 176 | 83.16% | 78.61% | 4.55 s |
| 深度 YOPO · 50 轮 5 m | 296 | 77.08% | 20 | 68 | 113 | 88.01% | 67.84% | 4.22 s |
| 深度 YOPO · 两阶段 10 m | 113 | 29.43% | 11 | 260 | 44 | 75.25% | 22.14% | 8.04 s |
| 深度 YOPO · 50 轮 10 m | 190 | 49.48% | 100 | 94 | 73 | 78.05% | 38.62% | 8.66 s |
| 本分支深度教师 | 314 | 81.77% | 0 | 70 | 132 | 87.45% | 71.51% | 4.34 s |

- **同样 5 m 基元、名义 3 m/s**　光照增强 RGB 比两阶段深度 YOPO 少到达 12 次。在双方都成功的 345 条路线上，RGB 平均效率高 2.58 个百分点。把失败计零后差距为 +0.82 个百分点，按场景类别配对重采样的 95% 区间为 [−2.52, +4.65]，不足以判断谁更高效。
- **直路掩盖了绕障差距**　光照增强 RGB 直路到达 188/192，受阻时降到 163/192，受阻的全样本效率只有 65.47%。CrazyRL 对应 187/192、81.83%。RGB 在 12 个类别中以错位隔墙最难，单这一类就有 13 次超时。
- **速度与尺度**　把 RGB、深度 YOPO 的名义速度都降到 1.5 m/s，分别到达 322 和 353 次，碰撞 0 和 2 次。CrazyRL 的设定速度也是 1.5 m/s。ScaleNav 的前进步长上限对应约 0.56 m/s。名义速度相同也不保证实际速度一致。旧 YOPO 原长 10 m 基元是为更远目标训练的，两阶段版本在这里仅到达 113 次。对照中的 5 m 版本在开发集选定，环境尺寸和目标半径保持不变。

![12 类场景的逐类到达数与碰撞数，余下均超时](assets/rgb_yopo/compare/scenes.png)

[20 组 × 384 条逐次记录](assets/rgb_yopo/compare/episodes.csv) · [分场景、距离及受阻汇总](assets/rgb_yopo/compare/summary.csv) · [配对差和 95% 区间](assets/rgb_yopo/compare/paired.csv) · [权重哈希与环境](assets/rgb_yopo/compare/protocol.json)

### 两次重训与独立确认

开发集为另外 4 类、128 条路线。第一轮针对光照失效，加入随机曝光、色偏、世界坐标阴影、疏密变化和近目标采样。使用开发集选定的 `robust` 在上述 384 条路线上，常规到达从 338 提升到 351，条带阴影从 104 提升到 350。3DGS 却从 344 降至 340，两者均发生 20 次碰撞。进一步同时移除网格与颜色时，`robust` 只到达 23 次、碰撞 176 次，这暴露了新问题。

第二轮将部分成对训练图像换成灰色无网格材质，另建 8 类场景，**只用新场景评估第二轮改动**。下表每格依次为**到达数 / 碰撞数 / 全样本效率**，每格分母都是相同的 256 条路线。剩余为超时。

| 确认集外观 | 初始 RGB | 光照增强 RGB | 材质增强 RGB |
| --- | ---: | ---: | ---: |
| 常规网格 | 235 / 0 / 81.78% | 234 / 5 / 81.42% | 238 / 3 / 82.40% |
| 冷色条带阴影 | 82 / 37 / 24.58% | 226 / 14 / 79.46% | 228 / 10 / 80.62% |
| 灰色无纹理 | 1 / 162 / 0.18% | 3 / 137 / 1.07% | 128 / 51 / 42.69% |
| 程序化 3DGS | 241 / 6 / 81.54% | 220 / 22 / 76.64% | 219 / 19 / 76.82% |

同一确认集的常规光照结果如下。ToF 与深度从共用实体测距，换外观不改变输入，无需重复计数。

| 策略 | 到达 / 256 | 成功率 | 碰撞 | 超时 | 受阻到达 / 128 | 成功效率 | 全样本效率 | 用时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 初始 RGB | 235 | 91.80% | 0 | 21 | 108 | 89.09% | 81.78% | 4.35 s |
| 光照增强 RGB | 234 | 91.41% | 5 | 17 | 106 | 89.08% | 81.42% | 4.60 s |
| 材质增强 RGB | 238 | 92.97% | 3 | 15 | 111 | 88.63% | 82.40% | 4.51 s |
| CrazyRL ToF | 243 | 94.92% | 12 | 1 | 116 | 82.17% | 78.00% | 6.06 s |
| ScaleNav 四向 ToF 部署版 | 256 | 100.00% | 0 | 0 | 128 | 90.08% | 90.08% | 12.90 s |
| 四向 ToF · JEPA | 253 | 98.83% | 0 | 3 | 125 | 85.36% | 84.36% | 14.43 s |
| 四向 ToF · BC | 253 | 98.83% | 0 | 3 | 125 | 89.12% | 88.08% | 13.26 s |
| 深度 YOPO · 两阶段 5 m | 243 | 94.92% | 0 | 13 | 116 | 84.07% | 79.80% | 4.09 s |

**怎样选权重。** 原六场景演示和默认命令继续使用 [初始 RGB](assets/rgb_yopo/model/policy.npz)。光照变化可复飞 [robust](assets/rgb_yopo/robust/policy.npz)，检查低纹理场景可用 [material](assets/rgb_yopo/material/policy.npz)。同样的 256 条灰色路线里，材质增强版比光照增强版多到达 125 次，碰撞减少 86 次，但在中庭悬廊仍有 24/32 次碰撞。两次重训均未超过初始 RGB 的 3DGS 到达数。没有一个版本在所有成像条件下占优。

[17 组 × 256 条逐次记录](assets/rgb_yopo/confirm/episodes.csv) · [逐类汇总](assets/rgb_yopo/confirm/summary.csv) · [配对差](assets/rgb_yopo/confirm/paired.csv) · [评测参数](assets/rgb_yopo/confirm/protocol.json) · [开发记录](assets/rgb_yopo/development/summary.csv) · [地图、训练与统计细节](docs/comparison.md)

## 1. 从容器开始

只看结果可以直接双击 [reports/rgb-yopo.html](reports/rgb-yopo.html)。HTML 内嵌了实际机载画面和轨迹，下载到本地后可断网使用。GitHub 文件页只显示源码。

复飞和训练使用已有的 Linux x86_64、Bash、Docker Engine 与 BuildKit。GPU 路径还需要宿主已有的 NVIDIA 驱动和 NVIDIA 容器运行支持。**宿主机无需安装 Python、pip 包、CUDA Toolkit、渲染器、ROS 或 Unity**。新环境可以只拉取此分支的最新快照。已有仓库可用 `git switch dani-rgb-yopo`，再从仓库根目录执行 `docker info` 及后续命令。

```bash
git clone --depth 1 --branch dani-rgb-yopo https://github.com/superboySB/crazyflow.git
cd crazyflow
docker info
./rgb-yopo setup cpu
./rgb-yopo python -c 'import jax; print(jax.__version__, jax.devices())'
```

选择 GPU 时另建 CUDA 12 镜像，下面用 0 号卡。仅执行 `setup gpu` 不会自动切换运行设备，每个 GPU 命令都要带 `GPU=0`。只用 CPU 可跳过这一段。

```bash
./rgb-yopo setup gpu
GPU=0 ./rgb-yopo python -c 'import jax; print(jax.devices())'
```

[启动脚本](rgb-yopo)直接使用[本分支的 Dockerfile](docker/crazyflow.Dockerfile)，锁定 Python 3.12、JAX 0.12.0.1 与 [CPU](requirements-cpu.lock) / [GPU](requirements-gpu.lock) 依赖。构建时需要基础镜像和软件包缓存或网络。运行时挂载当前目录到 `/work`，沿用当前用户 UID/GID，默认隔离网络。改代码或换权重后直接运行即可。训练和评测使用全新输出目录，重跑时请换一个目录名。[Docker 排查](docs/docker.md)

### 复核同场对照

仅复算指标无需下载模型。以下读取已发布的逐次记录，校验地图、终止条件和效率，再重建分组与配对表。

```bash
./rgb-yopo scorecard assets/rgb_yopo/compare/episodes.csv --out outputs/check-test
./rgb-yopo scorecard assets/rgb_yopo/confirm/episodes.csv --split confirm --out outputs/check-confirm
```

重新飞行需要提取 `dani-yopo` 的两套深度权重。已拥有该分支提交的仓库可以离线提取。浅克隆只额外获取指定提交，不会切换工作分支。ToF 和 RGB 权重已随本分支提供。

```bash
rev=961dea95ffe161fdae2304bfdf40e63aa98fd06b
git cat-file -e "$rev^{commit}" 2>/dev/null || git fetch --depth=1 --no-tags origin "$rev"
./fetch-yopo

# 重飞 12 类场景，导出首段四机对照
GPU=0 ./rgb-yopo compare --split test --out outputs/paired-test
./rgb-yopo scorecard outputs/paired-test/episodes.csv --out outputs/paired-test
./rgb-yopo reel outputs/paired-test --mp4 outputs/pairs.mp4 --gif outputs/pairs.gif

# 独立确认集，导出第二段无纹理对照
GPU=0 ./rgb-yopo compare --split confirm --out outputs/paired-confirm
./rgb-yopo scorecard outputs/paired-confirm/episodes.csv --split confirm --out outputs/paired-confirm
./rgb-yopo reel outputs/paired-confirm --matte --mp4 outputs/matte.mp4 --gif outputs/matte.gif
```

只重飞首段录像涉及的策略可在第一条 `compare` 命令加 `--cases robust ppo scale yopo5`。只想试 RGB 时跳过权重提取，给 `compare` 加 `--cases robust`，或在第 2 节的 `evaluate` 命令后加 `--model assets/rgb_yopo/material/policy.npz --camera matte`。脚本也支持 CPU，去掉 `GPU=0` 即可。跨硬件重跑可能有微小差异。[阶段重训和测试分组](docs/comparison.md)

## 2. 第一次闭环复飞

[12 场离线交互回放](reports/rgb-yopo.html) · [射线相机 MP4](assets/rgb_yopo/full.mp4) · [3DGS 相机 MP4](assets/rgb_yopo/splat.mp4) · [1,728 场逐次结果](assets/rgb_yopo/episodes.csv) · [三阶段权重](assets/rgb_yopo/model/) · [公式和实现](docs/rgb_method.md)

| 六种场景的射线相机 | 同一批地图的 3DGS 相机 |
| --- | --- |
| [![真实闭环积分，左侧为飞行轨迹，右侧为实际输入网络的 RGB 和选轨代价](assets/rgb_yopo/full.gif)](assets/rgb_yopo/full.mp4) | [![相同模型与相同障碍物，3DGS 成像下的六次闭环，包含森林碰撞](assets/rgb_yopo/splat.gif)](assets/rgb_yopo/splat.mp4) |

**先看森林 7300。** 在射线相机下，飞机绕过树干，9.06 秒后进入目标球，最小净空 13.5 cm。把相机换成高斯渲染，第一棵树仍在原位，飞机在 4.25 秒时发生碰撞。两段 GIF 都截取每场最小净空附近约 2 秒，点击可看从起点到终止的完整实录。

```bash
./rgb-yopo evaluate --scene forest office --seed 7300 --out outputs/first-rgb
./rgb-yopo viewer outputs/first-rgb/flights/*.npz --out outputs/first-rgb/index.html
```

在浏览器打开 `outputs/first-rgb/index.html`。空格暂停，左右键逐帧，拖动旋转，滚轮缩放。点「最小净空」跳到最贴近障碍的时刻。切换「上一帧」看双帧视差，再点右下角 3 × 5 网格里的其他候选，比较它和金色选中轨迹。青线是飞机实际飞过的路径。屏幕上的机身图标经过放大，碰撞仍按真实尺度计算。

### 生成两套相机的对照

```bash
./rgb-yopo evaluate --seed 7300 --camera ray --out outputs/six-ray
./rgb-yopo evaluate --seed 7300 --camera splat --out outputs/six-splat
./rgb-yopo viewer outputs/six-{ray,splat}/flights/*.npz --out outputs/cameras.html
./rgb-yopo viewer outputs/six-splat/flights/*.npz --mp4 outputs/six.mp4
./rgb-yopo viewer outputs/six-splat/flights/*.npz --gif outputs/near.gif --near --seconds 2
```

默认飞全部六类场景，每类一趟。CPU 可以执行以上命令，批量 3DGS 评测推荐 GPU。`--episodes 32` 表示每类 32 场，`--seed` 为起始种子，`--batch 16` 为并行世界数。`--save 0 3` 保留每类第 0 和第 3 场完整轨迹，`--save-all` 保留全部。并行世界独立终止。

| 结果文件 | 可以检查的内容 |
| --- | --- |
| `episodes.csv` | 每场成功、碰撞或超时，耗时、航程、平均速度、最小净空、最近及最终目标距离、跟踪误差 |
| `manifest.json` | 模型与机型参数 SHA-256、种子、相机、精度、硬件、速度和终止阈值 |
| `flights/*.npz` | 10 Hz 的机载 RGB、观测、相对位姿和候选，50 Hz 的 CTBR，150 Hz 的真实状态与净空 |
| 自行导出的 HTML、MP4 和 GIF | HTML 保留所有采样时刻。视频按 10 fps 展示机载帧，使用 150 Hz 航迹。最后一帧可短于一个规划周期 |

[回放操作与数组字段](docs/rgb_viewer.md) · [随附的森林原始记录](assets/rgb_yopo/example.npz)

## 3. 初始模型在六类旧地图上的表现

六类场景的起点为 (0, 0, 1.6) m，目标为 (14, 0, 1.6) m，从悬停开始。距离目标不超过 **0.90 m** 算到达，不要求悬停或刹停。默认时限 **15 s**。每个物理步检查 0.10 m 半径球包络到实体的净空，非正即结束。同一步同时到达与接触时记碰撞。接触后不模拟反弹。每场平均速度用实际航程除以该场时长，表中对所有场次等权平均。

| 场景 | 主要难点 | 射线到达 | 3DGS 到达 | 平均最小净空 m，射线 / 3DGS |
| --- | --- | ---: | ---: | ---: |
| `forest` 森林 | 细树干和高处树冠 | 32/32 | 29/32 | 0.520 / 0.346 |
| `factory` 厂房 | 不同高度与宽度的堆场障碍 | 29/32 | 26/32 | 0.439 / 0.306 |
| `garage` 车库 | 三排立柱和横梁 | 32/32 | 32/32 | 0.501 / 0.359 |
| `office` 办公室 | 连续三道错位开口与矮柜 | 31/32 | 28/32 | 0.611 / 0.441 |
| `park` 公园 | 树木和低矮长凳 | 32/32 | 32/32 | 0.587 / 0.384 |
| `village` 村道 | 两侧房屋、屋檐和路中障碍 | 31/32 | 32/32 | 0.490 / 0.311 |
| **合计** | 同一模型，配对种子 7300–7331 | **187/192** | **179/192** | **0.524 / 0.358** |

[布局生成代码](rgb_yopo/world.py) · [各组统计](assets/rgb_yopo/summary.csv) · [配对计数](assets/rgb_yopo/paired.csv) · [评测参数](assets/rgb_yopo/protocol/)

**直飞能过吗？** 192 张地图里，有 175 张的起终点直线与膨胀到机体半径的障碍相交。只看这些图，射线相机到达 170/175 次，3DGS 到达 162/175 次。直线检测只用于离线分析。程序场景都用轴对齐几何和固定目标，训练中也用相近的颜色、盒状障碍和成像参数，结果不能外推到任意街区。

**更换相机发生了什么？** 176 场两种相机都成功，11 场只在射线下成功，3 场只在 3DGS 下成功，2 场都失败。3DGS 的树干轮廓更软，表面遮挡也会改变，模型飞得更贴近几何。相同起点之后两条航迹会分离，不能把所有差异都归结为单帧像素误差。

**建议逐帧看的失败**。射线厂房 7322 在 7.47 s 发生接触。办公室 7305 在 15 s 超时，最后距目标 8.31 m。3DGS 森林 7300 则在接触前速度已经下降。下面以发布时的批量和种子复飞前两个例子。

```bash
GPU=0 ./rgb-yopo evaluate --scene factory office --seed 7300 --episodes 32 \
  --batch 16 --save 5 22 --out outputs/misses
./rgb-yopo viewer outputs/misses/flights/{factory-7322,office-7305}.npz --out outputs/misses/index.html
```

## 4. 训练三阶段模型

默认复飞使用 [model/policy.npz](assets/rgb_yopo/model/policy.npz)，其中包含第 30,000 步的 RGB 感知和规划器。仓库保留两份阶段权重供接续训练，另有适配前权重及三组消融模型供复查对照实验。训练时在同一路径更新快照，每个阶段只保留最后一次写入的结果。

新增的[光照增强权重](assets/rgb_yopo/robust/)和[材质增强权重](assets/rgb_yopo/material/)均带配置、逐段日志和 TensorBoard 事件。[复现这两轮重训](docs/comparison.md#重训)。无需重训就能查看共六组 TensorBoard 曲线。在仓库根目录执行下列命令，打开 [本机 TensorBoard](http://127.0.0.1:6006/)，选择 `train/adapt/loss` 查看第三阶段的规划损失。按 Ctrl+C 退出。

```bash
./rgb-yopo tensorboard --logdir assets/rgb_yopo
```

训练数据在设备上按批产生，不需要下载预训练权重或演示轨迹。先在 CPU 验证梯度、分阶段存盘和载入，再用 GPU 训练发布配方。

```bash
./rgb-yopo train --batch 3 --steps 1 1 1 --splats 1 --out outputs/check-rgb
GPU=0 ./rgb-yopo train --batch 96 --steps 12000 12000 6000 --splats 12 \
  --lr 0.001 --seed 42 --out outputs/refit/model
GPU=0 ./rgb-yopo evaluate --model outputs/refit/model/policy.npz \
  --scene forest factory --episodes 16 --out outputs/refit-eval
./rgb-yopo tensorboard --logdir outputs/refit/model
```

访问 [本机 TensorBoard](http://127.0.0.1:6006/)。训练写出 `config.json`、`training.jsonl` 和事件文件。首步单列，之后每 200 步汇总。每 2,000 步及阶段结束时覆盖本阶段的参数快照。文件不含优化器状态，支持按阶段接续，不能原地精确续跑半个阶段。[本次配置](assets/rgb_yopo/model/config.json) · [原始曲线](assets/rgb_yopo/model/training.jsonl)

| 阶段 | 可训练部分 | 目标与输出 |
| --- | --- | --- |
| I · 12,000 步 | 深度专家和共享规划器 | 从真值光轴深度学习平滑、避障和朝向目标的轨迹，同时学入围分数和碰撞代价，保存 `expert.npz` |
| II · 12,000 步 | RGB 感知与辅助深度头 | 冻结教师和规划器。迁移深度卷积，优化特征余弦距离、Huber 和 12 × 20 粗深度误差，保存 `transfer.npz` 与适配前的 `distilled.npz` |
| III · 6,000 步 | 共享规划器 | 冻结 RGB 感知，重新优化规划目标，将最新规划器与冻结的 RGB 感知合并为可部署的 `policy.npz` |

![阶段一和阶段三为规划损失，中间为第二阶段粗深度平均绝对误差](assets/rgb_yopo/training.png)

默认单独执行 `train` 时 `--splats 0`，上面的发布配方显式设为 12，表示每个 RGB 批次中 12 对图像用高斯渲染，其余 84 对用射线。每对帧共享场景与曝光扰动。程序场景的教师深度和安全代价始终取自配准的实体。阶段 III 不再读取教师深度。优化器使用 AdamW，梯度全局范数上限 1，前 200 步预热，再余弦衰减至峰值的 10%。第三阶段峰值学习率为前两阶段的 40%。

只重训阶段 III 时，使用下面的命令。省略 `--transfer` 会从阶段 II 开始。注意 `--steps` 顺序固定，跳过的阶段不执行。

```bash
GPU=0 ./rgb-yopo train --expert assets/rgb_yopo/model/expert.npz \
  --transfer assets/rgb_yopo/model/transfer.npz --splats 12 --out outputs/readapt
```

## 5. 规划器与飞控怎样接起来

```mermaid
flowchart LR
    X[实际位置和姿态] --> A[相邻两帧 RGB]
    X --> B[相对四元数和平移]
    A --> C[共享残差编码器]
    C --> D[帧内注意力和时间融合]
    B --> D
    D --> E[15 个视觉特征]
    V[参考速度 加速度 目标] --> Q[15 个基元查询]
    E --> F[共享 Transformer 解码器]
    Q --> F
    F --> G[按分数留 8 条 再按代价选 1 条]
    G --> H[五次曲线前 100 ms]
    H --> I[50 Hz 跟踪器]
    I --> J[150 Hz 电机和刚体积分]
    J --> X
    H --> V
```

- **观测**　机身 +X 前、+Y 左、+Z 上。80 × 48 RGB 相机固定在机身，水平视场 90°。用当前机体系表达前一帧相机的位置和旋转，平移单位为米。首帧重复图像并用单位变换。上一帧 CNN 特征只计算一次。
- **选轨**　3 × 5 网格每格输出末端位置、速度、加速度的九个参数，加一个入围分数和一个风险预测。前八名按解析加加速度平方积分、目标进度和预测风险的总和重排。训练时可查询每条曲线 30 个位置的真实净空，部署时只用网络风险。
- **执行**　基准规划速度 3 m/s，单段时长 5/3 s，端点最大半径 5 m。每次只跟踪 100 ms，继承已执行到的参考位置、速度和加速度。相机和跟踪器读实测状态。旋翼转速保留到下一拍，位置由 43.4 g 的 Crazyflie 动力学积分产生。
- **训练与闭环的关系**　训练通过五次轨迹和距离势函数求导，机位按运动分布采样。闭环评测时才逐拍执行控制与机体动力学。这里没有跨整段旋翼飞行做 BPTT。

[坐标、网络、损失与缩放推导](docs/rgb_method.md) · [控制器增益、混控与跟踪测试](docs/rgb_pilot.md) · [运动基元代码](rgb_yopo/planner.py) · [实际闭环](rgb_yopo/flight.py)

## 6. 初始模型的消融、速度和复现性

以下 9 组共 1,728 场，每组使用相同的 192 张地图，成功指标一致。表里「平均速度」包含失败航次，「平均净空」是各场最小净空的平均值。除专门标注外均为射线相机、规划速度 3 m/s。

| 组别 | 网络或实验变量 | 到达 / 192 | 碰撞 | 超时 | 平均速度 m/s | 平均净空 m |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 单帧直接优化轨迹 | 175 | 0 | 17 | 1.75 | 0.558 |
| `single` | 单帧加特征对齐 | 185 | 1 | 6 | 2.06 | 0.557 |
| `temporal` | 双帧加位姿和特征对齐 | 181 | 1 | 10 | 2.00 | 0.551 |
| `before` | 完整迁移后，尚未做阶段 III | 184 | 0 | 8 | 2.05 | 0.549 |
| **`full`** | **三阶段双帧 RGB** | **187** | **1** | **4** | **2.05** | **0.524** |
| `depth` | 特权深度专家 | 179 | 0 | 13 | 2.02 | 0.547 |
| `splat` | 同一 RGB 权重，换 3DGS | 179 | 2 | 11 | 2.11 | 0.358 |
| `slow` | 同一 RGB 权重，2 m/s | 174 | 0 | 18 | 1.34 | 0.550 |
| `fast` | 同一 RGB 权重，4 m/s | 188 | 0 | 4 | 2.70 | 0.544 |

![六种场景的到达次数和各组碰撞、超时分布，FA 代表特征对齐](assets/rgb_yopo/outcomes.png)

**如何理解这些差异。** 相比单帧直接训练，完整模型在 16 张图上由失败变成成功，另有 4 张图反向变化。基线训练 12,000 步，三阶段合计 30,000 步，这个对比还包含训练预算与初始化的差异。单帧对齐模型也有 185 次到达。仅加时间信息的 `temporal` 反而降到 181 次。加入辅助深度后，完整模型相比 `temporal` 多通过 8 张，另外少通过 2 张。单次训练种子的差距不足以证明每一项都独立有效。

**深度模型也会失败。** 它在这批测试中没有碰撞，但有 13 次超时。几何信息更准确不保证局部路线能脱离死角。阶段 III 从 184 次到达提高到 187 次，也增加了一次碰撞。需要把速度、超时、接触与净空一起看。

**速度参数的影响。** 从 2 到 4 m/s，平均跟踪误差从 2.73 cm 升到 5.98 cm。慢速组沿用 15 秒时限，绕行或停顿更容易超时。4 m/s 组比 3 m/s 组多到达一次，这个结果无法证明更高速度更安全。

**特征是否真的对齐？** [单独抽取 512 对新机位](assets/rgb_yopo/features.csv)，将每张图的 15 × 48 特征展平后归一化。混合两组特征，统计去掉自身后最近邻仍在本组的比例（GSI）。深度与 RGB 的 GSI 从基线 1.000 降至完整模型 0.105，配对余弦相似度从 0.219 升到 0.979。加入强曝光、颜色和噪声扰动后，干净与扰动画面的 GSI 则从 0.443 升到 0.605。这里看到了跨模态对齐，未复现论文所报告的外观鲁棒性优势。GSI 受配对近邻影响，不能当作到达率。

### 重训对照组

下面的 `--expert` 接第 4 节产出的权重。仅复现对照时也可以用随附的 `assets/rgb_yopo/model/expert.npz`。设置 `--single` 或 `--baseline` 会重复当前图像并置相对位姿为单位变换。独立评测这两组时传 `--mode single`，用深度专家时传 `--mode depth`。批量脚本会按[实验表](rgb_yopo/suite.py)自动选择模式。

```bash
GPU=0 ./rgb-yopo train --baseline --splats 12 --out outputs/refit/baseline
GPU=0 ./rgb-yopo train --expert outputs/refit/model/expert.npz --single \
  --depth-weight 0 --splats 12 --out outputs/refit/single
GPU=0 ./rgb-yopo train --expert outputs/refit/model/expert.npz \
  --depth-weight 0 --splats 12 --out outputs/refit/temporal
GPU=0 ./rgb-yopo suite --root outputs/refit --out outputs/refit-suite
```

### 从发布权重重新积分，或只复算表格

```bash
# 重新积分全部九组，每组每类保留前两场 NPZ
GPU=0 ./rgb-yopo suite --out outputs/replay-rgb
GPU=0 ./rgb-yopo analyze outputs/replay-rgb/episodes.csv --features --out outputs/replay-rgb/tables

# 只重新汇总仓库内的逐次记录和训练曲线
./rgb-yopo analyze assets/rgb_yopo/episodes.csv --out outputs/rgb-tables

# 复刻置顶 HTML 和完整视频，保持飞行数据不变
./rgb-yopo viewer outputs/replay-rgb/{full,splat}/flights/*-7300.npz --out outputs/replay-rgb/index.html
for group in full splat; do
  ./rgb-yopo viewer outputs/replay-rgb/$group/flights/{forest,factory,garage,office,park,village}-7300.npz \
    --mp4 outputs/replay-rgb/$group.mp4
  ./rgb-yopo viewer outputs/replay-rgb/$group/flights/{forest,factory,garage,office,park,village}-7300.npz \
    --gif outputs/replay-rgb/$group.gif --near --seconds 2
done
```

只复飞主实验可加 `--cases full splat`。分析重训结果时给 `analyze` 加 `--root outputs/refit`，以读取对应的日志和模型。加 `--features` 另做感知特征分析，省略后仅重算汇总、配对和曲线。

**为什么要固定推理精度？** 初期默认 GPU 配置在两次独立进程中分别到达 185 和 182 次。首帧输入相同，预测分数已有微小差别，滚动选轨会放大差异。正式评测通过启动脚本指定 `JAX_DEFAULT_MATMUL_PRECISION=highest` 与 `XLA_FLAGS=--xla_gpu_autotune_level=0`。在本机 RTX 4070 Ti SUPER 上，从仅包含 Git 跟踪文件的副本重新运行全部九组，1,728 场逐场记录和 108 个留存的飞行 NPZ 与初次评测输出逐字节一致。重新计算的汇总、配对和特征分析表也与仓库中的 CSV 一致。CPU、不同显卡、不同批量和重新训练仍可能产生不同结果。训练和采集保留默认 JAX 精度。

## 7. 让 3DGS 参与训练和碰撞

[3DGS 详细手册](docs/rgb_splat.md)提供容器内下载、校验、相机对照、真实 PLY 采集与校准的完整命令。常规复飞和训练无需外部资源。

- **程序化高斯场景**　把实体表面采样为带颜色、不透明度和协方差的各向异性高斯，按机载位姿投影后分块从近到远合成。默认评测预算为 8,192 个高斯槽位，可用 `--gaussians` 改变。遮挡和透明度只影响成像，实体碰撞盒保持不动。
- **已有 3DGS 重建**　`--ply` 加载米制、Z 向上的标准 Gaussian PLY。优先用 `--boxes` 指定配准好的实体几何。省略时按不透明度筛选，以协方差椭球的轴对齐包围盒作为碰撞代理。降低采样预算会同时影响这种自动代理的密度。代理会漏掉细节或产生误触，不能当成实测接触。
- **训练隔离**　程序地图用解析净空给轨迹求导。外部 PLY 先离线采双帧，碰撞代理用于筛掉不安全的采样机位，第二阶段只读取图像、相对位姿和监督深度。反向传播无需经过碰撞事件或高斯排序。

### 机器人大厅的九条路线

按[大厅说明](docs/rgb_splat.md)下载 `robot_hall.ply` 并完成校准后运行。源 PLY 来自 [research 分支引用的 amacati/splats](https://huggingface.co/datasets/amacati/splats)，仓库不附带该数据、采集帧或场地专用权重。

```bash
./rgb-yopo hall --calibrated outputs/rgb-calibrated/policy.npz --out outputs/hall-nine.csv
```

[27 次 CPU 飞行实测](assets/rgb_yopo/hall.csv)固定 x 从 −5 m 到 8 m，起点 y 取 −1、0、1 m，高度取 1.15、1.60、2.05 m，目标 y 取反，高度 1.60 m。未校准 RGB 九次均接触，深度专家和校准后 RGB 各到达九次。中线飞行中，原模型在 2.427 s 触地，校准后 5.880 s 到达。训练采样区域与试飞路线有重叠，九条路线也共享同一个相对开阔的大厅，不能将这项结果计入留出集或推断真实飞机性能。

## 8. 单独调用模型、导出与自检

随附的 [example.npz](assets/rgb_yopo/example.npz) 来自正式测试的森林 7300。以下先抽取序号 12 的两帧，再分别验证带特征缓存的分步调用和整网调用。

```bash
./rgb-yopo export assets/rgb_yopo/example.npz --frame 12 --out outputs/rgb-abi
./rgb-yopo infer outputs/rgb-abi/input.npz --out outputs/rgb-abi/whole.npz
```

在本机 CPU 上两条路径与实录都选择 **11 号**，各末态分量最大绝对差约 1.2 × 10⁻⁶。[导出器](rgb_yopo/export.py)将参数固化到两个 StableHLO 文本模块，并保存输入、结果和模型摘要。编码器输入为一帧，输出 `[1,60,32]`。规划器按顺序接收前帧特征、当前特征、相对位姿和状态，输出末态、入围概率、风险、代价与下标。导出的模块固定批量 1 和样例速度。这里验证了 JAX 前向和模块生成，未验证第三方编译后端或机载实时性。

| [整网接口](rgb_yopo/infer.py) | 形状 | 约定 |
| --- | --- | --- |
| `images` | B × 2 × 48 × 80 × 3 | float32 RGB，0–1，先前帧后当前帧 |
| `pose` | B × 7 | 当前机体系中的上一帧，xyzw 单位四元数、xyz 米 |
| `obs` | B × 3 × 3 | 依次为机体系速度 m/s、加速度 m/s²、相对目标 m |
| `endpoints` | B × 15 × 3 × 3 | 当前机体系中的相对位置、终点速度和加速度，已恢复指定速度尺度 |
| `scores`、`risk`、`costs` | 各 B × 15 | 独立入围概率、预测碰撞代价、在线总代价 |
| `choice`、`duration` | B 和标量 | 从 0 开始的候选编号和单段物理时长（秒） |

```bash
./rgb-yopo test
GPU=0 ./rgb-yopo test
./rgb-yopo python -m pytest -q
```

测试涵盖相机坐标与遮挡、3DGS 协方差和梯度、五次多项式与重排、阶段冻结和梯度、控制器跟踪、逐拍重积分、不同世界独立终止、媒体解码、权重和发布表格核验。还会逐阶段对比六组 TensorBoard 事件与训练日志中的步数和损失。

[Crazyflow MIT 许可](LICENSE) · [GeoMonoPlan 上游项目与引用](https://github.com/TJU-Aerial-Robotics/GeoMonoPlan#citation) · [原论文](https://arxiv.org/abs/2610.26508)
