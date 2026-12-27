# AVM-Twin · 让六旋翼在管道上锁紧、转阀、再起飞

[上游工程](https://github.com/SasaKuruppuarachchi/avm-twin/tree/d75b931306b56dc7ea1d87928de3380aa9c00042) · [18 次训练与消融](docs/training.md) · [推理权重](release/selected.npz) · [全套飞行统计](release/docking/summary.csv) · [参数辨识](docs/identification.md)

[![工业场景中的管道接触](release/videos/gust-rtx/cover.png)](release/videos/gust-rtx/sim_wide_mission.mp4)

点击上图查看强风下的完整任务。工业场景、机体、接触、滑槽、被动夹具和阀门均使用上游 Isaac Sim 实现。我们在 CrazyFlow 的 Docker 工作流中训练了视觉融合增益，再单独调整下降时的水平控制。图中种子 3，风扰倍率 1.0。实测视频来自原生 RTX 管线，浏览器无法直接播放时可从 GitHub 下载 MP4。

| 场景 | 仿真录像 | 记录 |
| --- | --- | --- |
| 风扰 1.0，融合与控制一起调整 | [全程](release/videos/gust-rtx/sim_wide_mission.mp4) · [接触](release/videos/gust-rtx/sim_touchdown_lock_closeup.mp4) · [转阀](release/videos/gust-rtx/sim_valve_turn_closeup.mp4) · [脱离](release/videos/gust-rtx/sim_release_takeoff.mp4) | [11.62 s 首次锁紧](release/videos/gust-rtx/render_mission_events.json) |
| 风扰 0.3，只加融合 | [全程](release/videos/full-rtx/sim_wide_mission.mp4) · [追踪视角](release/videos/full-rtx/sim_approach_chase.mp4) · [机载 AprilTag](release/videos/full-rtx/sim_onboard_aruco.mp4) · [接触](release/videos/full-rtx/sim_touchdown_lock_closeup.mp4) · [转阀](release/videos/full-rtx/sim_valve_turn_closeup.mp4) · [脱离](release/videos/full-rtx/sim_release_takeoff.mp4) | [12.12 s 首次锁紧](release/videos/full-rtx/render_mission_events.json) |
| 1.5 kg 夹具台架 | [力臂逐渐加载至翻转](release/videos/flip-rtx/sim_flip_test.mp4) | 上游独立机械测试，约 4.51 s 超过 6° |

全程镜头会压缩至 8 s。转阀特写以半速回放。机载相机画面在执行时采集，外部机位用同次仿真的根姿态、关节和阀门状态重放。不同启动间的光栅、光线追踪与接触误差会导致时刻有小幅差异。

## 为什么要同时看定位、锁紧和操作

同一风扰和初始条件下，只加学习融合器降低了水平定位误差，但三次尝试均未锁紧。定位准确时，接触速度、横向跟踪和夹具回弹仍会影响结果。把下降时水平位置环与速度环的比例增益同时乘 2.25 后，六旋翼一次锁紧、转动约两圈、脱离并返航。只在下降阶段调整这两个增益，离开该阶段立即恢复。其余阶段、传感器的接受门限、复飞规则和物理参数保持一致。

![同一场景三条实际轨迹](release/missions/missions.png)

| 配置 | 风扰 / 种子 | 触地偏差 | 锁紧 | 转阀 / 释放 | 终点 | 证据 |
| --- | --- | ---: | --- | --- | --- | --- |
| 原版 proposed | 1.0 / 3 | 17.76 mm | 第二次，24.54 s | 12.576 rad，已释放 | 36.45 s 完成 | [事件](release/missions/original-1.0-s3.json) · [序列](release/missions/original-1.0-s3.csv) |
| 学习融合 | 1.0 / 3 | 11.62 mm | 三次失败 | 无操作 | 35.84 s 失败 | [事件](release/missions/evaluate-1.0-s3.json) · [序列](release/missions/evaluate-1.0-s3.csv) |
| 融合与控制 | 1.0 / 3 | 2.05 mm | 首次，11.63 s | 12.574 rad，已释放 | 23.51 s 完成 | [事件](release/missions/high-1.0-s3.json) · [序列](release/missions/high-1.0-s3.csv) |
| 融合与控制 | 1.2 / 9 | 0.96 mm | 首次，12.29 s | 12.572 rad，已释放 | 完成 | [事件](release/missions/high-1.2-s9.json) · [序列](release/missions/high-1.2-s9.csv) |

触地偏差取上游记录的水平距离。根据 [Mission 的记录逻辑](https://github.com/SasaKuruppuarachchi/avm-twin/blob/d75b931306b56dc7ea1d87928de3380aa9c00042/avm/mission.py)，成功时保留锁紧那次的接触偏差，始终失败时保留第一次可用的偏差。它和图中导航估计误差是不同量。风扰倍率是模型的无量纲系数。以上是全任务个案，性能统计见下一节。

## 结构与评测

~~~mermaid
flowchart TD
  A[上游 Isaac Sim 六旋翼与工业场景] --> B[RTX 下视相机与 AprilTag]
  A --> C[导航位置与测量速度]
  B --> D[时延队列和原版测量门控]
  E[可选合成传感器] --> D
  C --> D
  D --> F[原版偏差估计或学习融合]
  C --> F
  F --> G[下降漏斗与水平控制]
  G --> H[原版旋翼和 PhysX 接触]
  H --> I{被动锁紧}
  I -->|成功| J[转阀、解锁与返航]
  I -->|未锁紧| K[复飞或结束]
  K -->|允许重试| G
  L[JAX 可微传感序列] --> M[按验证误差选择网络]
  M -.冻结参数.-> F
~~~

## 816 次着陆试验

[上游着陆脚本](https://github.com/SasaKuruppuarachchi/avm-twin/blob/d75b931306b56dc7ea1d87928de3380aa9c00042/scripts/exp3_landing_mc.py) 从管道上方的随机偏移起飞，到锁紧或耗尽尝试为止。这一节只统计着陆，前面的转阀与返航另作完整任务验证。

1. **选择控制倍率**。学习融合固定后，使用种子 300–311，合成相机，风扰 1.0。倍率 1.0、1.6、2.25 分别有 19、22、24 次首次锁紧，每组 24 次。选定 2.25 再测试。
2. **合成观测**。种子 100–123，在 0.6 和 1.2 下对照六种配置，576 次。另跑 72 次低风扰原版对照，GNSS、baseline、funnel 最终锁紧分别为 0、10、13 次，每组 24 次。
3. **渲染观测**。种子 220–227，风扰 1.0，使用上游工业场景的 RTX 相机和标记检测，共 96 次。这里和合成观测的风扰、测试种子不同。

六组对照都在相同偏移下跑两种视觉链路。proposed_rpi 以 4 Hz 更新、延迟 0.45 s，proposed 以 15 Hz 更新、延迟 0.05 s。下表合并两种链路，每格依次为 **首次锁紧数 / 允许复飞后的锁紧数 / 触地偏差中位数（mm）**。偏差包含未锁紧的样本。

| 定位 | 下降倍率 | 合成 0.6，48 次 | 合成 1.2，48 次 | RTX 1.0，16 次 |
| --- | ---: | ---: | ---: | ---: |
| 原版 | 1 | 32 / 44 / 26.25 | 21 / 37 / 30.99 | 11 / 15 / 26.30 |
| 原版 | 2.25 | 32 / 41 / 33.86 | 27 / 38 / 27.42 | 8 / 14 / 23.01 |
| 固定融合 | 1 | 48 / 48 / 15.18 | 40 / 46 / 20.99 | 16 / 16 / 9.24 |
| 学习融合 | 1 | 47 / 48 / 15.50 | 41 / 48 / 19.38 | 16 / 16 / 12.19 |
| 固定融合 | 2.25 | 47 / 48 / 9.70 | 48 / 48 / 11.09 | 16 / 16 / **3.58** |
| 学习融合 | 2.25 | 48 / 48 / **8.64** | 48 / 48 / **10.80** | 16 / 16 / 3.71 |

**只加快下降时的水平响应，效果不稳定。** 使用原版定位时，强风组首次锁紧多 6 次，渲染组少 3 次。加入速度积分与相机融合后，学习融合加 2.25 倍控制在强风组比原版多 27 次首次锁紧，增加 56.25 个百分点。按种子成对重采样 20,000 次得到 95% 区间 [41.67, 70.83] 个百分点。

**学习增益的额外收益有限。** 固定融合与学习融合都用速度积分和相机锚点，只改变更新增益。控制倍率同为 2.25 时，两者在强风和渲染场景首次锁紧数相同。低风扰时学习融合多一次，配对差区间包含零。渲染组只有八个起点，全部通过不代表无失败风险。若重视部署简单，固定融合值得保留。若要研究坏点和漂移，学习组提供了可复现的[训练与消融](docs/training.md)。

[逐次结果](release/docking/landings.csv) · [按视觉链路拆分](release/docking/summary.csv) · [配对变化与区间](release/docking/contrast.csv) · [统计实现](experiment/contrast.py) · [训练曲线](release/learning.png)

## 在空目录配置

使用有 Docker 权限的 Linux x86-64 机器、Bash 和能让容器访问显卡的 NVIDIA 驱动与容器运行时。用下面的命令在容器中拉取仓库、构建和测试。宿主无需安装 Git、Python、CUDA 工具包或仿真器。首次配置时需要网络和足够的存储空间。所有命令在同一终端执行，默认选宿主第 0 块 GPU，也可以把 `CF_GPUS` 改成 `device=GPU-…` 指定 UUID。

~~~bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" -w /work \
  alpine/git@sha256:9715cfe170c5ace9f686bf65e325bca30296b8ad7ba20a910e4db2df17a224d5 \
  clone --depth 1 --single-branch --branch official-avm-twin https://github.com/superboySB/crazyflow.git official-avm-twin
cd official-avm-twin
export CF_GPUS=device=0
~~~

完整任务使用 [NVIDIA Isaac Lab](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-lab) 3.0.0-beta2 中的 Isaac Sim 6.0.1 和 PhysX。请先阅读 [NVIDIA 的容器运行条件和许可](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/installation/install_container.html)，接受条款后才设置下方变量。[启动器](scripts/kit.sh) 同时核对镜像摘要和本地镜像 ID。镜像体积较大，建议为镜像、着色器缓存和实验结果预留 100 GB 以上。RTX 离屏渲染需要容器能访问图形驱动。首次启动会编译着色器，可耗时数分钟。

~~~bash
export ACCEPT_EULA=Y
./dani setup
CF_DEVICE=cpu ./dani setup-jax
./dani test
~~~

[上游版本](scripts/fetch.sh) 固定到提交。工作区内的写入集中在 `outputs/`。Isaac 命令的当前目录是容器的 `/work/outputs/runs`，仓库根目录为 `/work`。复测时给新实验换输出名，避免覆盖。GUI 模式需要本机可用的 X11 或 XWayland 显示与授权，可提前设置 `DISPLAY`、`XAUTHORITY`。无桌面服务器可直接运行离屏命令。

### 1. 先检查原版

~~~bash
./dani smoke
./dani camera
./dani original --strategy proposed --vision render --env industrial --wind 1.0 --seed 3 --out original-1.0-s3.json
~~~

冒烟测试应显示夹具下落后夹住管道。相机测试验证渲染和标记检测。完整任务从夹具已锁紧的出发管开始。查看 `outputs/runs/original-1.0-s3.json` 的 result、events、frames 和 fixes。应同时检查 locked、valve_turned_rad、released 及最后的 DONE。推理使用上游原有控制器和状态机，`./dani native` 还可执行其余 [官方脚本](https://github.com/SasaKuruppuarachchi/avm-twin/tree/d75b931306b56dc7ea1d87928de3380aa9c00042/scripts)。

### 2. 使用发布的融合权重

~~~bash
./dani evaluate --strategy proposed --vision render --env industrial --wind 1.0 --seed 3 --out evaluate-1.0-s3.json
CF_BANDWIDTH=2.25 ./dani evaluate --strategy proposed --vision render --env industrial --wind 1.0 --seed 3 --out high-1.0-s3.json
CF_BANDWIDTH=2.25 ./dani evaluate --strategy proposed --vision render --env industrial --wind 1.2 --seed 9 --out high-1.2-s9.json
CF_DEVICE=cpu ./dani python -m experiment.mission
~~~

命令按表格顺序复现实验。只看推荐配置可单独运行第二行。默认权重是 `/work/release/selected.npz`。用 `CF_GAIN=original` 选择纯上游，用 `CF_GAIN=constant` 选择固定增益 0.35。设 `CF_GAIN=control CF_BANDWIDTH=2.25` 可单独改变下降时控制增益，沿用原定位器。控制倍率默认为 1.0，仅测试 proposed 系列的变化。最后一行将四份摘要和时间序列写入 `outputs/curves`，同种子对照图依据第一节的原版数据和本节三份记录生成。

### 3. 打开 GUI 与重录

~~~bash
CF_GAIN=original ./dani gui --vision render --env industrial --seed 3 --wind 1.0
CF_BANDWIDTH=2.25 ./dani gui --vision render --env industrial --seed 3 --wind 1.0
./dani movie --seed 3 --subframes 2 --out full-rtx
CF_MOVIE_WIND=1.0 CF_BANDWIDTH=2.25 ./dani movie --seed 3 --subframes 2 --clips wide,touchdown,valve,release --out gust-rtx
./dani movie --flip --subframes 2 --out flip-rtx
~~~

前两行需要桌面，其余命令可离屏运行。录像保存在 `outputs/runs`。上游脚本默认风扰 0.3。[入口](experiment/official.py) 允许将同一风扰参数传给录像器。包含 onboard 时保留 1920 × 1080，原版机载标记叠加使用固定尺寸。

### 4. 评测、训练和分析

~~~bash
CF_GAIN=original ./dani benchmark --vision synthetic --strategies proposed_rpi,proposed --n 2 --seed0 100 --wind 0.6 --out small.json
./dani compare
CF_DEVICE=cpu ./dani python -m experiment.landing
CF_DEVICE=cpu ./dani python -m experiment.contrast --input outputs/docking/landings.csv
CF_DEVICE=cpu ./dani python -m experiment.mission --plot-only --root release/missions
./dani tensorboard release
~~~

[完整对照](scripts/compare.sh) 会依次执行调参集、合成观测测试和 RTX 相机测试。各次启动独立的仿真进程，可耗时数小时。第三行可在已有原始结果上重算 `outputs/docking` 表格。第四行重算按种子配对的首次锁紧差异。第五行可直接从发布的 CSV 绘制任务对比图。访问 [TensorBoard](http://127.0.0.1:6006)，按 Ctrl+C 退出。查看 [BPTT 配方、并行环境数与消融](docs/training.md) 可从头复现 18 次训练。


## 独立的 Crazyflie 辨识工具

保留了 CrazyFlow 的源码、模型文件和 [cf21B_500 测量与参数辨识教程](docs/identification.md)。若只做辨识，只需 Docker 和 CPU。参数表供 Crazyflie 的辨识和回放使用，本页的上游任务使用原有机体。下面的命令会检查默认表并列出从测量开始的步骤。

~~~bash
CF_DEVICE=cpu ./dani setup-jax
./dani calibrate
./dani identify --help
~~~

[JAX 构建文件](.devcontainer/Dockerfile) · [CPU 依赖](requirements-cpu.lock) · [GPU 依赖](requirements-gpu.lock) · [CrazyFlow 许可](LICENSE)
