# Flycrane · 三机协作悬停与载荷定姿

三架 Falcon 连接一个刚性负载。它们需要同时把载荷移到目标位置、转到指定姿态，在避免碰撞和越界的前提下保持飞行。分支使用[上游 Isaac Lab 环境](https://github.com/Aerial-Manipulation-Lab/MARL_cooperative_aerial_manipulation_ext/tree/8fd1868e1b28080aa9d6d93fc12b8ceec130cda6)、官方 MAPPO 训练器、原生 GUI 和电机动力学。CrazyFlow 提供统一的 Docker 命令、JAX 推理复核与离屏回放。所有结果均来自仿真。

[训练手册](docs/training.md) · [推理权重](release/models) · [逐组数据](release/summary.csv) · [原始测试轨迹](release/trials) · [独立参数辨识教程](docs/identification.md)

[![三架飞机把倾斜的载荷送至目标，右侧给出位置和姿态误差](release/videos/learned.png)](release/videos/learned.mp4)

点击上图查看 1.4 kg 任务。三根连接件分别对应三架飞机。绿色框表示目标位姿，黄色标记用于判断载荷朝向。右侧显示同次仿真的位置和姿态误差。若 GitHub 无法直接播放，点击文件页的下载按钮即可。

## 先看成功和失效的过程

[原生 Isaac Lab 录像](release/videos/isaac.mp4) 使用单环境、种子 86214、1.4 kg 与 4096 路搜索得到的反馈参数。仿真每秒 100 个控制步，原版录像器按 30 fps 封装 1000 帧，约 10 秒的操作播放约 33 秒。开头可能有渲染器初始化黑帧。单环境的目标序列与批量评测不同。另有[带积分的 2.0 kg 原版录像](release/videos/native-trimmed.mp4)。

下表按实测姿态以原速回放。所有影片都使用独立测试集，编号从 0 开始。同编号可配对比较，重置后的新回合没有拼接进视频。两个搜索规模的演示参数使用训练种子 43。

| 回放 | 质量 / 编号 | 末次位置和姿态误差 | 观察 |
| --- | --- | --- | --- |
| [原参数 MAPPO 短训](release/videos/orig.mp4) | 1.4 kg / 0 | 3.431 m，1.409 rad | 第 574 步提前终止 |
| [长训 MAPPO 2048 路](release/videos/fast.mp4) | 1.4 kg / 0 | 0.101 m，0.756 rad | 位置接近，姿态超差 |
| [长训 MAPPO 4096 路](release/videos/wide.mp4) | 1.4 kg / 0 | 0.084 m，0.273 rad | 本例达标，总体见下表 |
| [固定反馈](release/videos/geometric.mp4) | 1.4 kg / 0 | 0.144 m，0.244 rad | 存活并达标 |
| [2048 路交叉熵法](release/videos/medium.mp4) | 1.4 kg / 0 | 0.124 m，0.066 rad | 同目标下姿态误差下降 |
| [4096 路交叉熵法](release/videos/learned.mp4) | 1.4 kg / 0 | 0.126 m，0.046 rad | 同目标下姿态误差下降 |
| [轻载](release/videos/light.mp4) | 1.2 kg / 5 | 0.088 m，0.026 rad | 达到更严格的阈值 |
| [固定反馈重载](release/videos/heavy-miss.mp4) | 1.6 kg / 1 | 0.319 m，0.272 rad | 飞到上限，位置仍超差 |
| [4096 路重载](release/videos/heavy.mp4) | 1.6 kg / 1 | 0.137 m，0.063 rad | 相同目标和质量下达标 |

## 如何把位置误差继续降下来

**若只想部署这次测试中精度最高的配置，使用 [trimmed.json](release/models/trimmed.json)。** 这个控制器先按上游奖励搜索 12 个反馈参数，两秒后开始积分载荷位置误差。每架机独立运算，三机不交换隐藏状态。[控制器实现](experiment/control.py) · [独立验证与选参](release/integral/gains.csv)

第一轮搜索发现，三架机容易保持正确的负载角度，但载荷稳定后仍有十几厘米位置偏差。为此冻结展示用的 4096 路策略，加一个限幅积分项。在独立验证集上选定增益 1.8 后再使用新目标做下表试验。更严格的判据要求**飞完整局，且末次位置误差小于 10 cm、姿态误差小于 0.20 rad**。常规判据的阈值是 30 cm、0.40 rad。下表每组 1,024 个世界，两列中的左右数值依次对应原反馈与加积分后。

| 载荷 | 严格达标数 | 常规达标数 | 位置误差中位数 | 位置误差第 90 百分位 |
| --- | ---: | ---: | ---: | ---: |
| 0.8 kg | 273 → **996** | 1017 → 1015 | 129.894 → **0.240 mm** | 182.364 → 0.505 mm |
| 1.4 kg | 269 → **996** | 1016 → 1015 | 131.235 → **0.267 mm** | 184.575 → 0.552 mm |
| 2.0 kg | 261 → **995** | 1015 → 1014 | 132.541 → **0.421 mm** | 185.275 → 3.404 mm |

![修正前后的时序和末端位置误差分布](release/integral/precision.png)

左图只取有完整轨迹记录且两种控制器都飞到上限的配对世界，实线与阴影表示中位数和四分位区间。右图用全部 1,024 个起点，包含提前失败。距离轴为对数刻度。这里的亚毫米数字描述仿真中接近 20 s 时的终点，不能外推为整个飞行过程的精度或实机定位能力。

积分改善主要来自位置。1.4 kg 时，姿态误差中位数从 0.0640 rad 变为 0.0639 rad。积分在这三个负载下各少了 1 至 2 个飞完整局的世界。需要兼顾常规稳定率时请一并对照[未加积分的版本](release/models/design4096/best.json)。这组结论只针对一个冻结模型，另有三种子原始搜索试验用于判断并行规模的影响。

[完整表格](release/integral/comparison.csv) · [逐环境指标与轨迹](release/integral) · [同一目标加积分前](release/videos/plain-1.4.mp4) · [加积分后](release/videos/trimmed-1.4.mp4) · [2.0 kg 重载](release/videos/trimmed-2.0.mp4)

## 原版 MAPPO 和训练后的反馈控制

![三档负载，标准与严格两种判据](release/comparison.png)

每组 1,024 个独立世界。下表列出 1.4 kg 的主结果。交叉熵法（CEM）列出三个训练种子的均值，误差列为各训练种子的终点中位数再平均。此表不含后加的积分。提前结束的回合也计入分母和误差分布。

| 控制器 | 飞到上限 | 常规达标 | 严格达标 | 位置中位数 | 姿态中位数 | 平均回报 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原参数短训 | 0.00% | 0.00% | 0.00% | 3.919 m | 1.943 rad | 11.37 |
| MAPPO 2048 路 | 94.14% | 14.84% | 2.25% | 0.063 m | 1.052 rad | 63.81 |
| MAPPO 4096 路 | 95.51% | 10.64% | 0.88% | 0.062 m | 1.131 rad | 63.34 |
| 固定反馈 | 98.24% | 96.39% | 31.74% | 0.101 m | 0.195 rad | 72.85 |
| CEM 2048 路 | 98.96% | 98.96% | 29.52% | 0.127 m | 0.063 rad | 80.13 |
| CEM 4096 路 | 98.99% | 98.99% | 28.61% | 0.129 m | 0.069 rad | 80.05 |

**MAPPO 能稳定载荷的位置，姿态仍有较大偏差。** 两种并行度都在相同采样预算下长训。2048 路的验证回报在第 800 轮最高，4096 路在第 300 轮最高，继续训练到第 400 轮后回报略降。两者测试中位位置误差都在 6 cm 左右，姿态误差中位数都超过 1 rad。这解释了高存活和低达标同时出现的现象。表中的原版短训仅供核查启动与训练初期，上游完整训练预算更长。

**局部几何先验让定姿更容易，但也带来静差。** CEM 联合调节虚拟机位、限幅和反馈系数，常规达标率接近 99%。严格判据下，固定反馈在默认载荷上甚至略高于两组 CEM。针对这一问题，单独测试了上文的积分补偿。

[全部 28 组](release/summary.csv) · [训练种子均值及范围](release/comparison.csv) · [短训及 2048 路选模](release/selection.csv) · [4096 路选模](release/wide.csv) · [回放和命令](docs/videos.md)

## 如何读这次对照

每组控制器独立启动一个 Isaac Lab 进程。相同种子下，1,024 个世界中的目标按编号逐项核对。计分只到第一次终止或超时。原版默认回合长度 20 秒，实际第一次超时通常在第 1,999 个控制步。达到时间上限仍需满足末端误差要求。常规与严格两档都是本分支的末端联合指标。训练按[上游共享奖励](docs/training.md)更新参数。

两个调参后的 MAPPO 模型都用 209,715,200 个三机世界步，训练种子 17。短基线沿用原参数，运行 16,777,216 步。每次交叉熵法搜索用 78,643,200 个三机世界步，按同一预算对比两种并行数，分别跑三个训练种子。总计 908,066,816 个训练世界步，不计额外验证与测试。单次 MAPPO 训练和三次搜索的种子覆盖不同，训练时间窗、动作先验和优化目标也不同。不能由此推断 MAPPO、可微策略优化或反馈控制在其他任务上的排名。

![两类方法的训练和选模轨迹](release/learning.png)

## 负载变轻或加重时会怎样

在第二批目标上测试已经冻结的控制器。每种质量使用同一批 1,024 个目标。搜索组取三个训练种子的常规达标率均值。此处均未加积分。

| 控制器 | 0.8 kg | 1.4 kg | 2.0 kg |
| --- | ---: | ---: | ---: |
| 固定几何反馈 | 97.56% | 95.51% | 68.16% |
| 交叉熵法，2048 路 | 98.99% | 98.99% | 98.44% |
| 交叉熵法，4096 路 | 98.93% | 98.99% | 98.67% |

固定反馈在 2.0 kg 下仍有 990 局飞到时间上限，但只有 698 局末端达标。训练后的反馈参数降低了对质量偏移的敏感性。两种并行度的均值接近，当前三种子实验不足以证明扩大并行数带来普遍收益。

[21 组结果](release/stress.csv) · [目标与每局终点数据](release/stress.npz) · [重算程序](experiment/stress.py)

## 在空目录配置

使用有 Docker 权限的 Linux x86-64 机器、Bash 和能让容器访问显卡的 NVIDIA 驱动与容器运行时。用下面的命令在容器中拉取仓库、构建和测试。宿主无需安装 Git、Python、CUDA 工具包或仿真器。首次配置时需要网络和足够的存储空间。所有命令在同一终端执行，默认选宿主第 0 块 GPU，也可以把 `CF_GPUS` 改成 `device=GPU-…` 指定 UUID。

~~~bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" -w /work \
  alpine/git@sha256:9715cfe170c5ace9f686bf65e325bca30296b8ad7ba20a910e4db2df17a224d5 \
  clone --depth 1 --single-branch --branch official-flycrane https://github.com/superboySB/crazyflow.git official-flycrane
cd official-flycrane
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

### 1. 先跑原版

~~~bash
./dani original --num_envs 16 --max_iterations 2
./dani original --max_iterations 32 agent.agent.experiment.checkpoint_interval=2048 agent.agent.experiment.experiment_name=orig4k
~~~

第一行用 16 个环境验证 Torch、Warp、物理扩展和日志，第二行用 4096 个环境运行短基线。每一轮有 128 步。去掉轮次上限会使用官方配置中的 1,500,000 个控制步。检查 `outputs/runs/logs/skrl/mappo_flycrane_hover` 下的 TensorBoard 日志、params 和 checkpoints。若日志出现 PhysX 无法创建 CUDA context，先检查容器的显卡驱动映射。训练需要 GPU 物理后端。

### 2. 加载模型

~~~bash
CF_OUTPUT=integral CF_MASS=1.4 ./dani evaluate --seed 60419 --checkpoint /work/release/models/trimmed.json
CF_OUTPUT=reference ./dani evaluate --checkpoint /work/release/models/orig.pt
CF_OUTPUT=trained ./dani evaluate --checkpoint /work/release/models/fast.pt
CF_OUTPUT=more ./dani evaluate --checkpoint /work/release/models/wide.pt
CF_OUTPUT=feedback ./dani evaluate --checkpoint geometric
CF_OUTPUT=design ./dani evaluate --checkpoint /work/release/models/design2048/best.json
CF_OUTPUT=wide ./dani evaluate --checkpoint /work/release/models/design4096/best.json
~~~

第一行对应附加试验的种子 60419，其他行默认使用主试验的种子 86214。均使用 1024 个并行世界，运行 2000 个控制步。每次只统计首次回合。检查终端 RESULT 和 `outputs/runs/对应名称/summary.json`。支持用 `--num_envs 16` 快速检查接口。切换并行数会换一批起点。完整的逐环境数据在 trials.npz。用 `CF_MASS=1.2` 或 `CF_MASS=1.6` 设置上游的负载质量随机化事件，单位 kg。只加载可信的 PyTorch 检查点。

### 3. GUI、原生录像与离屏回放

~~~bash
./dani gui --num_envs 1 --checkpoint /work/release/models/trimmed.json --seed 60419
./dani gui --num_envs 1 --checkpoint /work/release/models/fast.pt --seed 86214
./dani gui --num_envs 1 --checkpoint /work/release/models/design2048/best.json --seed 86214
CF_FOCUS=1 CF_OUTPUT=single ./dani movie --num_envs 1 --checkpoint /work/release/models/design4096/best.json --seed 86214 --save_plots --video_length 1000
CF_FOCUS=1 CF_MASS=2.0 CF_OUTPUT=best-film ./dani movie --num_envs 1 --checkpoint /work/release/models/trimmed.json --seed 60419 --save_plots --video_length 1998
CF_DEVICE=cpu ./dani replay release/trials/design4096-1.4/trials.npz --env 0 --caption 'CEM    /    1.40 kg' --out outputs/replay.mp4
~~~

GUI 运行原生 Isaac Lab 查看器，关闭窗口可退出。原生录制需要 RTX 图形支持，视频和图表在 `outputs/runs/single` 与 `outputs/runs/best-film` 下。全部影片与逐条命令见[录像索引](docs/videos.md)。最后一行只需 CPU，利用先前保存的姿态复核单个回合。每份评测保存前 12 个世界的载荷和三架飞机位置及四元数。回放用简化几何重绘挂点、杆、旋翼和机身，绿色框标记指令目标。按 100 Hz 的实测序列每四步取一帧，25 fps 回放。仿真完全由上游 PhysX 完成。为避免自动重置产生瞬移，影片省略最后一个可能已经重置的姿态。

### 4. 训练、选模与测试

在新工作目录开始整套训练，避免把同名旧日志混入验证。三个命令可以分开运行。完整重训包含短基线、两种并行度的长训和各三个种子的参数搜索，需要大显存和较长时间。每条命令使用同一块允许访问的 GPU。

~~~bash
./dani matrix train
./dani matrix select
./dani matrix evaluate local
~~~

不需要重训时，可单独执行 `./dani matrix evaluate release`。一次完整评测包含 28 组 1024 世界的实验。对同一组实验重新运行前请归档 `outputs/runs`，以免混用结果。[脚本](scripts/matrix.sh) 按原始策略名称和相同测试种子组织运行。输出的原版与调参版策略保留共享 actor、观测归一化统计，无 critic 或优化器。用官方训练器继续训练应读取自己训练目录中的完整检查点。

~~~bash
CF_DEVICE=cpu ./dani report
CF_DEVICE=cpu ./dani curves
CF_DEVICE=cpu ./dani comparison
./dani tensorboard release
~~~

上面三条 CPU 命令可从随附数据重新计算汇总和训练曲线，无需运行 Isaac。访问 [TensorBoard](http://127.0.0.1:6006) 查看三次 MAPPO 和六次搜索记录。用 Ctrl+C 退出。

用以下命令重做附加评测。前两行从发布的反馈参数重新启动物理仿真，最后一行直接从已记录的轨迹绘图。详见[训练及选模手册](docs/training.md)。

~~~bash
./dani matrix stress
./dani matrix integral
CF_DEVICE=cpu ./dani python -m experiment.precision
~~~

## 任务边界与计算复核

[上游扩展](https://github.com/Aerial-Manipulation-Lab/MARL_cooperative_aerial_manipulation_ext/tree/8fd1868e1b28080aa9d6d93fc12b8ceec130cda6) 使用 Isaac Lab 3.0 DirectMARLEnv 中的悬停任务和指定的 [skrl 2.1 分支](https://github.com/jackzeng-robotics/skrl/tree/9312964e41f7a2b6c9a086bd59470ef52d2b1a07)。本页只评估三机协作的载荷定位和定姿，未将旧 ManagerBased 环境的飞越和轨迹跟踪混入成绩。

~~~mermaid
flowchart TD
    A[随机初态与载荷目标] --> P[Isaac Lab 3.0 / PhysX]
    P --> O[本机状态、编号、负载姿态与目标误差]
    O --> H[每机三帧历史，135 维]
    P -.训练时全局状态 84 维.-> V[集中式价值网络]
    H --> F[共享 MAPPO actor]
    V -.优势估计.-> F
    O --> K[可选的几何反馈]
    C[交叉熵法搜索] -.每代更新 12 个参数.-> K
    F --> U[每架机三轴加速度与两个角速度指令]
    K --> U
    U --> L[上游几何控制、INDI 和电机模型]
    L --> P
    P --> R[共享奖励、碰撞与飞行边界]
    R -.-> C
    R -.-> V
~~~

负载的期望位置 x、y 在 ±1 m 内，z 在 0.5 至 1.5 m。期望滚转和俯仰各在 ±45° 以内，偏航覆盖整圈。每个世界有三架 Falcon、三个连接件和一个负载。物理步长 1/300 s，控制频率 100 Hz。ACCBR 接口、原版几何控制、增量非线性动态逆、旋翼力与力矩、传感器、奖励和终止条件均保持上游定义。

[推理适配器](experiment/play.py) 先验证原版 play.py 的文件哈希，在内存中适配 skrl 的评测模式与 act 参数，保留原版的均值动作选择。首次评测重置显式使用请求的随机种子，并读取实际载荷刚体质量。关闭环境前缓存环境数，避免批量评测错误进入单机绘图路径。观测和状态分别传给上游调用，actor 只读取观测。另一个接口允许在同一动作层使用轻量控制器。训练由原版 train.py 完成，未改动上游源文件。

[独立 JAX 核对](experiment/parity.py) 从实际评测采集三架飞机各 16 个世界的前 64 步观测与动作。针对神经策略复算观测标准化、五层仿射和 ELU。几何策略则对 45 维最新观测复算相同的反馈律。此检查验证的是从观测到确定性动作的对应关系。它不能单独证明两个仿真器物理等价。

五组探针各包含 3072 条观测与五维动作。原参数、2048 路和 4096 路 MAPPO 的 JAX 最大绝对差分别为 1.90×10⁻⁷、5.07×10⁻⁷、3.73×10⁻⁷。两组搜索反馈的最大绝对差分别为 1.67×10⁻⁶、2.74×10⁻⁶。运行 `./dani test` 会核对全部五组、采样预算、选模表、分数和积分试验中记录的位姿。

~~~bash
CF_DEVICE=cpu ./dani python -m experiment.parity release/trials/fast-1.4/probe.npz
CF_DEVICE=cpu ./dani python -m experiment.parity release/trials/design4096-1.4/probe.npz --controller release/models/design4096/best.json
~~~


## 独立的 Crazyflie 辨识工具

保留了 CrazyFlow 的源码、模型文件和 [cf21B_500 测量与参数辨识教程](docs/identification.md)。若只做辨识，只需 Docker 和 CPU。参数表供 Crazyflie 的辨识和回放使用，本页的上游任务使用原有机体。下面的命令会检查默认表并列出从测量开始的步骤。

~~~bash
CF_DEVICE=cpu ./dani setup-jax
./dani calibrate
./dani identify --help
~~~

[JAX 构建文件](.devcontainer/Dockerfile) · [CPU 依赖](requirements-cpu.lock) · [GPU 依赖](requirements-gpu.lock) · [CrazyFlow 许可](LICENSE)
