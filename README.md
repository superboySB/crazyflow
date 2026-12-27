# UMI-on-Air · 空中机械臂在阵风下能否完成操作

[上游工程](https://github.com/LeCAR-Lab/UMI-on-Air/tree/4830a3e2eeb6c23dcc08b418d83cc20b7c4881c8) · [本分支的训练复现与力通道验证](docs/training.md) · [权重](release/selected.npz) · [原始参数辨识教程](docs/identification.md)

**14 组有风试验中，原版完成 8 组，学习补偿完成 11 组，固定增益完成 12 组。** 这些数字允许有限次重启。若只想复现成功率最高的配置，先试 `CF_OBSERVER=fixed ./dani evaluate`。学习补偿在单独的估力测试中误差更低。

[![阀门任务的相机画面和末端误差](release/videos/valve-eadp.png)](release/videos/valve-eadp.mp4)

上图来自原始 EADP 有风试验。点击图片查看 MP4。左侧是根据同一次执行的机体和机械臂状态渲染的外部视角，右上角是策略实际看到的腕部图像，右下角是执行后末端到指令位置的距离。录像没有加速。浏览器若不直接播放，可点击 GitHub 文件页的下载按钮。

| 任务 | 操作方式 | 结果与限制 |
| --- | --- | --- |
| [插销原始腕部相机](release/videos/original-peg.mp4) | 无风，纯扩散 | [22.38 s 完成](release/videos/original-peg.csv)。开始执行前有 33 次 MPC 重启，未固定复现种子 |
| [柜门原始腕部相机](release/videos/clean-cabinet-1003.mp4) | 无风，EADP，种子 1003 | [23.70 s 完成](release/videos/clean-cabinet-1003.csv)。未重启 |
| [阀门双视角](release/videos/valve-eadp.mp4) | 有风，EADP，种子 7291 | [23.62 s 完成](release/videos/valve-eadp.json)。未重启 |
| [阀门补偿后双视角](release/videos/valve-compensated.mp4) | 有风，EADP 加补偿，种子 7291 | [24.32 s 完成](release/videos/valve-compensated.json)。未重启 |
| [柜门补偿后双视角](release/videos/cabinet-compensated.mp4) | 有风，EADP 加补偿，种子 7291 | [21.22 s 完成](release/videos/cabinet-compensated.json)。未重启 |
| [插销补偿后双视角](release/videos/peg-compensated.mp4) | 有风，纯扩散加补偿，种子 7291 | [15.80 s 完成](release/videos/peg-compensated.json)。一次零步重启 |
| [插销三路同步对照](release/videos/peg-comparison.mp4) | 有风，纯扩散，种子 7291 | 三次试验均有一次零步重启。原版 50 s 未完成，固定增益 16.02 s 完成，学习补偿 15.80 s 完成 |

前六段展示单次成功轨迹，最后一段同步播放三路腕部相机，提前完成的画面会停在最后一帧。前两次来自接入轨迹记录器之前的原版冒烟测试，仅保留了官方腕部录像和指标。重启后的成功与首次尝试成功分开统计。

## 系统结构

~~~mermaid
flowchart LR
  camera[腕部图像与机器人观测] --> dp[官方扩散策略]
  dp -->|末端目标序列| mpc[原版 acados MPC]
  mpc -->|关节与力矩| mj[上游 MuJoCo 机体和任务]
  mpc -->|平动力| add[指令合成]
  gust[原版阵风] --> add
  add --> mj
  mj --> camera
  mj -->|截至当前的子树动量| filter[可选学习补偿器]
  add -.上一周期发出的指令.-> filter
  filter -->|减去外力估计| add
  data[随机扰动与接触脉冲序列] --> bptt[JAX 训练和验证]
  bptt -.冻结权重.-> filter
~~~

[原版入口](experiment/official.py) 保留发布的图像策略、采样、MPC 求解、机械臂、夹爪、奖励、重启判定和 GUI。新增部分只在选择 `evaluate` 时介入。它以动量差估计外扰，补偿三轴平动力。训练使用 JAX，在实际任务中用 NumPy 计算相同的门控函数。[单元测试](tests/test_experiment_observer.py) 逐步核对两种实现。没有重新训练上游的视觉编码器或扩散模型。

## 加补偿后，任务更容易完成吗

把**每个预先安排的种子与任务组合**作为一次试验。相同策略、任务、种子与原版风扰，对比原 MPC、固定增益 0.35 和学习的力补偿。固定与学习两组都使用过去的动量变化，差异见[补偿器](experiment/observer.py)。扩散策略保持冻结。每个试验最多 64 次尝试，原版 MPC 在开始控制前就重启也占一次。预算耗尽计失败。

| 策略 | 补偿 | 完成 / 计划 | 首次完成 / 计划 | 总尝试数 | 动作前 RMSE | 动作后距离 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| EADP | 无 | 5 / 9 | 3 / 9 | 204 | 3.03 mm | 5.44 mm |
| EADP | 固定 | 7 / 9 | 4 / 9 | 204 | 2.37 mm | 4.29 mm |
| EADP | 学习 | 6 / 9 | 3 / 9 | 204 | 2.32 mm | 4.15 mm |
| DP | 无 | 3 / 5 | 1 / 5 | 27 | 3.56 mm | 6.48 mm |
| DP | 固定 | 5 / 5 | 1 / 5 | 27 | 1.65 mm | 2.95 mm |
| DP | 学习 | 5 / 5 | 1 / 5 | 27 | 1.69 mm | 3.01 mm |

EADP 使用引导强度 1.5、一个引导步，三项任务各三个种子。DP 关闭引导，插销三个种子，柜门与阀门各一个。两种策略的任务构成不同。动作前一列采用原版逐步三轴均方根误差的时间平均。动作后取更新后末端与指令的三维欧氏距离平均。每个有成绩的回合权重相同，也计入执行后失败的回合。完全没有启动的回合没有误差值。两列有不同的计量方式，不能相减解释为一步校正量。

[![按种子列出的全部试验](release/trials.png)](release/pairs.csv)

- **补偿主要改善已经启动的操作。** 学习组与原版相比多完成三个插销试验。首次成功数都是 4 / 14。EADP 插销的 7291、8191 两个种子在第一条控制指令前耗尽预算，7409 也在 55 次零步重启后才飞起来。补偿器需要上一时刻的运动信息，解决不了启动失败。
- **小跟踪误差不能保证完成。** EADP 柜门种子 7409 上，原版与学习补偿分别为 4.21 和 2.23 mm，两者 60 s 都未完成。固定补偿约 2.60 mm，在 24.84 s 完成。接触和抓取还受姿态、时序与扩散指令影响。
- **离线估力与在线任务分开判断。** 15 个训练模型中，按验证集选择 2048 路、种子 17、第 15360 步的参数。在带噪与脉冲的独立序列上，学习补偿的力预测误差为 0.03579 N，固定增益为 0.18422 N。在原版闭环中，固定增益完成数更高。样本很小，不宜外推到任意环境、更多物体或实机。

[逐回合数据](release/pairs.csv) · [汇总实现](experiment/pairs.py) · [训练曲线](release/learning.png) · [原版力通道核验](release/impulse.json)

## 在空目录配置

使用有 Docker 权限的 Linux x86-64 机器、Bash 和能让容器访问显卡的 NVIDIA 驱动与容器运行时。用下面的命令在容器中拉取仓库、构建和测试。宿主无需安装 Git、Python、CUDA 工具包或仿真器。首次配置时需要网络和足够的存储空间。所有命令在同一终端执行，默认选宿主第 0 块 GPU，也可以把 `CF_GPUS` 改成 `device=GPU-…` 指定 UUID。

~~~bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" -w /work \
  alpine/git@sha256:9715cfe170c5ace9f686bf65e325bca30296b8ad7ba20a910e4db2df17a224d5 \
  clone --depth 1 --single-branch --branch official-umi-air https://github.com/superboySB/crazyflow.git official-umi-air
cd official-umi-air
export CF_GPUS=device=0
~~~

### 1. 准备两个容器环境

~~~bash
./dani setup
CF_DEVICE=cpu ./dani setup-jax
./dani test
./dani physics
~~~

[推理容器](.devcontainer/umi.Dockerfile) 使用 PyTorch 2.7.0、CUDA 12.8、MuJoCo 3.3.2、acados 0.5.1。建议预留至少 45 GB 存储。使用有 NVIDIA GPU 的机器，正式推理测试使用 16 GB 显存。另一个容器运行 JAX 与 TensorBoard。官方代码及权重在首次配置时分别从锁定的 [Git 提交](scripts/fetch.sh) 与 [Hugging Face 快照](https://huggingface.co/LeCAR-Lab/umi-on-air_checkpoints/tree/e9a551726c5c55f5d187706a0671151d95e9226e) 获取，不随本分支转发。请遵循上游使用条件。

实际下载的归档只有 cabinet、peg、valve 三份 [latest.ckpt](scripts/models.sha256)。未找到 pick 权重，因此没有对应的成功声明。下载中断可重跑 `./dani models`。仅使用来源可信、通过哈希校验的 checkpoint。推理容器禁用网络，完整权重已经含视觉编码器，启动时跳过 timm 额外的预训练下载。在容器临时目录内生成每次 MPC 求解所需的代码，各次运行互相隔离。

### 2. 先跑原版，再跑有风对照

~~~bash
CF_MAX_ATTEMPTS=64 ./dani original peg --guidance 0 --output_dir /outputs/runs/peg-demo
CF_SEED=1003 CF_MAX_ATTEMPTS=64 ./dani original cabinet --guidance 1.5 --guided_steps 1 --output_dir /outputs/runs/cabinet-demo

export CF_SEED=7291 CF_MAX_ATTEMPTS=64
./dani original valve --guidance 1.5 --guided_steps 1 --disturb --output_dir /outputs/runs/reference
./dani evaluate valve --guidance 1.5 --guided_steps 1 --disturb --output_dir /outputs/runs/compensated
CF_OBSERVER=fixed ./dani evaluate valve --guidance 1.5 --guided_steps 1 --disturb --output_dir /outputs/runs/fixed
~~~

上游在载入模型时会重新设置随机种子，设置 `CF_SEED` 后会在载入完成处同步 Python、NumPy 与 Torch 的种子。不给该变量时沿用上游流程。原版不设重启上限。示例在同一计划回合到达 64 次尝试后终止并报告失败。每次换一个输出目录，路径以容器内的 `/outputs` 开头，宿主侧对应仓库下的 `outputs`。

`episode_metrics.csv` 给出完成回合的成功标记，`attempts.json` 记录每次尝试的实际步数，包含零步重启。每个有执行动作的尝试都生成一个 `attempt-*.npz`，其中含时间、位姿、速度、指令、实际末端和奖励。用同一份权重重做实验时，渲染驱动、浮点误差、控制求解与重启顺序仍会造成差异。

### 3. GUI、离屏录像与整套对照

~~~bash
./dani movie valve outputs/runs/reference --caption 'Original EADP    /    Gusts    /    Seed 7291' --out outputs/videos/valve-eadp.mp4
./dani movie valve outputs/runs/compensated --caption 'Learned compensation    /    Gusts    /    Seed 7291' --out outputs/videos/valve-compensated.mp4
./dani evaluate peg --guidance 0 --disturb --output_dir /outputs/runs/peg-gust
./dani movie peg outputs/runs/peg-gust --caption "Diffusion and learned compensation    /    Gusts    /    Seed 7291" --out outputs/videos/peg-compensated.mp4
./dani evaluate cabinet --guidance 1.5 --guided_steps 1 --disturb --output_dir /outputs/runs/cabinet-gust
./dani movie cabinet outputs/runs/cabinet-gust --caption "Learned compensation    /    Gusts    /    Seed 7291" --out outputs/videos/cabinet-compensated.mp4
./dani gui valve --guidance 1.5 --guided_steps 1 --disturb
./dani paired
./dani compare
./dani tensorboard release
~~~

`gui` 使用原版第三人称查看器，需要 X11 或 XWayland、授权文件和可用显示。其余命令可以在无桌面服务器运行。普通推理在容器内启用 Xvfb 和 EGL。[离屏回放](experiment/movie.py) 每隔两个仿真步取一帧，将动作前腕部图像与前一步执行完的外部状态对齐，输出 25 fps。重启耗尽或无有效轨迹时无法录制，分析时仍计入失败。

[整套对照](scripts/paired.sh) 使用预设的任务、种子、干扰与引导配置，顺序运行 42 项，可能需要数小时。结果在 `outputs/pairs.csv`。若原始试验已完成，可直接 `CF_DEVICE=cpu ./dani python -m experiment.pairs` 重建汇总，用 `CF_DEVICE=cpu ./dani python -m experiment.plot_trials --input outputs/pairs.csv` 重画逐组结果。默认读取发布的权重。训练步骤和超参数见[训练手册](docs/training.md)。访问 [TensorBoard](http://127.0.0.1:6006) 查看 15 组日志，按 Ctrl+C 结束。

## 独立的 Crazyflie 辨识工具

保留了 CrazyFlow 的源码、模型文件和 [cf21B_500 测量与参数辨识教程](docs/identification.md)。若只做辨识，只需 Docker 和 CPU。参数表供 Crazyflie 的辨识和回放使用，本页的上游任务使用原有机体。下面的命令会检查默认表并列出从测量开始的步骤。

~~~bash
CF_DEVICE=cpu ./dani setup-jax
./dani calibrate
./dani identify --help
~~~

[JAX 构建文件](.devcontainer/Dockerfile) · [CPU 依赖](requirements-cpu.lock) · [GPU 依赖](requirements-gpu.lock) · [CrazyFlow 许可](LICENSE)
