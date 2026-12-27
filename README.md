# FLARE · 四旋翼吊载快速航点飞行

[结构图和任务定义](docs/design.md) · [全部结果与误差](docs/results.md) · [发布权重与 TensorBoard](release/) · [上游代码](https://github.com/BEI11HAI/Flare) · [论文](https://arxiv.org/abs/2508.09797)

红色飞行器带着粉色负载，按顺序接近蓝色目标。此处固定的 FLARE 版本公开了 **Scenario I · Agile Waypoint Passing**，本分支先运行官方策略，再从零训练五次 PPO。保留官方 Genesis、柔性吊绳 URDF、QuadXMixer、RSL-RL 和原生窗口，沿用 Crazyflow 项目的 Docker 工作流。负载投送和穿门未在该版源码中公开，不在实验范围内。

[![guard-2048 的 Genesis 仿真录像](docs/media/guard-2048-normal-0.gif)](docs/media/guard-2048-normal-0.mp4)

**同一条受扰航线**上，[官方预训练策略](docs/media/upstream-combined-3.mp4)在约 11 秒时结束，[鲁棒训练策略](docs/media/guard-2048-combined-3.mp4)飞完 15 秒，通过 25 个航点。在同一条无扰动航线上，两者都通过 24 个航点，绳角超过 75° 的步数分别为 26 和 0。

## 多场景演示

| 录像 | 航线 | 通过数 | 完赛 | 越限步数 | 峰值角 ° |
|---|---:|---:|---:|---:|---:|
| [base-2048 · 常规](docs/media/base-2048-normal-0.mp4) | 0 | 24 | 是 | 35 | 81.3 |
| [guard-2048 · 阵风 + 延迟](docs/media/guard-2048-combined-3.mp4) | 3 | 25 | 是 | 8 | 76.6 |
| [guard-2048 · 交替阵风](docs/media/guard-2048-gust-1.mp4) | 1 | 25 | 是 | 18 | 89.0 |
| [guard-2048 · 额外 10 ms 延迟](docs/media/guard-2048-lag-2.mp4) | 2 | 26 | 是 | 20 | 78.1 |
| [guard-2048 · 常规](docs/media/guard-2048-normal-0.mp4) | 0 | 24 | 是 | 0 | 71.4 |
| [guard-2048-s2 · 阵风 + 延迟](docs/media/guard-2048-s2-combined-3.mp4) | 3 | 24 | 是 | 14 | 79.2 |
| [upstream · 阵风 + 延迟](docs/media/upstream-combined-3.mp4) | 3 | 20 | 否 | 14 | 89.2 |
| [upstream · 常规](docs/media/upstream-normal-0.mp4) | 0 | 24 | 是 | 26 | 88.0 |

每个链接都指向本次实录的 MP4。[同目录](docs/media/)有每段视频对应的 JSON 和 100 Hz 遥测，文件以策略、工况和航线号命名。以下统计另用独立测试航线。

## 相同预算下，哪种策略飞得更稳

每种工况对每个策略使用相同的 128 条留出航线。每局最多 15 s，首次失败即停止计分，完赛指飞满 15 s。通过数由机体中心距目标小于 0.5 m 判定。每个训练组均为 800 轮、1.6384 亿物理步，合计 8.192 亿步。选模只用单独的 64 条常规验证航线。

| 策略 | 常规通过数 | 常规完赛率 | 阵风通过数 | 延迟通过数 | 叠加通过数 | 叠加完赛率 |
|---|---:|---:|---:|---:|---:|---:|
| upstream | 18.09 | 51.6% | 18.31 | 15.23 | 14.48 | 35.9% |
| base-2048 | 19.87 | 57.0% | 19.85 | 17.41 | 17.34 | 46.9% |
| [**guard-2048**](release/guard-2048/best.pt) | 24.68 | 93.0% | 24.41 | 22.40 | 22.53 | 79.7% |
| guard-2048-s2 | 23.09 | 85.9% | 22.99 | 21.64 | 21.30 | 75.0% |
| steady-2048 | 20.77 | 75.8% | 20.77 | 17.67 | 17.08 | 53.1% |
| steady-3200 | 19.46 | 71.1% | 19.19 | 17.05 | 17.59 | 59.4% |

[完整数据与解读](docs/results.md)包含逐组成本、跨种子波动、配对置信区间和 JAX 闭环复核。推荐权重为 [guard-2048](release/guard-2048/best.pt)，首页动图来自第一组鲁棒训练 `guard-2048`。**稳定通过更多航点的主要收益来自飞得更久。** 比较 `upstream` 和第一组 `guard-2048`，常规航线平均速度只从 2.66 变为 2.70 m/s，平均有效飞行时间从 10.87 增至 14.44 s。这里的“鲁棒”仅指仿真中的 0.32 N 交替外力和额外 10 ms 延迟，未进行实机试飞。

![四种工况下的航点通过数、完赛率和绳角](docs/robustness.png)

## 从空目录开始

宿主使用 Linux 和现有 Docker Engine。正式训练、官方原脚本需要可工作的 NVIDIA 驱动和 Docker GPU 透传。其余 Python、Git、CUDA 用户库、Genesis、编译器、Xvfb 和视频编码器都放在容器里。下面的命令不在宿主安装 Python 包。

### 1. 下载与构建

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/src" -w /src \
  alpine/git@sha256:9715cfe170c5ace9f686bf65e325bca30296b8ad7ba20a910e4db2df17a224d5 \
  clone --single-branch --branch official-flare \
  https://github.com/superboySB/crazyflow.git flare
cd flare
./flare setup
./flare test
```

下面所有实验均在容器内执行。首次构建要访问 GitHub、PyPI、PyTorch 和 Debian 软件源。Dockerfile 在镜像内按 [SHA-256](scripts/fetch.py) 获取 FLARE、Genesis 和 RSL-RL，版本和用途见[结构说明](docs/design.md)。GPU 镜像使用 PyTorch 2.7.0 的 CUDA 12.8 构建。默认只透传设备 0，例如在专用的第二张卡运行可以先执行 `export CF_GPUS=device=1`。

只有 CPU 时先执行 `export CF_DEVICE=cpu` 再运行 `./flare setup`。CPU 模式可运行测试、JAX 复核、录像、小规模训练和 `view`。官方脚本硬编码 CUDA，需使用 GPU 模式。切回时执行 `unset CF_DEVICE` 并重新构建 GPU 镜像。CLI 将工作树只读挂载为 `/work`，所有新数据写入本地 `outputs/`，镜像和默认缓存可重用。

### 2. 原版预训练推理与 Genesis GUI

```bash
./flare official
# 有本地 X11 桌面时，打开原始可交互窗口
FLARE_GUI=1 ./flare official
# 在原窗口中重跑并保留上游原始录制方式
FLARE_GUI=1 ./flare official --record
```

原版命令加载 `model_800.pt` 和随附配置，运行 [waypoint_passing_eval.py](https://github.com/BEI11HAI/Flare/blob/41f03b94f2f724205e5e24617010467aae2a3f98/waypoint_passing_eval.py)。默认在容器内由 Xvfb 承载真实 Genesis 窗口，物理仍在 GPU。虚拟窗口用 Mesa softpipe 和 2 Hz 刷新，避免软件光栅化拖慢仿真。需要更省时可用 `FLARE_SHADOW_SIZE=512 ./flare official`。第一次编译内核可能要数分钟。桌面模式使用已有 DISPLAY 和 Xauthority，未设置额外渲染选项时直接调用原脚本。

官方脚本用 15 × 60 得到 900 次循环，环境按 0.01 s 积分，实际推进 9 s。其 `--record` 使用 60 FPS 编码到 `outputs/reference/logs/s1_waypoint_passing/video.mp4`。软件渲染全分辨率的原始录像很慢，想看 15 s 等速与扰动实测可使用下一节的 `record`。

### 3. 用发布权重复核与录制

```bash
./flare parity
./flare twin
FLARE_GUI=1 ./flare view --name guard-2048 --scene normal --route 0
FLARE_GUI=1 ./flare view --name guard-2048 --scene combined --route 3 --jax
./flare evaluate --source release --output outputs/test
./flare parity --source release --test outputs/test --output outputs/check
./flare plot --source release --test outputs/test --output outputs/charts
```

`parity` 默认读已保存的 26 维状态、角速度和实际电机转速，独立运行 JAX 与官方策略并报告最大误差。`twin` 让 RSL 和 JAX 分别控制各自的飞行器，在原版 Genesis 中比较两秒内机体和载荷轨迹。`view --jax` 让 JAX 输出网络动作，再交给原始 FLARE 混控和动力学。无桌面时省略 `FLARE_GUI=1` 即可。正式评测一次把所有策略和四种工况放进同一批仿真。显存受限时可加 `--episodes 16` 做小样本检查，数值不对应正式报告。

```bash
CF_DEVICE=cpu ./flare record --name upstream --route 0
CF_DEVICE=cpu ./flare record --name upstream --scene combined --route 3
CF_DEVICE=cpu ./flare record --name base-2048 --route 0
CF_DEVICE=cpu ./flare record --name guard-2048 --scene normal --route 0 --preview
CF_DEVICE=cpu ./flare record --name guard-2048 --scene gust --route 1
CF_DEVICE=cpu ./flare record --name guard-2048 --scene lag --route 2
CF_DEVICE=cpu ./flare record --name guard-2048 --scene combined --route 3
CF_DEVICE=cpu ./flare record --name guard-2048-s2 --scene combined --route 3
```

默认生成 `outputs/films/` 下的 MP4、逐步 NPZ、JSON 摘要和静帧。`--preview` 另导出 GIF。录像使用同一套 Genesis 相机与 URDF 的 CPU 仿真，跟随相机以 25 FPS 每四个物理步取一帧。画面右侧是俯视轨迹和实时量，圆圈表示航点水平投影的 0.5 m 参考半径，实际到点看三维距离。底部曲线是绳角，黄线为 75°。发生失败时，在重置画面出现前停止。片长不同是任务本身的结果。CPU 与 GPU 并行轨迹可能存在数值偏差，影片与统计使用独立航线。

### 4. 先做小规模闭环检查

```bash
./flare train --profile official --envs 8 --steps 8 --iterations 4 \
  --interval 2 --output outputs/smoke/ppo
./flare evaluate --select outputs/smoke/ppo --episodes 2 --frames 96
./flare evaluate --source outputs/smoke --output outputs/smoke-test --episodes 2 --frames 96
./flare parity --source outputs/smoke --test outputs/smoke-test --output outputs/smoke-check
```

该流程只验证从随机初始化到选模、评测和复核的路径。第一次运行时 Taichi 可能先编译数十秒。请使用尚未创建的训练输出目录，防止不同试验的数据混在一起，重复运行可更换父目录。

### 5. 从零训练并在留出集选模

```bash
train_flare_experiment() {
  local name=$1
  local profile=$2
  local environments=$3
  local steps=$4
  local seed=${5:-1}
  ./flare train --profile "$profile" --seed "$seed" --envs "$environments" --steps "$steps" \
    --iterations 800 --interval 50 --output "outputs/runs/$name" &&
  ./flare evaluate --select "outputs/runs/$name"
}
train_flare_experiment base-2048   official 2048 100
train_flare_experiment steady-2048 steady   2048 100
train_flare_experiment guard-2048  guard    2048 100
train_flare_experiment steady-3200 steady   3200 64
train_flare_experiment guard-2048-s2 guard  2048 100 2

./flare evaluate --source outputs/runs --output outputs/retest
./flare parity --source outputs/runs --test outputs/retest --output outputs/replica
./flare plot --source outputs/runs --test outputs/retest --output outputs/replica
./flare tensorboard outputs/runs
```

每次训练固定 163,840,000 个物理环境步，初始、每 50 轮与第 800 轮共 17 个候选。每个组的最佳权重在 `outputs/runs/<组名>/best.pt`。检查 `selection.json` 可看到所有候选在验证航线的表现与最终选择的 SHA-256，`outputs/replica/summary.json` 给出各组最佳轮次及跨组的推荐名称。训练未从官方策略初始化。不同 GPU、驱动或并行顺序可能造成细小数值误差，进而影响长训结果。

要直接查看随仓库发布的日志，运行 `./flare tensorboard` 并打开 [127.0.0.1:6006](http://127.0.0.1:6006)。端口冲突可设 `TB_PORT=6007`。先看 `validation/passes`、`validation/survive` 与 `validation/score`，再看训练时的 `train/passing_rate`、`train/unsafe` 和 `train/sps`。后者只反映采样与学习速度。

## 参数辨识与相关分支

需要测量 Crazyflie 的质量、惯量、机械 RPM 或检查推力曲线时，请独立使用 [thu-simpleflight 的 cf21B_500 参数辨识教程](https://github.com/superboySB/crazyflow/blob/501f76dee47ab8256aae6e9238802f994d10c8dc/docs/identification.md)。该教程在对应分支根目录运行 `./dani setup`，第 6 节提供无需硬件的合成数据检查。

本分支按 FLARE 原版 URDF 和 QuadXMixer 训练与评测，不读取 Crazyflow 的 `vehicle.toml` 或 `controller.toml`。两者的机体、绳载结构、混控增益和电机模型不同，不能把辨识结果直接套用在这里。若想看同一仓库中使用 Crazyflie 动力学的多机任务，可参考 [双机排球](https://github.com/superboySB/crazyflow/tree/thu-volleybots) 和 [3v3 比赛](https://github.com/superboySB/crazyflow/tree/dani-hcsp)。
