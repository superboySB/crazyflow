# Crazyflow 钻缝 · 单目 RGB、roll 和 pitch

在暗室里穿过发光矩形窄缝。机体碰撞盒 **140 × 140 × 40 mm**，净口 **263.53 × 55 mm**，居中且对齐时上下各余 **7.5 mm**。训练、回放与测试使用同一套 Crazyflow cf21B_500 动力学。以下结果均为仿真。

**发布方法是用 JAX 可微仿真做时间反向传播（BPTT），训练带记忆的 GRU 策略。** 每 40 ms 读单目 RGB、roll 和 pitch，结合自身记忆输出 4 维控制指令。固定的视觉前端提取灯框图像矩，首帧选定一个 GRU。进门、穿越、飞离都由它控制，无需深度、VIO 或过门后的接管程序。

**推荐优先试姿态 + 总推力。** 在四组新场景种子、每个区间 4096 场的配对复测中，±65° 均匀抽样时，基础姿态策略通过 **3720/4096（90.82%）**，基础角速度策略通过 **3678/4096（89.79%）**。限定在 60–65° 时，补训后的姿态策略为 **75.73%**，角速度为 **73.22%**。两种控制都能完成大倾角机动，现有结果不支持角速度普遍更准。

| 要做的事 | 选择的权重 | 说明 |
|---|---|---|
| 复现 ±65° 的基础姿态成绩 | [comparison.npz](assets/comparison.npz) | 原生 MuJoCo RGB，90.82% |
| 重点测试 60° 以上的门 | [refined-attitude.npz](assets/refined-attitude.npz) | 65–70° 从 56.91% 提高到 63.06% |
| 需要直接输出机体系角速度 | [policy.npz](assets/policy.npz) 或 [refined-rate.npz](assets/refined-rate.npz) | 65–70° 补训后从 57.37% 提高到 62.18% |

为了复现原有命令，省略 `--checkpoint` 仍加载基础角速度模型 `assets/policy.npz`。推荐的姿态模型请显式指定。**只测 60° 以上时，两种控制均未达到 90%。**

[过缝后的控制](#过缝后的控制) · [配置](#配置) · [状态与动作](#状态与动作) · [推理](#推理) · [GUI](#gui) · [训练目标](#训练目标) · [训练](#训练) · [评测](#评测) · [控制方式对比](#控制方式对比) · [参数辨识](#参数辨识) · [云端同步](#云端同步)

![三个连续种子的 MuJoCo 外视与同步机载 RGB](assets/media/demo.gif)

[同步回放](assets/media/demo.mp4) · [仅机载 RGB](assets/media/demo-rgb.mp4) · [无损观测与动作](assets/media/demo-rgb.npz) · [演示权重](assets/policy.npz) · [大倾角实验](docs/steep.md) · [算法对照](docs/experiments.md) · [参数辨识](docs/identification.md)

## 过缝后的控制

**全程由同一策略闭环控制，直到 1.28 s 回合结束。** 右侧是策略实际收到的 RGB。灯框出画后，8 个视觉特征归零，GRU 仍根据当前 roll、pitch、上一条指令和记忆逐帧生成新动作。没有切换到光流悬停、手控、轨迹跟踪或保底控制。这里的端到端指从观测到飞行指令的连续闭环。图像处理、姿态与角速度控制环、四电机混控均为固定算法。

左侧是[闭环算完后的回放](zuanfeng/play.py)，虚线仅显示参考轨迹。下面是半速演示选用的三次成功飞行，均用基础角速度模型。按 150 Hz 检查旋转碰撞盒，最后一次与门板重叠的下一步记为完全离门。**黑屏可能早于完全离门**，两者分开统计。

| 种子 | 门倾角 | 最小净空 | 首个全黑帧 | 完全离门 | 离门后新决策 | 结束时前向速度 |
|---|---:|---:|---:|---:|---:|---:|
| 32 | +62.87° | 1.31 mm | 0.600 s | 0.620 s | 16 | 1.40 m/s |
| 33 | +63.48° | 3.55 mm | 0.680 s | 0.733 s | 13 | 1.13 m/s |
| 34 | −62.50° | 1.07 mm | 0.600 s | 0.640 s | 16 | 1.53 m/s |

三次共 96 次决策，49 次全黑，其中 45 次在完全离门后。每段视频最后定格 0.6 s，仿真结束时飞机仍在前飞。任务只验证穿越和短时飞离，未训练或验证长期定点悬停。[逐帧复核动作和动力学](#用原始录像复算动作) · [批量成功率](#控制方式对比)

## 配置

在 Linux 上使用 Git、Bash 和 Docker。CPU 可以运行已有模型、MuJoCo 相机、GUI 和测试。单卡训练另需宿主机已有的 NVIDIA 驱动和 NVIDIA Container Toolkit。Python、JAX、MuJoCo 和其他运行依赖均在容器中。以下命令在仓库根目录执行。

### 取得代码并构建

```bash
git clone --branch dani-zuanfeng --single-branch https://github.com/superboySB/crazyflow.git
cd crazyflow
./gap build
./gap python -c 'import jax, mujoco; print(jax.__version__, mujoco.__version__, jax.devices())'
sha256sum assets/policy.npz assets/comparison.npz
```

镜像为 `crazyflow:dani-zuanfeng`，固定 Python 3.12、JAX 0.12.0.1 和 MuJoCo 4.0.0，详见 [Dockerfile](docker/crazyflow.Dockerfile)、[CPU 依赖](requirements-cpu.lock) 和 [CUDA 12 依赖](requirements-gpu.lock)。默认 CPU 和 OSMesa。脚本将工程只读挂载到 `/work`，容器内的 `/work/outputs` 对应本地可写的 `outputs/`。**每次训练或评测请选一个新输出目录**，复跑时改名即可。

| 基础发布权重 | SHA-256 |
|---|---|
| [角速度](assets/policy.npz) | `efacea74ff3b136fcd222062c59fe63c0ee761bdda9f6f88134765a8e3166803` |
| [姿态](assets/comparison.npz) | `9703982a669664c78f0e44ca8bd1d3b99510fabe2826fadcc63d1c803899d093` |

### 单卡检查

```bash
GPU=0 ./gap python -c 'import jax; print(jax.devices()); assert len(jax.devices()) == 1 and jax.default_backend() == "gpu"'
```

`GPU` 指宿主机上的卡号。容器只能看到这一张卡，所以腾讯上指定 `GPU=7` 后仍会看到 `CudaDevice(id=0)`。完整训练和参数辨识需要本地 Git 历史。浅克隆缺少祖先提交时先运行 `git fetch --unshallow`。直接运行发布模型无需提取祖先权重。

## 状态与动作

### 策略看到了什么

每条飞行流独立维护记忆。外部只传入 **一帧 RGB 和两个姿态角**。训练用 [JAX 可微相机](zuanfeng/vision.py)生成 `float32[60,80,3]`，GUI 和原生验收用 [MuJoCo](zuanfeng/camera.py) 渲染 `uint8[480,640,3]`，水平视场均为 120°。相机前置 30 mm。前端用青色灯条的加权像素计算图像矩。原生图像中能看全灯框时拟合四条边并重映射到训练网格，近处或部分出画时使用校准后的原图矩。

以下按 Python 下标列出 [GRU 输入](zuanfeng/policy.py) `obs[14]`。前 8 维是视觉，接着 2 维是姿态，最后 4 维来自策略自身。

| 下标 | 维数 | 含义与变换 |
|---|---:|---|
| `0:2` | 2 | 灯框亮度质心，向左、向上为正，按焦距归一后乘 3 |
| `2:4` | 2 | 质心除以表观半径，各自截到 [−4, 4] |
| `4` | 1 | 表观半径乘 4，反映灯框在图中占多大 |
| `5:7` | 2 | 二阶中心矩的差和交叉项，编码长轴方向及细长程度 |
| `7` | 1 | 可见性置信度，亮像素落在图像边界越多，数值越低 |
| `8:10` | 2 | 当前机身 roll、pitch，弧度乘 3 |
| `10:14` | 4 | 上一条指令减中性指令后逐维缩放。姿态用 (3, 3, 3, 3)，角速度用 (0.3, 0.3, 3, 3) |

<details>
<summary>8 个图像矩的数值定义</summary>

RGB 先归一到 [0, 1]。令 `w = max(0, 0.45G + 0.55B − 0.50R − 0.015)`，`μ` 为加权质心，`C` 为加权协方差，训练网格在两条对角线上扣除模糊方差。`D = max(Cyy + Czz, 0.0005)`，`ρ = 1.51√D`，`b` 为边界像素所占的权重比例。

```text
min(1, Σw / 4) × [3μy, 3μz, clip(μy/ρ, −4, 4), clip(μz/ρ, −4, 4),
                  4ρ, 0.91(Cyy − Czz)/D, 1.82Cyz/D, max(0, 1 − 5b)]
```

全黑直接输出 8 个零。原图矩分支另按表观尺寸校准，和重映射分支在近处平滑混合。灯条几何先验及标定见[相机说明](docs/task.md#机载图像)和 [`encode`、`calibrate`](zuanfeng/deploy.py)。

</details>

### 记忆和动作

每个权重包有 4 个分段训练的 GRU。首帧用图像矩和 roll、pitch 估计门的绝对倾角，按 **35°、50°、59°** 切为 0–3 号，边界取较高一段。估计小于 35° 或首帧不可靠时选 0 号。之后锁定选择，直到下一次 `reset()`。NumPy 只执行选中的网络，JAX 批量计算后逐环境选取相应结果。

每个网络有 90,020 个参数。计算顺序为 `14 → 线性 128 → GRU 96 → 线性 96 + ELU → 拼接 obs 后 6 维得到 102 → 线性 128 + ELU → 线性 4 + tanh`。重置时 96 维隐状态清零，上一条指令设为 `(0, 0, 0, 0.549138)`，故首帧动作历史为零。JAX 的 97 维记忆数组末位单独保存所选网络编号。

| 输出下标 | 姿态模式 `attitude-multi` | 角速度模式 `rate-multi` |
|---|---|---|
| `0` | 目标 roll，rad | 目标机体角速度 p，rad/s |
| `1` | 目标 pitch，rad | 目标机体角速度 q，rad/s |
| `2` | 目标机体角速度 r，±2π/3 rad/s | 同左 |
| `3` | 归一化总推力 `(1 + tanh输出)/2`，范围 [0, 1] | 同左 |

前两维按所选网络缩放。姿态 0 号限幅 ±50°，1–3 号 ±80°，接口统一用弧度。角速度 0 号限幅 ±6 rad/s，1–3 号 ±10 rad/s。推力 1 对应混控前名义总推力约 0.7753 N。[底层控制器](zuanfeng/physics.py)在姿态模式下先将角度误差转换为 p、q 目标，两种模式共用陀螺仪反馈的角速度环和混控。每个 40 ms 决策周期有 6 个物理步，前 4 步沿用上一条指令，后 2 步执行新指令，模拟 26.7 ms 延迟。

### 仿真器保存的状态

[物理状态](zuanfeng/task.py)每步 17 维，世界系原点在门心，x 朝前、y 朝左、z 朝上。策略只从中取得 roll、pitch 和渲染图像，不读取位置、速度、偏航、角速度、转速、门真值、过门标记或时间索引。

| 状态下标 | 维数 | 物理量 |
|---|---:|---|
| `0:3` | 3 | 世界系位置 x、y、z，m |
| `3:7` | 4 | 机体系到世界系的单位四元数，顺序 x、y、z、w |
| `7:10` | 3 | 世界系线速度，m/s |
| `10:13` | 3 | 机体系角速度 p、q、r，rad/s |
| `13:17` | 4 | 四个电机的实际转速，RPM |

场景另存门倾角、净口半宽和半高，以及每物理步 5 维扰动（力矩倍率、推力效率、三轴风加速度）。[轨迹优化器](zuanfeng/reference.py)生成 33 个时刻的 10 维参考，依次为位置 3、速度 3、roll 和 pitch 2、偏航角速度 1、推力比例 1。训练跟踪项只用前 8 维。GUI 画出参考位置，部署推理无需规划器。

## 推理

先运行两组各 32 场的闭环检查。MuJoCo 每 40 ms 生成一帧 640 × 480 的原始 RGB，独立 NumPy 策略产生动作，Crazyflow 推进 6 个物理步。

```bash
for model in policy comparison; do
  ./gap evaluate --camera mujoco --actor numpy --checkpoint "assets/$model.npz" \
    --episodes 32 --batch 16 --seed 123 --min-roll 60 --max-roll 65
done
```

在本次构建中，两条命令依次报告 `rate-multi` 通过 20/32、`attitude-multi` 通过 24/32。这是小样本流程检查，推荐选择依据见[控制方式对比](#控制方式对比)。

用 `policy.rate` 区分[两种动作接口](#记忆和动作)。以下示例的 `frame` 是一帧 `uint8[480,640,3]` RGB，两个角度以弧度计。每条飞行流使用独立实例，只在开始新飞行时调用 `reset()`，黑帧照常调用 `predict()`。只复制 [deploy.py](zuanfeng/deploy.py) 和 NPZ 到已有 NumPy 的独立环境时，改用 `from deploy import RGBPolicy` 即可。

```python
from zuanfeng.deploy import RGBPolicy

policy = RGBPolicy("assets/comparison.npz")  # 推荐姿态模型
policy.reset()
# 每次收到相机帧和对应的姿态角
command = policy.predict(frame, roll, pitch)
```

### 用原始录像复算动作

仓库附带演示的[无损记录](assets/media/demo-rgb.npz)，构建镜像后可直接复算，无需先录视频。使用与演示相同的角速度权重。`--output` 只创建新文件，重跑时可省略该参数只看误差。

```bash
./gap python -m zuanfeng.predict --checkpoint assets/policy.npz \
  --input assets/media/demo-rgb.npz --check --output outputs/actions.npz
```

[NumPy 复算](zuanfeng/predict.py)仅使用 `rgb` 和 `roll_pitch`，按 `decision=0` 重置记忆。`--check` 在推理完成后比对记录的 JAX 指令。96 次决策中 p、q、r 和推力的最大绝对差依次为 9.23×10⁻⁵、4.21×10⁻⁵、1.97×10⁻⁶ 和 8.58×10⁻⁶。换权重时应重新闭环评估，离线录像无法反映新动作改变后的视野。

<details>
<summary>验证离门时间、黑帧动作和实际执行的 576 个物理步</summary>

在默认 CPU 容器内接着执行。先按原种子重跑 [GUI 的闭环计算](zuanfeng/evaluate.py)，再仅用录像指令、相同初态和扰动推进动力学。最后逐步核对状态，并打印种子、全黑帧数、完全离门时刻、离门后新决策数和这些决策的逐维最大复算误差。

```bash
./gap python -c '
import jax
import numpy as np
from zuanfeng import evaluate, physics as ph, task
from zuanfeng.camera import physics_step

demo = np.load("assets/media/demo-rgb.npz")
predicted = np.load("outputs/actions.npz")["action"]
policy = evaluate.load_policy("assets/policy.npz")
for seed in (32, 33, 34):
    rows = demo["seed"] == seed
    actions = demo["action"][rows]
    f = evaluate.replay(policy, seed, min_roll=60, max_roll=65)
    assert f["success"]
    s = task.sample(jax.random.key(seed), 1, min_roll=60, max_roll=65)
    x, prev = s.initial, ph.NEUTRAL[None, :]
    states = []
    for u, d in zip(actions, s.disturbances, strict=True):
        x, ticks = physics_step(x, prev, u[None, :], d, rate=True)
        states.extend(np.asarray(ticks[:, 0]))
        prev = u[None, :]
    np.testing.assert_allclose(states, f["ticks"], rtol=1e-5, atol=1e-6)
    overlap, _ = task.geometry(f["ticks"], f["roll"], f["half"])
    exit_tick = np.flatnonzero(overlap)[-1] + 2  # ticks[0] 是第 1 步
    after = demo["decision"][rows] * ph.TICKS >= exit_tick
    black = ~demo["rgb"][rows].any(axis=(1, 2, 3))
    assert after.any() and black[after].all()
    err = np.abs(predicted[rows] - actions)[after].max(axis=0)
    assert err.max() < 1e-4
    print(seed, black.sum(), round(exit_tick * ph.H, 3), after.sum(), err)
'
```

本次复核每个物理步的 17 维状态均与回放一致，离门后的最大指令差低于 0.00006。不同硬件或渲染器可能产生数值偏差。

</details>

## GUI

### 重新录制演示

以下命令可在无显示器环境运行。复算新录像时将上文的 `--input` 换成 `outputs/demo-rgb.npz`，并另选一个输出文件名。

```bash
./gap play --checkpoint assets/policy.npz --seed 32 --episodes 3 --min-roll 60 --max-roll 65 \
  --speed 0.5 --fps 25 --record outputs/demo.mp4
```

### 交互回放

无需显示器即可生成 `outputs/gap.png`。交互窗口需要 X11 或 XWayland，`./gap` 转发当前显示会话。

```bash
./gap play --headless --seed 32 --min-roll 60 --max-roll 65
./gap play --seed 32 --min-roll 60 --max-roll 65
./gap play --checkpoint assets/comparison.npz --seed 33 --min-roll 60 --max-roll 65
./gap play --checkpoint assets/refined-attitude.npz --seed 33 --min-roll 60 --max-roll 65
./gap play --seed 32 --height 0.055 --roll 64 --offset 0.06 -0.04 --camera gate
```

| 操作 | 功能 |
|---|---|
| R、N | 切换到下一个随机种子、切换自动换场 |
| A / D、W / S | 门滚转减 / 加 5°，净高加 / 减 1 mm |
| I / K、J / L | 起点上 / 下、左 / 右移动 5 cm |
| 空格、← / →、G、退格 | 暂停、逐物理步、跳至穿越位置、重播 |
| C、F、T、B | 循环视角、跟随视角、切换轨迹、切换碰撞盒 |
| 左拖、右拖、滚轮、拖时间线 | 旋转、平移、缩放、定位回放 |
| − / =、Esc | 减速 / 加速、退出 |

改动场景会重新计算闭环轨迹。发生碰撞时回放停在首次接触处。录制同时写出 `demo.mp4`、`demo.gif`、`demo-rgb.mp4` 和 `demo-rgb.npz`。两个视频共享帧时钟与结束停留。NPZ 包含每次决策的无损 RGB、机体 roll/pitch、动作、种子、时间戳和视频帧映射，适合复查推理。MP4 有损编码会改变细小亮线，复算动作请用 NPZ。

## 训练目标

**奖励如何定义？** 发布权重用 BPTT 直接最小化整段飞行的标量损失，越小越好。若按回报理解，就是取该损失的负数。训练不依赖逐步的成功奖励或价值网络。PPO、两阶段 PPO 蒸馏、SuperMimic、SuperTrack 是[对照实验](docs/experiments.md)。角速度路线还在 BPTT 之前用旧姿态模型监督初始化，详见[指令转换](zuanfeng/convert.py)。

[一次训练更新](zuanfeng/train.py)并行采样 B 条飞行，展开 32 次决策，得到决策代价 `cost[32,B]` 和物理状态 `ticks[32,6,B,17]`。每条轨迹产生一个标量损失，组成向量 `L[B]`，对批内均值反向传播。仿真真值用于生成传感器数据和参考轨迹、推进动力学、计算损失和评分。训练时相机光心越过门平面后渲染黑帧，策略继续运行。[反向传播](zuanfeng/rollout.py)在机心到达门前 27 cm 后截断相机位姿梯度，前向观测和其余控制、动力学计算继续到第 32 步。

| 损失部分 | 每次取哪些量 | 要达到的效果 |
|---|---|---|
| 接近门框 | 机体前轴在世界横向的投影 1 维 | 门前约 0.6 m 时保持相机朝向门面 |
| 穿越对齐 | 前速 1、门内偏移 2、短轴速度 1、机体两轴在门短轴上的投影 2、实际 p 和 q 2 | 过门时靠近门心、机身对齐，减少短轴漂移和继续翻滚 |
| 净空 | 与门板重叠时，宽、窄两轴剩余净空取较小值，得到 1 维有符号距离 | 重点惩罚旋转碰撞盒最接近门框的时刻 |
| 全程跟踪与平滑 | 每决策的位置误差 3、速度误差 3、姿态角误差 2、指令差 4、实际角速度 3，另有门系位置 3 | 用合成轨迹引导接近和飞离，抑制突变 |
| 高度和终点进度 | 全程最低世界高度 1、末步前向位置 1 | 软惩罚机心低于门心 1.22 m 或终点未超出门面 0.40 m |

飞过门后仍有跟踪、平滑、高度和终点损失，训练没有在过门时截断。**验收按几何判定**，要求机体进入门面区域，末步机心越过门面 0.25 m，全程无碰撞、无触地且状态有限。训练的 0.40 m 给验收留有余量。两者都没有要求末速度为零。

<details>
<summary>展开最终四段及大倾角补训的完整损失公式和系数</summary>

两种动作接口各段最后一次训练都用 [`crossing_loss`](zuanfeng/train.py)，从 [`speed4`](config/training.toml) 继承默认值，再由[分段脚本](scripts/steep.sh)或[补训脚本](scripts/refine.sh)覆盖。角速度中间阶段 `he2` 曾用[九截面插值损失](zuanfeng/passage.py)。下表只描述打包前各段的最后一次训练。

**物理步代价**使用门坐标系。`(x,y,z)` 分别沿门的前向、宽轴和窄轴，`Z` 是世界竖直位置，均以门心为原点。速度分量用同一门系。令 `R` 和 `Rw` 分别为机体到门系、机体到世界系的旋转矩阵，下标从 0 开始。距离用 m，时间用 s，角度用 rad。下式中的系数名对应下表。

```text
E = vpen·(vx_actual − vx)² + rates·(p² + q²) + lat·y² + center·z²
    + angle·(R[2,0]² + R[2,1]²) + speed·vz²
N = softmax(−0.5·(x / 0.05)²)
A = softmax(−0.5·((x + 0.60) / 0.32)²)
d = (reserve − 净空) / 0.005       仅在机体与门板重叠时使用，其他步为 −200
W = softmax(d / 0.115)
```

三个 softmax 沿每条轨迹的 192 个物理步归一化，权重本身停止梯度。`N` 集中在门面，`A` 集中在接近段，`W` 强调净空最小的时刻。

**决策代价**由 [`task.cost`](zuanfeng/task.py) 在第 t 次决策的 6 个物理步结束后计算，t 从 1 到 32。`ep, ev, ea` 是相对该时刻参考的位置、速度和 roll/pitch 误差。`Δu` 是与上一条指令的差，`ω` 是机体实际三轴角速度。第 20 次决策对应参考轨迹的 0.8 s 名义过门时刻。

```text
C = 16‖ep‖² + 0.12‖ev‖² + 0.6‖ea‖² + 0.06‖Δu‖² + 0.001‖ω‖²
    + exp(−0.5·((t − 20)/1.8)²)·(320z² + 12y² + 12x² + 1.2‖ea‖²)
```

**整条轨迹的损失**将物理步代价加权求和，决策代价取平均。大误差用对数压缩，再加高度和进度损失。`θ` 为训练场景的真实门倾角。

```text
J = Σ(N·E) + heading·Σ(A·Rw[1,0]²)
    + clearance·Σ(W·[0.115·softplus(d / 0.115)]²) + tracking·mean(C)
g = 1 + edge·[(θ / (π/6))² − 1/3]
L = g·delta·log1p(J / delta)
    + recovery·[log1p(max(0, −1.22 − min(Z))²) + log1p(max(0, 0.40 − x_end)²)]
```

| 参数 | 0 号 | 1 号 | 2 号 | 3 号基础 | 3 号补训 |
|---|---:|---:|---:|---:|---:|
| 训练倾角绝对值 | 0–39° | 34–56° | 47–61° | 59–67° | 60–71° |
| `vx` 目标前速，m/s | 3.12 | 3.15 | 2.99 | 2.87 | 2.94 |
| `vpen` | 0.11 | 0.14 | 0.089 | 0.077 | 0.075 |
| `rates` | 0.010 | 0.009 | 0.006 | 0.005 | 0.004 |
| `lat` | 17 | 22 | 27 | 26 | 28 |
| `center` | 3200 | 3200 | 2400 | 1900 | 2100 |
| `angle` | 20 | 21 | 14 | 12 | 11 |
| `speed` | 4.2 | 4.1 | 2.85 | 2.3 | 2.15 |
| `heading` 对应 `--heading-penalty` | 1 | 1.15 | 1.6 | 1.75 | 1.8 |
| `clearance` | 0.20 | 0.18 | 0.21 | 0.23 | 0.23 |
| `reserve` 目标净空，m | 0.0025 | 0.0026 | 0.0018 | 0.0015 | 0.00145 |
| `tracking` | 0.001 | 0.00045 | 0.00018 | 0.000095 | 0.00005 |
| `delta` | 0.086 | 0.165 | 0.082 | 0.069 | 0.063 |
| `edge` | 0.38 | 0 | 0 | 0 | 0 |
| `recovery` | 0.30 | 0.35 | 0.30 | 0.30 | 0.33 |

各段采样净高 53.5–55.5 mm、扰动强度 0.94–1.24，训练范围有交叠。使用 Adam、全局梯度范数裁剪 1.0、余弦学习率和 0.972 的权重指数移动平均。验证时按 0.80 × 标准成功率 + 0.13 × 极限成功率 + 0.02 × 参考成功率 + 0.05 × 强扰动成功率选模，角速度模式额外减去 0.00001 × 标准场景平均决策代价。

</details>

## 训练

### 先做 100 轮短训

发布包包含四个分段 GRU。先拆出第 0 个单模型，确认梯度、日志和保存流程。短训只检查流程。

```bash
./gap python -m zuanfeng.bundle --extract assets/policy.npz --index 0 --output outputs/low.npz
GPU=0 ./gap train --init outputs/low.npz --stage speed5 --max-roll 35 \
  --batch 512 --lr .000012 --steps 100 --interval 25 --output outputs/short
./gap evaluate --checkpoint outputs/short/best.npz --episodes 32 --batch 16 --seed 123
```

### 复训两套完整策略

```bash
GPU=0 ./gap steep rate outputs/rate
GPU=0 ./gap steep attitude outputs/attitude
```

两条命令可以单独执行。每条使用一张 GPU。首次运行从祖先 `82a54e2` 提取原 ±30° 姿态模型到 `outputs/attitude.npz` 并校验 SHA-256。角速度路线先用旧姿态策略产生的内环角速度目标做监督转换。两条路线都经过五个基础阶段、分段补训和打包，输出分别为 `outputs/rate/policy.npz`、`outputs/attitude/policy.npz`。

| 流程 | 训练范围和输出 | 复现依据 |
|---|---|---|
| 五阶段基础训练 | 由 ±40° 逐段扩展到 ±50°，输出 `base/05/best.npz` | [基础脚本](scripts/curriculum.sh)、[参数](config/training.toml) |
| 分段补训 | 角速度和姿态分别训练，首帧按 35°、50°、59° 切分 | [专项脚本](scripts/steep.sh)、[实际训练参数和最佳轮次](docs/stages.csv) |
| 打包与验证 | 每段使用验证集选出的 `best.npz`，打包为一份模型 | [打包代码](zuanfeng/bundle.py)、[实验记录](docs/steep.md) |

已有对应基础模型时可直接指定第三个参数，例如 `GPU=0 ./gap steep rate outputs/rate-next outputs/rate/base/05/best.npz`。不同 GPU 型号和规约顺序会影响训练轨迹。核对下表请使用固定权重，自己训练的权重应单独验收。

```bash
# 直接使用复训输出，比较两种控制
for mode in rate attitude; do
  ./gap evaluate --camera mujoco --checkpoint "outputs/$mode/policy.npz" \
    --episodes 1024 --batch 32 --seed 9187301 --min-roll 60 --max-roll 65 \
    --output "outputs/eval-$mode"
done
./gap play --checkpoint outputs/rate/policy.npz --seed 32 --min-roll 60 --max-roll 65
```

### 训练曲线

```bash
./gap tensorboard
# 在另一终端查看自己的训练
TB_PORT=6007 ./gap tensorboard --logdir outputs/rate
```

![两种控制模式基础五阶段的验证曲线](assets/media/validation.png)

图中是前五阶段的验证结果。[TensorBoard 事件](assets/tensorboard/)还保留了专项训练的验证点。打开 `http://127.0.0.1:6006` 查看 `validation/success`（55 mm）、`validation/limit`（50 mm）、`validation/reference`（67.69 mm）、`validation/gust`（1.5 倍扰动）。每段目录有 `config.json`、`curve.jsonl`、`best.json`、`best.npz` 和 `last.npz`。分段日程与优化参数分别见[基础训练脚本](scripts/curriculum.sh)、[大角度脚本](scripts/steep.sh)和[训练配置](config/training.toml)。不同 GPU 和规约顺序可能导致训练轨迹分化，复核成功率请使用固定权重。

保留旧的九阶段训练入口 `GPU=0 ./gap train --recipe --output outputs/legacy`。它从 `dcaa066` 的宽缝 RGB 学生开始，依次训练 adapt、clearance、alignment、refine、speed1–5，生成旧式 ±30° 姿态策略。旧配方的结果和并行数消融可用 `git show 82a54e2:README.md` 查看。

### 复现 60–71° 补训

只更新两套策略中第 3 号 GRU，其他三个 GRU 和首帧分段条件完全一致。分别在腾讯 7 号卡和本地 RTX 4070 Ti SUPER 上训练角速度和姿态，每个进程只用单卡。两次实验都使用 512 个环境、4200 轮、种子 1207、相同损失和数据分布。每套新增 68,812,800 次仿真决策。验证集均选中第 4100 轮。使用 [refine.sh](scripts/refine.sh) 可从仓库基础发布权重独立复现。

```bash
GPU=0 scripts/refine.sh rate outputs/refit-rate
GPU=0 scripts/refine.sh attitude outputs/refit-attitude
./gap play --checkpoint outputs/refit-attitude/policy.npz --seed 33 --min-roll 60 --max-roll 65
```

无需重训即可加载下列完整策略包。用 `--checkpoint` 指定相应文件即可切换推理、GUI 或评测模型。

| 补训权重 | SHA-256 |
|---|---|
| [角速度](assets/refined-rate.npz) | `e5c6263dac1d5e894c52405050f3ccee79221a5c3ce0e69cc0443b00b8da1462` |
| [姿态](assets/refined-attitude.npz) | `4507212b58e86fc039dcd096c44c531d4817364804cce31f0b375402866ba501` |

## 评测

统一使用 55 mm 净高、默认扰动强度 1、机身水平且初始航向对准门面。开口绕前向轴旋转，`--min-roll` 和 `--max-roll` 指定门倾角绝对值，左右倾斜等概率。±65° 包含从水平到 65° 的样本，60–65° 只包含最小倾角为 60° 的样本。飞行时间 1.28 s，起点在门前 1.5 ± 0.15 m，已有 2 ± 0.2 m/s 前速。每个 150 Hz 子步检查完整旋转碰撞盒。必须穿过门、全程无碰撞或触地、状态有限且终点越过门面 0.25 m。所有失败都计入分母。详见[几何、动力学、域随机化与传感器](docs/task.md)。

### 单项检查和整组验收

```bash
# 对应下方单种子表中的角速度 60–65° 行
./gap evaluate --camera mujoco --actor jax --checkpoint assets/policy.npz \
  --episodes 1024 --batch 32 --seed 9187301 --min-roll 60 --max-roll 65 \
  --output outputs/check-60-65

# 基础发布权重的完整 32 项验收
GPU=0 scripts/accept.sh outputs/acceptance

# 基础发布权重的四种子配对复测
scripts/accept.sh outputs/repeats repeat

# 补训权重的四种子配对复测
RATE_CHECKPOINT=assets/refined-rate.npz ATTITUDE_CHECKPOINT=assets/refined-attitude.npz \
  scripts/accept.sh outputs/refined-repeats repeat

# 使用自己复训的两套模型，分别替换两个路径
RATE_CHECKPOINT=outputs/rate/policy.npz ATTITUDE_CHECKPOINT=outputs/attitude/policy.npz \
  scripts/accept.sh outputs/my-repeats repeat
```

[验收脚本](scripts/accept.sh)默认串行运行 CPU 相机。完整验收中的两项可微相机测试使用 `GPU` 指定的设备。`repeat` 只使用 CPU。大机器可设置 `EVAL_JOBS=2` 至 `32`，每个并发任务分配 8 个逻辑 CPU，要求从 0 起连续可用。腾讯 256 线程主机可运行 `EVAL_JOBS=24 scripts/accept.sh outputs/parallel repeat`。

每次评估保存 `metrics.json` 和 `episodes.npz`，前者含模型哈希和汇总，后者含逐场结果。检查 `control`、`sha256`、`episodes`、`success` 和 `rate`。同一组对照必须使用相同种子和 batch。可在已有复测结果上单独运行 `./gap python -m zuanfeng.paired outputs/repeats`，校验分组、权重哈希和逐场倾角，并重新生成 `paired.csv`。

## 控制方式对比

在四个新的场景种子（30117、30119、30121、30123）上复测，每个区间、每种策略各 4096 场，每个种子 1024 场。两个版本共享每一场的门、起点、速度和扰动。基础版就是上方快速检查的两套权重。

| 门倾角绝对值 | 角速度基础版 | 姿态基础版 | 角速度补训后 | 姿态补训后 | 补训后角速度减姿态 | 补训后配对 p 值 |
|---|---:|---:|---:|---:|---:|---:|
| 0–60° | 90.92% | 92.04% | 90.82% | 91.97% | -1.15 个百分点 | 0.002966 |
| 0–65° | 89.79% | 90.82% | 89.97% | 90.53% | -0.56 个百分点 | 0.1698 |
| 60–65° | 73.56% | 75.68% | 73.22% | 75.73% | -2.51 个百分点 | 3.235e-05 |
| 65–70° | 57.37% | 56.91% | 62.18% | 63.06% | -0.88 个百分点 | 0.1717 |

[基础版逐种子结果](docs/paired.csv)和[补训后逐种子结果](docs/paired-refined.csv)给出各模型的通过次数、两种控制各自独有的成功次数、模型哈希和 95% Wilson 区间。[补训前后对比](docs/refit-gains.csv)在同一动作空间中逐场比较两版策略。

只比较两套最终闭环策略。两条路线的历史训练预算和初值有差异，新增补训才使用相同预算。四个种子改变评测场景，没有重新随机初始化并训练四次。多个区间共用初始状态和扰动，统计时只在同一区间内合并。表中为双侧精确 McNemar 检验的原始 p 值，未校正多重比较。结论限于本任务及这些权重，不能推断一个动作空间普遍更优。

60–65° 补训后，354 场仅姿态通过，251 场仅角速度通过，差 2.51 个百分点。65–70° 的补训收益更大，但两种补训模型之间只差 0.88 个百分点，证据不足以认定谁更好。若主要飞行范围是 ±65°，基础姿态模型的点估计略高于补训版。补训的主要收益在 65–70°，没有全面替代基础模型。

### 基础发布权重的单组结果

以下两表对应 `scripts/accept.sh outputs/acceptance` 的种子 9187301。原生相机使用 batch 32，快速 JAX 相机使用 batch 512。该组没有并入四种子表。

![两套控制在完整角度范围及分段上的成功率和 95% Wilson 区间](assets/media/acceptance.png)

| 门倾角绝对值 | 角速度 + 推力 | 姿态 + 推力 | 仅角速度通过 | 仅姿态通过 |
|---|---:|---:|---:|---:|
| 0–30° | 983/1024（96.00%） | 996/1024（97.27%） | 4 | 17 |
| 0–50° | 955/1024（93.26%） | 954/1024（93.16%） | 28 | 27 |
| 0–60° | 943/1024（92.09%） | 934/1024（91.21%） | 33 | 24 |
| 0–65° | 923/1024（90.14%） | 927/1024（90.53%） | 31 | 35 |
| 0–70° | 904/1024（88.28%） | 902/1024（88.09%） | 35 | 33 |
| 30–40° | 924/1024（90.23%） | 946/1024（92.38%） | 22 | 44 |
| 40–50° | 896/1024（87.50%） | 890/1024（86.91%） | 46 | 40 |
| 50–60° | 837/1024（81.74%） | 824/1024（80.47%） | 65 | 52 |
| 60–65° | 772/1024（75.39%） | 767/1024（74.90%） | 73 | 68 |
| 65–70° | 609/1024（59.47%） | 594/1024（58.01%） | 105 | 90 |

同一行两份固定权重使用完全相同的场景。最后两列是只有其中一份权重通过的回合数。下表使用相同的 ±60° 抽样范围。

| 评测 | 追加参数 | 角速度 + 推力 | 姿态 + 推力 |
|---|---|---:|---:|
| MuJoCo，独立 NumPy 策略 | `--actor numpy` | 942/1024（91.99%） | 934/1024（91.21%） |
| 全程遮挡 RGB | `--blind` | 0/512（0.00%） | 0/512（0.00%） |
| 门高 50 mm | `--height .05` | 361/512（70.51%） | 365/512（71.29%） |
| 扰动提高 50% | `--domain 1.5` | 326/512（63.67%） | 318/512（62.11%） |
| 初始朝向误差 ±5° | `--heading-jitter 5` | 340/512（66.41%） | 352/512（68.75%） |
| 可微相机，JAX 策略 | `--camera jax` | 15011/16384（91.62%） | 15099/16384（92.16%） |

[完整验收汇总](docs/acceptance.csv)包含两份权重的哈希、碰撞、净空和过门误差。独立 NumPy 推理和 JAX 推理的运算顺序不同，闭环结果会有小幅差别。应把可微相机结果与全分辨率验收分开看。

60–65° 的角速度验收中有 223 场短轴出界。105 场的机心偏移和姿态误差单独看都在容许范围内，叠加后发生碰撞。更多分析见[长短轴碰撞分类](docs/steep.md#失败时碰到哪条边)。

指令范围会影响穿越。冻结早期的大倾角策略，将 p、q 目标从 ±10 rad/s 截回 ±6 rad/s，60–65° 从 352/512 降至 214/512。姿态目标从 ±80° 截回 ±50°，同一段从 340/512 降至 14/512。两个模型都利用了扩大的指令范围，截断试验不能预测小限幅从头训练的上限。详见[成对限幅实验](docs/steep.md)。

这些是静止门暗室仿真结果。尚未验证自然光、多目标、镜头畸变、实机噪声或实飞。任务不含起飞、主动找门和刹停。

## 为什么使用 BPTT

用相同的约 5243 万次仿真决策从头训练角速度 RGB 策略，±40° 范围内 BPTT 通过 86/512，PPO 教师蒸馏通过 25/512，SuperTrack 通过 16/512，非对称 PPO 通过 1/512，SuperMimic 通过 0/512。换用同一份历史策略转换初值，初值通过 241/512，等预算微调后的 BPTT、PPO、SuperMimic、SuperTrack 分别通过 442、220、150、46 次。主权重从旧姿态模型继续训练，额外利用历史训练预算。

[方法对照](docs/experiments.md)提供非对称 PPO、两阶段 PPO 与蒸馏、SuperMimic、SuperTrack 及 BPTT 的运行命令和结果。腾讯 7 号卡上，相同 85,196,800 次决策下，4096 个环境用时 134.5 s，1024 个环境用时 180.1 s。增加环境数缩短了总时间，但在相同采样预算下减少了优化次数，未提升本次大倾角成绩。完整流程主要用 512 或 1024 个环境。[方法依据](docs/task.md)说明高飞团队、UZH、Crazyflow research 分支和轨迹合成工作的作用。

## 参数辨识

```bash
./gap identify check
./gap identify init
```

在本地完整克隆中执行。前者运行回归测试和合成日志的拟合与验证，后者在 `outputs/measurements/` 生成测量模板，保留已有数据。[辨识教程](docs/identification.md)给出质量和惯量、质心 IMU、机械 RPM、旋翼升降速、推力及反扭矩曲线的测量和检查方法，以及如何只在容器中临时换表。本次没有新的实机数据，沿用原机体和动力参数。

## 云端同步

下文的 `scripts/cloud.sh push` 用 rsync 传输工作文件，不执行 Git 推送。云端同步使用已配置的 SSH 别名、两端的 rsync 和 Docker。默认目录是远端 `~/projects/dani-zuanfeng-rate`，可用 `GAP_SERVER`、`GAP_DIR` 修改。脚本同步代码、配置、模型、演示、测试与初始化权重，不传 Git 凭据或本地实验目录。拉取结果保存到本地 `outputs/zuanfeng/`。

```bash
scripts/cloud.sh push
ssh tencent-231 'cd projects/dani-zuanfeng-rate && ./gap build'
ssh tencent-231 'cd projects/dani-zuanfeng-rate && GPU=7 ./gap steep rate outputs/myrun'
ssh tencent-231 'cd projects/dani-zuanfeng-rate && ./gap evaluate --checkpoint outputs/myrun/policy.npz --camera mujoco --episodes 1024 --batch 32 --seed 9187301 --min-roll 60 --max-roll 65 --output outputs/test-myrun'
scripts/cloud.sh pull
./gap play --checkpoint outputs/zuanfeng/myrun/policy.npz --seed 32 --min-roll 60 --max-roll 65
```

若云端不能访问镜像源，且已有带相同 JAX、MuJoCo 和其他锁定依赖的运行镜像，可在云端目录内执行 `GAP_BASE=crazyflow:dani-zuanfeng scripts/offline.sh` 离线重建。全新服务器可在本地构建后用以下命令同步镜像。

```bash
docker save crazyflow:dani-zuanfeng | ssh tencent-231 docker load
```

## 测试

在容器内运行单元测试和带虚拟显示器的完整测试。后者包含真实 MuJoCo 相机、窗口交互、双路录像和独立 NumPy 控制器。

```bash
./gap test -q
./gap env MUJOCO_GL=glfw xvfb-run -a python -m pytest -p no:cacheprovider -q -m 'render or not render'
```

Crazyflow 核心沿用 [MIT 许可证](LICENSE)。
