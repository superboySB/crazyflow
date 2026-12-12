# Crazyflow 钻缝 · RGB、roll 和 pitch

**部署只需要单目 RGB、roll 和 pitch**。用 Crazyflow 原有的 cf21B_500 动力学飞过关灯环境里的发光矩形。机体碰撞盒 **140 × 140 × 40 mm**，门的净口 **263.53 × 55 mm**，完全居中时上下各余 **7.5 mm**。全部结果来自模拟器，使用 640 × 480 MuJoCo 机载 RGB 和完整默认扰动验收。

**默认模型用机体系角速度和总推力**，另附姿态控制权重。两者均用 BPTT 训练。

角速度策略在默认 ±30° 下通过 **983/1024（96.00%）**。范围放宽到 ±60° 后通过 **943/1024（92.09%）**，95% Wilson 区间为 90.28%–93.59%。在 ±65° 均匀抽样下，角速度通过 **923/1024（90.14%）**，姿态通过 **927/1024（90.53%）**。角速度在这组的 95% 区间为 88.16%–91.82%，点估计刚过 90%。

把门倾角限定在 **60–65°**，角速度通过 **772/1024（75.39%）**，姿态通过 **767/1024（74.90%）**。更陡的 65–70° 分别通过 609/1024（59.47%）和 594/1024（58.01%）。这两段都未达到 90%。

指令限幅会影响穿越。对冻结的大倾角策略，只将角速度截回 ±6 rad/s，60–65° 段从 352/512 降至 214/512。将姿态目标截回 ±50°，同一段从 340/512 降至 14/512。两种方式都能完成大倾角机动。对最终两套权重而言，60–65° 只有角速度能过的有 73 场，只有姿态能过的有 68 场，差距不足以说明角速度普遍更准。详情见[成对限幅实验](docs/steep.md)。

![三个连续种子的 MuJoCo 外视与同步机载 RGB](assets/media/demo.gif)

[同步回放](assets/media/demo.mp4) · [仅机载 RGB](assets/media/demo-rgb.mp4) · [主权重](assets/policy.npz) · [大倾角训练和分段结果](docs/steep.md) · [控制和算法对照](docs/experiments.md) · [cf21B_500 参数辨识教程](docs/identification.md)

左侧为带辅助线的外视，右侧为本次决策实际使用的机载图像。机载画面没有地面、辅助线或状态叠加。越过门框后画面会变黑。为了展示两个方向，从连续种子中挑选了 32、33、34。门倾角依次为 +62.87°、+63.48°、−62.50°，最小净空为 1.31、3.55、1.07 mm。演示半速播放，三次均为角速度控制，成功率见下方批量验收。

## 用 Docker 运行

从分支根目录执行。在 Linux 上使用 Bash 和 Docker。单卡训练还需已有的 NVIDIA 驱动和 NVIDIA Container Toolkit。镜像固定 Python 3.12、JAX 0.12.0.1、MuJoCo 4.0.0 及 [CPU](requirements-cpu.lock) 和 [CUDA 12](requirements-gpu.lock) 依赖。脚本将代码只读挂载到容器，输出放在可写的 `outputs/`。

```bash
./gap build
./gap evaluate --episodes 32 --batch 16
./gap play --headless --seed 32 --min-roll 60 --max-roll 65
./gap play --seed 32 --min-roll 60 --max-roll 65
```

默认用 CPU 和 OSMesa 离屏渲染，PNG 写到 `outputs/gap.png`。交互窗口需要 Linux 的 X11 或 XWayland。单卡训练前用 `GPU=0 ./gap python -c 'import jax; print(jax.devices())'` 检查容器只看到所选的卡。无需安装宿主机 Python 包。

### 交互与录制

```bash
./gap play --checkpoint assets/comparison.npz --seed 32 --min-roll 60 --max-roll 65
./gap play --seed 32 --height 0.055 --roll 64 --offset 0.06 -0.04 --camera gate
./gap play --seed 32 --episodes 3 --min-roll 60 --max-roll 65 --speed 0.5 --fps 25 --record outputs/demo.mp4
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

## 传感器与控制

策略每 40 ms 接收一张 `uint8[480,640,3]` RGB 图和弧度制 roll、pitch。它自行维护上一条指令和 96 维 GRU 记忆。没有深度、VIO、位置、线速度、偏航角、角速度、门姿、时间索引或参考轨迹输入。角速度内环使用陀螺仪反馈。

两套权重分别训练。每次重置后用首帧发光矩形的二阶图像矩和当前 roll、pitch [估计开口倾角](zuanfeng/deploy.py)，选定一个 GRU，整段飞行保持不变。首帧过暗或置信度过低时使用小角度模型。部署端每步只执行选中的 GRU，JAX 批量评估对各网络做矩阵运算后逐环境选取相应输出。分段边界和消融见[大倾角实验](docs/steep.md)。

| 权重 | `policy.control` | 头两个动作 | 后两个动作 |
|---|---|---|---|
| [角速度](assets/policy.npz) | `rate-multi` | 机体系 p、q，各 ±6 或 ±10 rad/s | 机体系 r（±120°/s，单位 rad/s）及归一化总推力（0–1） |
| [姿态](assets/comparison.npz) | `attitude-multi` | roll、pitch 目标角，各 ±50° 或 ±80°，单位 rad | 同上 |

`policy.rate` 为真时直接发送给角速度环，为假时先经过姿态外环。每次新飞行必须调用 `reset()`。录制后把以下示例保存到 `outputs/predict.py`，运行 `./gap env PYTHONPATH=/work python outputs/predict.py`。

```python
import numpy as np
from zuanfeng.deploy import RGBPolicy

policy = RGBPolicy("assets/policy.npz")
with np.load("outputs/demo-rgb.npz") as data:
    for i, frame, angles in zip(data["decision"], data["rgb"], data["roll_pitch"]):
        if i == 0:
            policy.reset()
        command = policy.predict(frame, *angles)
```

[相机配置](config/camera.json) 与 `dani` 的 `7285978` 逐字节一致。OV5647 广角预设为水平 120°、焦距 184.75 px、主点 (320,240)、机体系前移 30 mm、安装角全零。采用校正后的针孔模型。部署和 GUI 都使用原始分辨率，训练用同视场、同归一化标定的 **80 × 60** 可微 RGB 光栅。四根 8 mm 青色灯条在黑背景上发光。训练随机化曝光，部分阶段还随机化模糊与亚像素偏移。

[图像前端](zuanfeng/deploy.py)用 RGB 亮度与颜色加权像素，借助 roll、pitch 校平视线，拟合四条发光边，再把测得的角点投影到训练网格，提取基于图像矩的 8 个特征。它使用灯条宽度与半跨之比 8/135.765 以及标称中心线短长比 0.232。近距离灯条出画或拟合失败时，转用校准后的原图特征。全黑帧给出零特征。GRU 同时接收特征、两个角度和自己的上一条指令。

## 缝宽、域随机化与计分

- 在本地 `zuanfeng@3d8d1d2` 的 `tasks/env_common_cfg.py` 中，机体尺寸是 340 × 340 × 130 mm。`assets/feng_old/feng_laodemo.usda` 的矩形净口为 640 × 220 mm，厚 20 mm。`gcopter_zuanfeng@7fae119` 的 `gcopter/config/gate_planning.yaml` 采用相同净口，另设 0.3 m 深度。旧工程还有 600 × 220 mm 版本和随机椭圆，不能把所有训练门视为同一尺寸。
- 以 [cf21B_500.xml](assets/drones/cf21B_500.xml) 的 `col_box` 保持各轴净口与对应机体尺寸的比值。宽为 640 × 140 / 340 = **263.53 mm**，高为 220 × 40 / 130 = **67.69 mm**，厚为 20 × 140 / 340 = **8.24 mm**。旧椭圆生成器的 200 mm 短轴下界按比例为 61.54 mm。默认进一步收紧到 **55 mm**，极限测试为 **50 mm**。只存在横滚误差时，55 mm 门的居中角度容差约为 6.25°，平移和俯仰误差会继续消耗净空。
- 门心在地面上方 1.5 m，默认绕前向轴均匀滚转 ±30°。设 `--min-roll 60 --max-roll 65` 时绝对值均匀分布在 60–65°，正负方向等概率。初始位置相对门心为 (−1.5 ± 0.15, ±0.18, ±0.13) m，初速 (2 ± 0.20, ±0.15, ±0.15) m/s，初始机身水平，航向对准门面法线。任务包含 32 次决策，持续 1.28 s，范围不含起飞、找门和刹停。
- [原生动力学](crazyflow/dynamics/first_principles/dynamics.py) 使用 [43.4 g 机型参数](config/dynamics/first_principles/params.toml)、惯量、旋翼升降速、推力和反扭矩曲线、陀螺项与阻力。[角速度内环](zuanfeng/physics.py) 沿用 `dani-crazyrl` 的控制律及混控限幅。物理和内环 150 Hz，前 4 个子步执行旧指令，后 2 个执行新指令。原姿态外环增益与混控不变。具体对照见[控制实验](docs/experiments.md)。
- [默认域强度 1](zuanfeng/task.py) 下控制器力矩倍率 0.8–1.2，实际机体质量和惯量固定，推力效率初值 0.85–1，每物理步按回合抽取的速率衰减，最低 0.7。三轴风使用零初值 OU 过程，时间常数 1 s，稳态标准差 0.5 m/s²。施加到机体时再乘同一倍率，条件稳态标准差为 0.4–0.6 m/s²。域强度同时缩放倍率偏差、效率损失和风。
- MuJoCo 逐决策渲染，飞行状态由 Crazyflow 推进。每个 150 Hz 子步只要机体与门板厚度重叠，就要求整只旋转包围盒的投影在净口内。接触即失败，所有失败都计入分母。还要确实进入门面区域，未触地、状态有限，结束时越过门面 0.25 m。此判据在斜穿时偏保守，离散检测仍可能漏掉两步之间的接触。仿真没有计算撞击反弹。

## 固定模型验收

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

两份自包含 NPZ 的 SHA-256 见[验收表](docs/acceptance.csv)。使用[验收脚本](scripts/accept.sh)可复算所有行。先以单条命令试跑，完整脚本会逐项启动 MuJoCo 和 JAX，保存各自的 `metrics.json` 和 `episodes.npz`。输出目录需要是新路径。种子和 batch 都相同才能逐场配对。

```bash
./gap evaluate --camera mujoco --episodes 1024 --batch 32 --seed 9187301 \
  --min-roll 60 --max-roll 65 --output outputs/check-60-65
./gap evaluate --camera mujoco --actor numpy --episodes 1024 --batch 32 --seed 9187301 \
  --max-roll 60 --output outputs/check-numpy
GPU=0 scripts/accept.sh outputs/acceptance
```

完整脚本默认串行运行 CPU 相机，`GPU` 只用于可微相机。大型服务器上可以设 `EVAL_JOBS` 为 2–30，需从 0 开始连续可用的逻辑 CPU，每组分配 8 个。腾讯 256 线程机器可运行 `EVAL_JOBS=30 GPU=7 scripts/accept.sh outputs/acceptance`。各组共享种子和场景顺序。

[对照实验与命令](docs/experiments.md)给出限幅对照、单阶段非对称 PPO、两阶段 PPO 和蒸馏、SuperMimic、SuperTrack、BPTT 及单卡并行环境的结果。模型选择与验收分开。各倾角区间共享随机扰动，不能直接相加。90% 的目标按默认任务判断。更大的倾角仍有失败，仿真未验证自然光、多目标、镜头畸变、实机噪声或实飞。

## 为什么使用 BPTT

用相同的约 5243 万次仿真决策从头训练角速度 RGB 策略，±40° 范围内 BPTT 通过 86/512，PPO 教师蒸馏通过 25/512，SuperTrack 通过 16/512，非对称 PPO 通过 1/512，SuperMimic 通过 0/512。换用同一份历史策略转换初值，初值通过 241/512，等预算微调后的 BPTT、PPO、SuperMimic、SuperTrack 分别通过 442、220、150、46 次。主权重从旧姿态模型继续训练，额外利用历史训练预算。

[高飞团队论文](https://doi.org/10.1126/scirobotics.aeb0180)与 [UZH 窄缝项目](https://github.com/uzh-rpg/agile_narrow_gap_diffsim)提供视觉与训练设计参考。本地 `last_PreciseDroneRL@f80ae2e` 的学生在关闭线速度输入后使用 roll、pitch 和上一条动作。这里沿用这组输入，改用 RGB 提取亮框。

[Crazyflow research 分支的使用说明](https://github.com/superboySB/crazyflow/blob/595b4260cb8f7aa08e1bda85573639632e05de87/usage.md)第 9 节展示了 splax 的批量可微 RGB 接口。这里沿用可 JIT、可对相机位姿求导的设计，为暗室单灯框写了[可微光栅](zuanfeng/vision.py)，无须点云和 splax 运行时。它直接生成彩色像素，训练时从图像矩向相机位姿、控制器和动力学反向传播。机体距门不足 27 cm 后只截断相机位姿这条梯度，前向仍使用当前图像。最终验收用独立的 [MuJoCo 渲染器](zuanfeng/camera.py)。

[轨迹合成博客](https://github.com/zita-ch/techblogs/blob/main/2026-12-07-Agentic%20trajectory%20synthesis%20rather%20than%20capture.md)中，轨迹优化为不同边界条件生成运动参考，底层跟踪是否包含感知仍是开放问题。这里参考本地 `gcopter_zuanfeng` 的过门约束，用[等式约束二次规划](zuanfeng/reference.py)在门坐标系内合成每个回合的参考。名义穿越时间为 0.8 s，要求经过门心、短轴速度为零、穿越前后保持推力方向对齐。预先解 KKT 系统，采样时只批量乘边界值。参考用于计算训练损失和显示虚线，策略没有轨迹输入，推理无需规划器。

## 复现训练

下方的 `steep` 命令会完成从历史初值、五阶段基础训练到专项训练和打包的全过程。角速度路线先用旧策略实际发出的内环目标做监督转换。已有基础训练结果时，可以在输出目录后加 `outputs/base/05/best.npz` 跳过相应五阶段。两条路线单独运行，各使用一张 GPU。

使用带 Git 历史的克隆。首次执行 [curriculum](scripts/curriculum.sh) 从祖先 `82a54e2` 提取原 ±30° 姿态策略到 `outputs/attitude.npz`，按 SHA-256 校验。浅克隆可先用 `git fetch --unshallow` 补全。评估、GUI、显式指定初值的训练均可直接使用当前文件。

```bash
# 拆出主模型中的小倾角策略，快速检查一次可微训练
./gap python -m zuanfeng.bundle --extract assets/policy.npz --index 0 --output outputs/low.npz
GPU=0 ./gap train --init outputs/low.npz --stage speed5 --max-roll 35 \
  --batch 512 --lr .000012 --steps 100 --interval 25 --output outputs/short

# 两个完整训练流程
GPU=0 ./gap steep rate outputs/rate
GPU=0 ./gap steep attitude outputs/attitude
./gap evaluate --checkpoint outputs/rate/policy.npz --camera mujoco \
  --seed 9187301 --batch 32 --episodes 1024 --min-roll 60 --max-roll 65
./gap play --checkpoint outputs/rate/policy.npz --seed 32 --min-roll 60 --max-roll 65

# 查看仓库随附的训练记录，或在第二个终端打开自己的训练记录
./gap tensorboard
TB_PORT=6007 ./gap tensorboard --logdir outputs/rate
```

![两种控制模式基础五阶段的验证曲线](assets/media/validation.png)

图中是前五阶段的验证结果。[TensorBoard 事件](assets/tensorboard/)还保留了专项训练的验证点。打开 `http://127.0.0.1:6006` 查看 `validation/success`（55 mm）、`validation/limit`（50 mm）、`validation/reference`（67.69 mm）、`validation/gust`（1.5 倍扰动）。每段目录有 `config.json`、`curve.jsonl`、`best.json`、`best.npz` 和 `last.npz`。分段日程与优化参数分别见[基础训练脚本](scripts/curriculum.sh)、[大角度脚本](scripts/steep.sh)和[训练配置](config/training.toml)。不同 GPU 和规约顺序可能导致训练轨迹分化，复核成功率请使用固定权重。

保留旧的九阶段训练入口 `GPU=0 ./gap train --recipe --output outputs/legacy`。它从 `dcaa066` 的宽缝 RGB 学生开始，依次训练 adapt、clearance、alignment、refine、speed1–5，生成旧式 ±30° 姿态策略。旧配方的结果和并行数消融可用 `git show 82a54e2:README.md` 查看。

### 参数辨识

```bash
./gap identify check
./gap identify init
```

在本地完整克隆中执行。前者运行回归测试和合成日志的拟合与验证，后者在 `outputs/measurements/` 生成测量模板，保留已有数据。[辨识教程](docs/identification.md)给出质量和惯量、质心 IMU、机械 RPM、旋翼升降速、推力及反扭矩曲线的测量和检查方法，以及如何只在容器中临时换表。本次没有新的实机数据，沿用原机体和动力参数。

## 同步到腾讯和测试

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

在容器内运行单元测试和带虚拟显示器的完整测试。后者包含真实 MuJoCo 相机、窗口交互、双路录像和独立 NumPy 控制器。

```bash
./gap test -q
./gap env MUJOCO_GL=glfw xvfb-run -a python -m pytest -p no:cacheprovider -q -m 'render or not render'
```

Crazyflow 核心沿用 [MIT 许可证](LICENSE)。
