# Crazyflow 钻缝 · RGB 与横滚、俯仰角

默认开口 **263.53 × 55 mm**，机体包围盒 **140 × 140 × 40 mm**。平飞且完全对正时，上下各剩 **7.5 mm**。在暗室里，一架已进入飞行状态的 Crazyflie 用前置 RGB 相机寻找发光矩形框，调整姿态穿过随机倾斜的窄缝。

**640 × 480 MuJoCo 机载 RGB 闭环通过 4708/5120 次，成功率 91.95%**（95% Wilson 区间 91.18%–92.67%）。冻结模型在 55 mm 缝高、默认全量扰动下通过了两组独立场景验收。策略只需 **RGB、roll、pitch**。门倾角绝对值超过 20° 时，成功率降至 **81.83%**。以上均为仿真结果。

![三个连续种子的 MuJoCo 外视与同步机载 RGB](assets/media/demo.gif)

[下载同步回放](assets/media/demo.mp4) · [只看 640 × 480 机载画面](assets/media/demo-rgb.mp4) · [预训练权重](assets/policy.npz) · [TensorBoard 事件](assets/tensorboard/) · [独立 NumPy 推理](zuanfeng/deploy.py)

外视有照明和辅助线，右侧显示策略在当前控制周期实际接收的图像。机载画面没有地面、辅助线或状态叠加。机头越过门框后画面会变黑。演示采用连续种子 33、34、35 和半速播放，三次最小净空分别为 1.65、0.95、3.30 mm。

## 用 Docker 运行

从分支根目录执行。在 Linux 上使用 Bash 和 Docker。单卡训练还需已有的 NVIDIA 驱动和 NVIDIA Container Toolkit。镜像固定 Python 3.12、JAX 0.12.0.1、MuJoCo 4.0.0 及 [CPU](requirements-cpu.lock) 和 [CUDA 12](requirements-gpu.lock) 依赖。脚本将代码只读挂载到容器，输出放在可写的 `outputs/`。

```bash
./gap build
./gap evaluate --episodes 32 --batch 16
./gap play --headless --seed 33
./gap play --seed 33
```

默认用 CPU 和 OSMesa 离屏渲染，PNG 写到 `outputs/gap.png`。交互窗口需要 Linux 的 X11 或 XWayland。单卡训练前用 `GPU=0 ./gap python -c 'import jax; print(jax.devices())'` 检查容器只看到所选的卡。无需安装宿主机 Python 包。

### 交互与录制

```bash
./gap play --seed 33 --height 0.055 --roll 25 --offset 0.06 -0.04 --camera gate
./gap play --seed 33 --episodes 3 --speed 0.5 --fps 25 --record outputs/demo.mp4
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

策略每 40 ms 接收一张 `uint8[480,640,3]` RGB 图和弧度制 roll、pitch。它自行维护上一条指令和 96 维 GRU 记忆。没有深度、VIO、位置、线速度、偏航角、角速度、门姿、时间索引或参考轨迹输入。姿态内环仍使用陀螺仪的角速度反馈。输出依次为 roll、pitch 目标角（rad）、yaw rate 指令（rad/s）及归一化油门。输出偏航角速度无需测量偏航角。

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

[相机配置](config/camera.json) 与 `dani` 的 `7285978` 逐字节一致。OV5647 广角预设为水平 120°、焦距 184.75 px、主点 (320,240)、机体系前移 30 mm、安装角全零。采用校正后的针孔模型。部署和 GUI 都使用原始分辨率，训练用同视场、同归一化标定的 **80 × 60** 可微 RGB 光栅。四根 8 mm 青色灯条在黑背景上发光。训练会随机化亮度、模糊与亚像素偏移。

[图像前端](zuanfeng/deploy.py)用 RGB 亮度与颜色加权像素，借助 roll、pitch 校平视线，拟合四条发光边，再把测得的角点投影到训练网格，提取基于图像矩的 8 个特征。它使用灯条宽度与半跨之比 8/135.765 以及标称中心线短长比 0.232。近距离灯条出画或拟合失败时，转用校准后的原图特征。全黑帧给出零特征。GRU 同时接收特征、两个角度和自己的上一条指令。

## 缝宽、域随机化与计分

- 在本地 `zuanfeng@3d8d1d2` 的 `tasks/env_common_cfg.py` 中，机体尺寸是 340 × 340 × 130 mm。`assets/feng_old/feng_laodemo.usda` 的矩形净口为 640 × 220 mm，厚 20 mm。`gcopter_zuanfeng@7fae119` 的 `gcopter/config/gate_planning.yaml` 采用相同净口，另设 0.3 m 深度。旧工程还有 600 × 220 mm 版本和随机椭圆，不能把所有训练门视为同一尺寸。
- 以 [cf21B_500.xml](assets/drones/cf21B_500.xml) 的 `col_box` 保持各轴净口与对应机体尺寸的比值。宽为 640 × 140 / 340 = **263.53 mm**，高为 220 × 40 / 130 = **67.69 mm**，厚为 20 × 140 / 340 = **8.24 mm**。旧椭圆生成器的 200 mm 短轴下界按比例为 61.54 mm。默认进一步收紧到 **55 mm**，极限测试为 **50 mm**。只存在横滚误差时，55 mm 门的居中角度容差约为 6.25°，平移和俯仰误差会继续消耗净空。
- 门心在地面上方 1.5 m，绕前向轴均匀滚转 ±30°。初始位置相对门心为 (−1.5 ± 0.15, ±0.18, ±0.13) m，初速 (2 ± 0.20, ±0.15, ±0.15) m/s，初始机身水平，航向对准门面法线。任务包含 32 次决策，持续 1.28 s，范围不含起飞、找门和刹停。
- [原生动力学](crazyflow/dynamics/first_principles/dynamics.py) 使用 [43.4 g 机型参数](config/dynamics/first_principles/params.toml)、惯量、旋翼升降速、推力和反扭矩曲线、陀螺项与阻力。[姿态环](zuanfeng/physics.py) 沿用 `dani-crazyrl` 的控制律及混控限幅。物理和内环 150 Hz，前 4 个子步执行旧指令，后 2 个执行新指令。姿态目标限 ±30°，yaw rate 限 ±120°/s。
- [默认域强度 1](zuanfeng/task.py) 下控制器力矩倍率 0.8–1.2，实际机体质量和惯量固定，推力效率初值 0.85–1，每物理步按回合抽取的速率衰减，最低 0.7。三轴风使用零初值 OU 过程，时间常数 1 s，稳态标准差 0.5 m/s²。施加到机体时再乘同一倍率，条件稳态标准差为 0.4–0.6 m/s²。域强度同时缩放倍率偏差、效率损失和风。
- MuJoCo 逐决策渲染，飞行状态由 Crazyflow 推进。每个 150 Hz 子步只要机体与门板厚度重叠，就要求整只旋转包围盒的投影在净口内。接触即失败，所有失败都计入分母。还要确实进入门面区域，未触地、状态有限，结束时越过门面 0.25 m。此判据在斜穿时偏保守，离散检测仍可能漏掉两步之间的接触。仿真没有计算撞击反弹。

## 固定权重验收

用发布的 [policy.npz](assets/policy.npz) 复测。SHA-256 为 `b5b13e01471fd2bc1aa1de739d37925d99a8b024cd71ce91f2245402d36caa32`。以下各条命令都在仓库根目录执行，指定输出目录时请使用新路径。

```bash
./gap evaluate --camera mujoco --episodes 1024 --batch 32 --seed 864209 --output outputs/verify
./gap evaluate --camera mujoco --actor numpy --episodes 1024 --batch 32 --seed 864209 --output outputs/deploy
GPU=0 ./gap evaluate --camera jax --episodes 16384 --batch 512 --seed 864209 --output outputs/fast
```

第一条使用 MuJoCo 机载相机和 JAX 策略，得到 **950/1024（92.77%）**。74 次失败全部碰框，无触地或非有限状态。所有回合最小净空的中位数为 **3.51 mm**。离门面最近时，短轴平均绝对偏差 1.61 mm，横滚平均绝对偏差 0.54°，平均前向速度 2.42 m/s。门倾角绝对值超过 20° 的 335 次中通过 283 次（84.48%），其中有 52 次碰框。

第二条逐路调用独立的 `RGBPolicy.predict`，动力学仍用 Crazyflow，在同一组场景通过 **952/1024**。两种推理在浮点运算和闭环轨迹上有微小差异。第三条使用与训练同类的解析 RGB 相机，适合大批量比较。三组结果各自报告。固定种子时还要固定 batch 才能复现同一组场景。`metrics.json` 给出汇总，`episodes.npz` 保留逐回合指标。

另外用完整分辨率和另一组独立种子扩大样本量，得到 **3758/4096（91.75%）**，95% Wilson 区间为 90.87%–92.55%。首页的汇总仅合并两组互不重叠的 MuJoCo + JAX 策略验收。按倾角分组，绝对值不超过 20° 时通过 3384/3502（96.63%），超过 20° 时通过 1324/1618（81.83%）。

```bash
./gap evaluate --camera mujoco --episodes 4096 --batch 32 --seed 321771 --output outputs/second
```

在腾讯服务器复测不同门高和扰动时，MuJoCo 取前 512 次（CPU，batch 32），JAX 取 16,384 次（7 号卡，batch 512）。种子均为 864209，使用 JAX 策略。默认行与上面的主验收有重叠，不累计样本数。

| 条件 | 追加参数 | MuJoCo 640 × 480 | JAX 80 × 60 |
|---|---|---:|---:|
| 原始矩形等比例，67.69 mm | `--height 0.0676923076923` | 503/512 · 98.24% | 15,926/16,384 · 97.20% |
| **默认 55 mm** | 无 | **471/512 · 91.99%** | **15,384/16,384 · 93.90%** |
| 极限 50 mm | `--height 0.05` | 348/512 · 67.97% | 12,142/16,384 · 74.11% |
| 55 mm，扰动放大 50% | `--domain 1.5` | 331/512 · 64.65% | 11,184/16,384 · 68.26% |
| 55 mm，全程遮挡相机 | `--blind` | 0/512 | 0/16,384 |

另在默认 55 mm 场景单独改变初始航向。使用上述 512 个场景，保持世界系初速、扰动和门姿不变，额外指定 `--heading-jitter 1`、`--heading-jitter 3` 或 `--heading-jitter 5`，分别均匀采样 ±1°、±3° 和 ±5° 的初始偏差。通过次数依次为 470/512（91.80%）、452/512（88.28%）和 404/512（78.91%）。这项扰动只改仿真初态，策略始终看不到航向角。

90% 对应默认任务的总体成功率。更薄的门、更强的扰动和大倾角子集仍有明显困难。所有结果均为仿真，尚未验证自然光、多目标、镜头畸变、实机噪声或实飞。

## 为什么保留 BPTT

[高飞团队论文](https://doi.org/10.1126/scirobotics.aeb0180)与 [UZH 窄缝项目](https://github.com/uzh-rpg/agile_narrow_gap_diffsim)提供视觉与训练设计参考。本地 `last_PreciseDroneRL@f80ae2e` 的学生在关闭线速度输入后使用 roll、pitch 和上一条动作。这里沿用这组输入，改用 RGB 提取亮框。

[Crazyflow research 分支的使用说明](https://github.com/superboySB/crazyflow/blob/595b4260cb8f7aa08e1bda85573639632e05de87/usage.md)第 9 节展示了 splax 的批量可微 RGB 接口。这里沿用可 JIT、可对相机位姿求导的设计，为暗室单灯框写了[可微光栅](zuanfeng/vision.py)，无须点云和 splax 运行时。它直接生成彩色像素，训练时从图像矩向相机位姿、控制器和动力学反向传播。机体距门不足 27 cm 后只截断相机位姿这条梯度，前向仍使用当前图像。最终验收用独立的 [MuJoCo 渲染器](zuanfeng/camera.py)。

[轨迹合成博客](https://github.com/zita-ch/techblogs/blob/main/2026-12-07-Agentic%20trajectory%20synthesis%20rather%20than%20capture.md)中，轨迹优化为不同边界条件生成运动参考，底层跟踪是否包含感知仍是开放问题。这里参考本地 `gcopter_zuanfeng` 的过门约束，用[等式约束二次规划](zuanfeng/reference.py)在门坐标系内合成每个回合的参考。名义穿越时间为 0.8 s，要求经过门心、短轴速度为零、穿越前后保持推力方向对齐。预先解 KKT 系统，采样时只批量乘边界值。参考用于计算训练损失和显示虚线，策略没有轨迹输入，推理无需规划器。

### 窄缝短训对照

三种算法都从同一个 `adapt` 第 900 步权重继续训练。使用腾讯 7 号卡、种子 102、256 个环境、900 轮，每轮每环境 32 次决策，共 **7,372,800** 次仿真决策。门高 50–66 mm，域强度 0.85–1.24。统一评估第 900 步的权重，使用 55 mm、默认扰动和同一 MuJoCo 前端（种子 574031，batch 32）。对照初始权重也走同一评估流程。

| 方法 | 初始学习率 | 成功次数 | 成功率 |
|---|---:|---:|---:|
| 共同起点 | — | 172/512 | 33.59% |
| PPO | 0.000004 | 173/512 | 33.79% |
| SuperMimic | 0.000020 | 50/512 | 9.77% |
| **BPTT** | **0.000062** | **204/512** | **39.84%** |

PPO 采用序列裁剪更新、GAE 和可读取仿真状态的价值网络。SuperMimic 学习 16 维状态增量，递推拟合 4 步，想象 10 步并在末端接价值估计，真实轨迹用 λ-return。二者在这次短训中的验证最优点均停在初始权重。BPTT 直接对真实仿真展开求导，在这次同样本预算的单种子比较中领先。长训另从共同起点开始，预算更大。分支当前只保留 BPTT 训练和一份最终权重。

[vs-ndm-gym](https://github.com/superboySB/crazyflow/tree/vs-ndm-gym) 的椭圆跟踪和本地 `ndm-gym` 的固定数据对照提示，短时预测误差不能单独判断闭环表现。此前也试过 SuperTrack，用预测的加速度与转速变化展开短轨迹，无末端价值网络。它只参加了早期较宽场景的比较。当前固定门可以直接对物理和图像求导，未引入 [DiffDreamer](https://arxiv.org/abs/2610.31617) 的潜在环境模型。早期实现可在本分支历史 `b8ab050` 和 `dcaa066` 中查阅。

## 训练和 TensorBoard

![从九个阶段的 TensorBoard 标量绘制的验证曲线](assets/media/validation.png)

图中每段截至传给下一阶段的权重，横坐标为累计决策样本量。[原始事件文件](assets/tensorboard/)含各阶段后续迭代。打开 `http://127.0.0.1:6006` 查看 `validation/success`（55 mm）、`validation/limit`（50 mm）、`validation/reference`（67.69 mm）、`validation/gust`（1.5 倍扰动）和优化指标。

```bash
./gap tensorboard
# 在另一个终端查看自己训练的日志
TB_PORT=6007 ./gap tensorboard --logdir outputs/run
```

### 从宽缝 RGB 学生训练

需要带历史的 Git 检出和 `sha256sum`，浅克隆先用 `git fetch --unshallow` 补全历史。首次训练时，[初始化脚本](scripts/initial.sh)自动从祖先 `dcaa066f25f66d4fa97801e1c0b132db5556afab` 提取 `assets/rgb2/robustgru.npz`，校验 SHA-256 并写到 `outputs/initial.npz`。这个 RGB 学生已在更宽的门上利用全状态教师做过蒸馏与 DAgger。窄缝九阶段都用 BPTT 微调。推理、评估、GUI 以及显式指定 `--init` 的单阶段训练均可直接用当前文件。

```bash
# 用已发布的权重快速验证一次训练与存盘
GPU=0 ./gap train --stage speed5 --init assets/policy.npz --batch 512 --remat \
  --steps 100 --interval 25 --output outputs/short

# 完整九阶段，前一阶段的 best.npz 自动成为下一阶段的起点
GPU=0 ./gap train --recipe --output outputs/run
./gap evaluate --checkpoint outputs/run/speed5/best.npz --camera mujoco \
  --episodes 1024 --batch 32 --seed 864209 --output outputs/retest
./gap play --checkpoint outputs/run/speed5/best.npz --seed 33
```

[训练配方](config/training.toml)固定每段的随机种子、学习率、损失权重和抽样范围。每段重置 Adam 和余弦学习率，按验证综合分保存最佳权重。同时写出 `best.json`、`last.npz`、`config.json`、`curve.jsonl` 与 `tensorboard/`。前三段使用 256 个环境，后六段使用 512 个。先强调轨迹跟踪，再加重机体过门全过程最小净空、姿态和短轴速度约束。speed1–5 在损失里增加穿越时的前向速度目标，并保持相同的初始状态采样和验收判据。speed3 起对参数取指数移动平均。

| 阶段 | 总更新轮数 | 选中轮次 | 所选权重在 55 mm 的验证成功率 |
|---|---:|---:|---:|
| adapt | 1,000 | 900 | 45.31% |
| clearance | 3,000 | 2,000 | 65.82% |
| alignment | 2,600 | 2,600 | 72.46% |
| refine | 1,400 | 1,300 | 75.78% |
| speed1 | 1,800 | 1,700 | 83.50% |
| speed2 | 2,400 | 2,100 | 88.09% |
| speed3 | 2,900 | 2,800 | 92.68% |
| speed4 | 3,200 | 2,200 | 94.04% |
| speed5 | 2,100 | 1,600 | **94.63%** |

验证使用可微相机，固定种子 50291，每 100 轮验证一次。按 55 mm、50 mm、67.69 mm、55 mm 加强扰动的顺序，前四段每项 512 个场景，权重为 55%、20%、10%、15%。后五段每项 1,024 个场景，权重为 80%、13%、2%、5%。这些数据用于选模，独立验收使用另一个种子。

发布模型共跑过 20,400 轮、280,166,400 次决策。adapt 和 speed1–5 使用腾讯 7 号卡，clearance、alignment、refine 使用本地 RTX 4070 Ti SUPER。整理后的入口把更新合并进 JAX 循环。GPU、编译和浮点规约顺序会改变训练轨迹，复核发布数据请直接使用随附权重。

### 复训检查

用上述 `--recipe` 在腾讯 7 号卡上从历史 RGB 学生开始，另跑完全部 20,400 轮。各阶段内计时合计 1,378 秒，含编译和验证。第三、四阶段的末轮表现一度大幅下降，后续阶段读取的是验证综合分最高的权重。最终在 speed5 第 2,100 轮选中复训权重，55 mm 验证成功率为 94.24%。在种子 864209 的全分辨率 MuJoCo 闭环中通过 **955/1024（93.26%）**，JAX 相机通过 15,386/16,384（93.91%）。

复训结果单独报告。随附权重的四项加权验证分为 0.90638，复训权重为 0.90294。按预先设定的验证指标保留前者，避免用验收场景挑选权重。

### 单卡并行环境

[闭环展开](zuanfeng/rollout.py)按环境批量计算。内层 `lax.scan` 推进 32 次决策和每次 6 个物理子步，外层在设备端连续更新至验证间隔。开启 `--remat` 后，反向传播重算视觉中间量，减少长序列激活占用。训练无需启动窗口或逐环境调用 MuJoCo。

在腾讯 7 号卡（NVIDIA RTX PRO 5000 72GB Blackwell）上串行测试，从相同 `adapt` 权重出发，每项用 **2,097,152 次决策**、种子 121，更新轮数等于 65,536 除以环境数。吞吐是同步等待设备完成后的训练决策数每秒，排除编译和验证。总时间从训练程序开始验证到最后一轮统计，含编译与验证。峰值来自 JAX 分配器，不代表整张卡占用。

| 环境数 | 常规吞吐 | 重算吞吐 | 重算峰值 MiB | 重算编译 s | 重算训练 s | 重算总计 s | 重算末轮验证 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 61,155 | — | — | — | — | — | — |
| 256 | 98,473 | 172,615 | 282 | 11.98 | 12.15 | 24.85 | 42.38% |
| 512 | 140,406 | 311,728 | 260 | 10.95 | 6.73 | 18.42 | 41.60% |
| 1,024 | 175,292 | 499,100 | 359 | 9.98 | 4.20 | **14.89** | 43.75% |
| 2,048 | 202,221 | 666,790 | 671 | 15.31 | 3.15 | 19.21 | 43.95% |
| 4,096 | — | **844,956** | 1,338 | 35.09 | **2.48** | 38.29 | 44.14% |

短训计入编译时 1,024 个环境最快。4,096 个环境的持续吞吐最高，但相同样本量只更新 16 轮。所有短训末轮都没超过起点的 45.31%。512 个环境时，重算使 JAX 峰值从约 11,888 MiB 降到 260 MiB，适合长序列微调。

```bash
GPU=0 ./gap train --stage adapt --init outputs/run/adapt/best.npz --seed 121 \
  --lr 0.000035 --batch 1024 --steps 64 --interval 16 --remat --output outputs/scale1024
```

可用 `--no-remat` 对照，修改环境数时将 `--steps` 设为 65,536 / batch、`--interval` 设为步数的四分之一。每次指定新输出目录。

### 增加并行数对后期训练的影响

另在本地 RTX 4070 Ti SUPER 上，从相同的 speed4 最优权重出发，用 speed5 损失做较长的等样本比较。每组 33,554,432 次决策，共 16 个训练区间，学习率、EMA 和种子 469 一致，均开启重算。按相同综合分选模后用新种子 735113 测试，MuJoCo 的 batch 为 32，JAX 为 512。

| 环境数 | 更新轮数 | 总时间 s | 决策数/s | MuJoCo 通过次数 | JAX 通过次数 |
|---:|---:|---:|---:|---:|---:|
| 512 | 2,048 | 108.16 | 331,183 | 454/512 | 15,385/16,384 |
| 1,024 | 1,024 | 91.01 | 443,304 | 455/512 | 15,378/16,384 |
| 2,048 | 512 | 93.61 | 541,746 | 457/512 | 15,333/16,384 |
| 4,096 | 256 | 84.80 | 587,942 | 460/512 | 15,328/16,384 |

4,096 环境将这轮测试总用时缩短约 22%。两个相机下的成功率排序不同，两端在 MuJoCo 上仅差 6 个回合。这个单种子实验支持用更多环境提速，无法据此判断能否稳定提高成功率。同组场景上，原 speed4 通过 471/512，随附 speed5 通过 462/512。后期微调并不保证在每批新场景上都改善。完整配方仍使用 512 个环境，以保留足够的参数更新轮数。

```bash
for b in 512 1024 2048 4096; do
  GPU=0 ./gap train --stage speed5 --init outputs/run/speed4/best.npz --remat \
    --batch "$b" --steps "$((1048576/b))" --interval "$((65536/b))" --output "outputs/env$b"
  ./gap evaluate --checkpoint "outputs/env$b/best.npz" --camera mujoco --seed 735113 --episodes 512 --batch 32
  GPU=0 ./gap evaluate --checkpoint "outputs/env$b/best.npz" --camera jax --seed 735113 --episodes 16384 --batch 512
done
```

### 初始航向扰动实验

`--heading-jitter` 也可用于训练，单位是度。它改变训练采样，选模仍使用固定的标准验证条件。在随附模型上按下列配置微调 1,800 轮后，标准综合分最好的仍是第 0 步。用种子 735113、batch 32、MuJoCo 各测 512 次，比较原模型和末轮权重，起始朝向对正时从 462 次变为 461 次，随机偏转 ±3° 时从 439 次变为 447 次，±5° 时从 399 次变为 410 次。该轮探索没有替换随附模型。

```bash
GPU=0 ./gap train --stage speed5 --init assets/policy.npz --seed 513 --batch 512 \
  --steps 1800 --interval 100 --lr 0.000012 --heading-jitter 4 --output outputs/yaw4
./gap evaluate --checkpoint outputs/yaw4/last.npz --camera mujoco \
  --seed 735113 --episodes 512 --batch 32 --heading-jitter 5
```

## 同步到腾讯和测试

云端同步使用已配置的 SSH 别名、两端的 rsync 和 Docker。默认目录是远端 `~/projects/dani-zuanfeng`，可用 `GAP_SERVER`、`GAP_DIR` 修改。脚本同步代码、配置、模型、演示、测试与初始化权重，不传 Git 凭据或本地实验目录。拉取结果保存到本地 `outputs/zuanfeng/`。

```bash
scripts/cloud.sh push
ssh tencent-231 'cd projects/dani-zuanfeng && ./gap build'
ssh tencent-231 'cd projects/dani-zuanfeng && GPU=7 ./gap train --recipe --output outputs/myrun'
ssh tencent-231 'cd projects/dani-zuanfeng && ./gap evaluate --checkpoint outputs/myrun/speed5/best.npz --camera mujoco --episodes 1024 --batch 32 --seed 864209 --output outputs/test-myrun'
scripts/cloud.sh pull
./gap play --checkpoint outputs/zuanfeng/myrun/speed5/best.npz --seed 33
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
