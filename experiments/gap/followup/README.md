# 在相机丢帧时恢复穿缝策略的记忆

**建议在大倾角场景使用冻结的 3 号专家和 `weight10` 补偿器。** 首帧完整。相机按时到帧就走原策略，已知缺帧时才用预测的图像矩更新原 GRU。训练同时要求恢复完整视觉下的动作和 GRU 隐状态。固定每五帧丢一帧时，独立复核的成功率为 **45.97%**，超过四档直接重建图像矩对照中的最高值 **43.27%**。这项收益限于缺帧条件，完整输入时所有同场成功标记都与原策略相同。

本页记录 Crazyflow 的 80×60 解析相机、固定专家、门倾角绝对值 65–70° 的结果。相机尺寸按宽×高写，数组按高×宽×通道排列。原生 640×480 相机需走单独的预处理和评测。

## 直接推理

所有命令从 `dani-jepa` 仓库根目录运行。自带 [种子 911 的权重](evidence/specialist.npz) 已含原专家、补偿器和统计量。[推理代码](infer.py) 只依赖 Python 3.10+ 和 NumPy。示例回放 [同一场飞行的 32 条观测](evidence/example.npz)，其中 6 条无图像，输出拍号、帧状态和 4 维控制指令。这只检查推理链，计分需要下节的真实反馈闭环。

```bash
python3 experiments/gap/followup/infer.py
```

```python
import numpy as np
from experiments.gap.followup.infer import Specialist

root = "experiments/gap/followup/evidence/"
actor = Specialist(root + "specialist.npz")
with np.load(root + "example.npz") as trace:
    actor.reset()
    for rgb, valid, (roll, pitch) in zip(trace["rgb"], trace["valid"], trace["angles"]):
        u = actor.predict(rgb if valid else None, roll, pitch)
        print(u)
```

- 每场飞行使用独立实例或先调用 `reset()`。每 40 ms 调用一次。输入为 `(60,80,3)`、[0,1] 浮点 RGB 和当前 roll、pitch 弧度值。帧缺失传 `None`。全黑图像仍是有效观测。首帧缺失会报错。
- 若已经提取 8 个图像矩，用 `actor.predict_moments(q if valid else None, roll, pitch)`。**不要将原生 640×480 图像直接缩小送入 `predict`。** 原分支的 uint8 RGB 需先通过 `zuanfeng.deploy.encode(rgb, np.asarray([roll,pitch], np.float32))` 转为图像矩。
- 默认记住上次输出。系统若改写上一条指令，用第四个参数 `previous_command` 传实际下发的 4 维命令，顺序与下文一致。调用方应从相机时间戳或相机接口提供帧可用性。本实验没有研究如何识别静默重复的旧帧。

### 原生 640×480 相机

在仓库根目录用 [RGBSpecialist](rgb.py) 直接读 `(480,640,3)` 的 uint8 RGB 图像。它复用原来的 `zuanfeng.deploy.encode`。仅用于门倾角绝对值 65–70° 的 **3 号专家**，不自动选择其他专家。默认权重与主演示一致。若要复核四步动作监督加记忆预测，显式传入 [BC4_HIDDEN](evidence/specialist-bc4hidden.npz)，同为种子 911。下例用已录制数据演示一帧正常、一帧缺失。

```python
import numpy as np
from experiments.gap.followup.rgb import RGBSpecialist, BC4_HIDDEN

actor = RGBSpecialist(BC4_HIDDEN)  # 主方法使用 RGBSpecialist()
actor.reset()
with np.load("assets/media/demo-rgb.npz") as trace:
    first = actor.predict(trace["rgb"][0], *trace["roll_pitch"][0])
    second = actor.predict(None, *trace["roll_pitch"][1])
    print(first, second)
```

运行 `python3 -m unittest experiments.gap.followup.test_rgb -v`。两份权重在模拟正负倾角的测试图和三段共 96 拍的原生录像上，完整帧动作均与原路由选中的 3 号专家逐值相同。这是接口测试，不计入闭环成功率。另测连续缺帧时无图像读取、首帧检查、动作覆盖、错误尺寸拒绝和重置。完整复跑会导出 `outputs/repair-evidence/specialist-bc4hidden.npz`。单独打包可执行以下命令。

```bash
python3 experiments/gap/followup/pack.py outputs/repair-longer/seed911-bc4hidden.npz outputs/bc4hidden.npz
```

## Docker、训练和闭环复现

宿主使用 Linux x86-64、Bash、Docker、NVIDIA 驱动和 Container Toolkit。[镜像](../../../docker/crazyflow.Dockerfile) 配合仓库锁文件安装。实测为 RTX 4070 Ti SUPER、Python 3.12、JAX 0.12.0.1 和 Optax 0.2.9。[启动器](docker.sh) 默认使用单卡、3 核，关闭 JAX 显存预分配，显存池比例 0.19。项目只读挂载，`outputs/` 可写。运行训练时请选择新的输出目录。

```bash
export GPU=0
./gap build
f=experiments/gap/followup
bash "$f/docker.sh" --checkpoint "$f/evidence/specialist.npz"

# 复算随附逐场记录，独立核对成功率和区间
bash "$f/docker.sh" audit "$f/evidence" outputs/repair-audit
diff -u "$f/evidence/summary.csv" outputs/repair-audit/summary.csv
diff -u "$f/evidence/paired.csv" outputs/repair-audit/paired.csv
```

第一条闭环命令在原权重包上载入补偿器，默认复现种子 911 的 1930/4096 场成功、25,398 次缺帧。已核对上述两份 CSV。不同硬件、编译器及浮点精度可能影响逐场标记。

**复现全套实验**时执行以下脚本。包含采样、训练、保存权重、各组闭环、冻结表征诊断、独立推理核对和统计。输出在 `outputs/repair-*`，汇总在 `outputs/repair-evidence/`。各条命令可在 [脚本](reproduce) 中单独查看。

```bash
bash experiments/gap/followup/reproduce
```

只跑一个训练种子时可用下面的命令。第一条训练相同结构的动作对照和主方法，第二条逐次核对历史动作、缺帧遮挡与原 NumPy 控制器，并导出独立权重、回放数据和误差报告。

```bash
r=experiments/gap/followup/docker.sh
bash "$r" --output outputs/sample-gap --seeds 911 --weights 0 10
bash "$r" verify --source outputs/sample-gap/seed911-weight10.npz --output outputs/sample-check
python3 experiments/gap/followup/infer.py --checkpoint outputs/sample-check/specialist.npz \
  --frames outputs/sample-check/example.npz
```

单独打包其他权重时，用 `python3 experiments/gap/followup/pack.py outputs/sample-gap/seed911-weight0.npz outputs/bc.npz`。打包校验原始 `assets/comparison.npz` 的 SHA-256 为 `9703982a669664c78f0e44ca8bd1d3b99510fabe2826fadcc63d1c803899d093`。训练保存最终补偿器和归一化统计，不保存续训用的优化器状态。

## 方法、状态与动作

[孙俊涵等人的 INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA/blob/f0907464299f29a19844fdcae835f8a47749e5d9/jepa.py) 用动作推进隐空间表征并保留实际因果历史。本实验借用其动作条件残差预测和[真实动作历史](https://github.com/zju3dv/INTACT-JEPA/blob/f0907464299f29a19844fdcae835f8a47749e5d9/history_policy.py)思路，在有当前姿态的条件下预测被遮挡的视觉信息。用冻结编码器衡量隐状态预测误差，属于 JEPA 式表征蒸馏。未使用原论文的目标图像、双意图动作律、规划器或 SADL。此前在[普通输入上直接微调 GRU](../README.md)没有带来稳定穿缝收益，此处把训练目标集中在传感器信息确实缺失的时刻。

| 输入或输出 | 维度及定义 |
|---|---|
| 仿真状态 | 17 维。门心为原点，世界 x 向前、y 向左、z 向上。位置 3（m），机体到世界四元数 xyzw 4，世界线速度 3（m/s），机体角速度 pqr 3（rad/s），四电机转速 4（RPM） |
| 环境扰动 | 力矩倍率、推力效率、世界风加速度 xyz 共 5 维。控制器不读取状态真值、门姿、扰动或参考轨迹 |
| 图像矩 v | 8 维。亮度质心 2，半径归一化质心 2，表观半径 1，二阶矩方向 2，边界置信度 1。见 [moments](infer.py) |
| 专家观测 | 14 维。图像矩 8、当前 roll 和 pitch 乘 3 共 2、上一条指令减中性指令再乘 3 共 4。初始中性指令约为 (0, 0, 0, 0.549138) |
| 冻结专家 | 90,020 个参数。14 → 128 → GRU 96 → 96 ELU，拼接观测后六维得到 102 → 128 ELU → 4 tanh。记忆初始为 0 |
| 补偿器输入 | 120 维。上一步记忆 96，上一帧图像矩 8，最近两帧图像矩差 8，当前两维姿态 2，姿态差 2，上一条指令 4。姿态和指令沿用专家输入的倍率和偏置 |
| 补偿器输出 | 33,032 个参数。120 → 128 SiLU → 128 SiLU → 8 线性，输出与上一帧图像矩相加。各输入分量按训练集减均值再除以 max(标准差,0.02) |
| 控制输出 | 4 维。roll、pitch 目标均为 ±80°（接口用 rad），机体系偏航角速度目标 ±2π/3 rad/s，总推力比例 [0,1]。每次决策对应 6 个 150 Hz 物理步，前 4 步保持上一指令，后 2 步执行当前指令 |

当第 1 帧后立即缺帧时，最近两帧都设为首帧，图像差为零。连续丢帧时递归使用已经补出的量。姿态始终更新。补偿器不读取本拍图像、本拍待发动作、未来观测或标签。完整帧直接使用真实图像矩。上一动作指令和记忆来自本策略刚才的实际闭环。

## 训练信号与评测

[训练](run.py)先让完整视觉的冻结专家生成每种子 4096 场轨迹，每场 32 拍。每个 t=1…31 单独假设该拍图像丢失，共 126,976 个样本。训练历史取自完整轨迹，测试时递归反馈。该差异会影响连续缺帧表现。用带补偿的输入和相同上一记忆走一次冻结 GRU，得到预测记忆和输出动作。通过冻结权重向补偿器传播梯度。仅学习补偿器，**没有逐步强化学习奖励**。

- B 是四个动作轴的平均平方误差。物理动作差分别除以 80° 对应的弧度、同一弧度、2π/3、0.5 后再平方。H 是预测记忆与完整视觉记忆在 96 通道上的平均平方误差。V 是 8 维图像矩重建均方误差。各项均按批取平均。
- 主训练标量为 B + 10H。纯动作 BC 为 B。所有组共享同一训练种子对应的初始补偿器、场景和抽样顺序。每组 Adam 6000 步，每步有放回均匀抽 1024 个样本，余弦学习率 0.002 降至初始值的 5%。固定取最后一步。训练门高 53.5–55.5 mm，扰动系数 0.94–1.24 均匀采样，评测门高 55 mm、扰动系数 1。
- [四步 BC](longer.py) 在 B 上增加后三拍的动作误差，越过末拍的项计零。用教师日志里的后续真实图像与姿态重放冻结 GRU，动作历史递推使用模型输出。未来数据只用于这个训练损失。各方法样本数和优化步数相同，计算量有差异。
- 评测保持原 [task.assess](../../../zuanfeng/task.py) 的几何判据。要求 1.28 s 内实际经过门板、末帧 x 大于 0.25 m、状态有限、全程不触地。每个物理步检查旋转碰撞盒重叠，重叠时净空须严格为正。净空中位数单位 mm，未重叠的轨迹在原判据下失败，其净空值为正无穷。各组分母保留所有场次。
- 首帧始终可用。周期缺帧从第二帧开始每五拍丢一拍，按场随机相位。独立随机缺帧每拍概率 0.2，可连丢。每批 128 场，批次键为 `jax.random.key(eval_seed + i)`。主评测 32 批，相同场景和相同缺帧序列在模型间配对。

## 实验结果

[全组统计](evidence/summary.csv)和[配对差](evidence/paired.csv)可由 [audit.py](audit.py) 复算。共 141 份独立训练结果，含先导。追加 93 组传感器协议复评，合计 949,248 次完整闭环，包含同场重复。95% 描述性区间同时对训练种子和场景两维有放回重采样 20,000 次，两组使用相同的抽样计数，未做多重比较校正。场景复用意味着每组 24,576 次飞行只涉及 4096 个不同场景。

### 先导与主评测

[先导](evidence/pilot/results.json)用训练种子 937、评测 812357、探针 618844。B、B+H、B+10H 分别成功 0、429、463 场，共用 1024 场。之后固定 B+10H 为主方法。以下 [主组](evidence/confirm/results.json)、[单步消融](evidence/controls/results.json)、[四步与尺度对照](evidence/longer/results.json) 均用种子 911–916、评测 481144、探针 743318。

| 训练目标或消融 | 成功 / 24,576 | 成功率 | 缺帧时记忆 MSE | 短轴 RMSE（mm） |
|---|---:|---:|---:|---:|
| B | 8 | 0.03% | 0.05990 | 10.791 |
| 10B | 4 | 0.02% | 0.05940 | 10.809 |
| 自适应缩放 B | 3 | 0.01% | 0.07032 | 11.026 |
| V | 7,615 | 30.99% | 0.00088 | 10.465 |
| B + V | 10,654 | 43.35% | 0.00110 | 9.990 |
| B + 10V | 10,281 | 41.83% | 0.00093 | 10.465 |
| 四步 BC | 10,224 | 41.60% | 0.01570 | 9.828 |
| 四步 BC + V | 11,037 | 44.91% | 0.00144 | 10.139 |
| 四步 BC + 10H | 11,245 | 45.76% | 0.00152 | 10.367 |
| H | 11,156 | 45.39% | 0.00075 | 10.527 |
| B + H | 10,707 | 43.57% | 0.00461 | 10.197 |
| **B + 10H** | **11,354** | **46.20%** | **0.00111** | **10.433** |
| 同上，补偿器去掉显式动作 | 11,263 | 45.83% | 0.00112 | 10.361 |
| 同上，补偿器去掉 GRU 上下文 | 9,701 | 39.47% | 0.00166 | 10.648 |
| 同上，记忆目标批内错移一行 | 0 | 0% | 0.16634 | 14.266 |

自适应组只给 B 的梯度乘 `stopgrad(1 + 10H / max(B, 1e−8))`，匹配损失标量，无法匹配梯度方向。去掉显式动作仅屏蔽补偿器的 4 个直接动作输入，原 GRU 和动作头仍使用动作历史。

单步动作拟合无法约束所有影响后续控制的记忆分量。加入 H 后相对 B，冻结表征上的记忆误差和动作误差都降低，穿越率提高。对照更强的四步动作监督，加入同一 10H 后成功率仍提高 **4.15 个百分点**，95% 区间 [3.18, 5.12]。主方法相对 B+V 提高 **2.85 个百分点** [2.12, 3.56]。去掉显式动作仅少 0.37 个百分点，差值区间 [−0.25, 1.00]。结果支持用冻结记忆监督缺帧补偿，不能把收益归给显式动作输入。

**表征诊断**使用独立的 1024 场完整教师轨迹，在相同观测上按周期遮挡重放。历史中的上一条动作使用日志指令，记忆和补偿结果递推。仅取编号 8–15 的缺帧拍。前 512 场拟合带截距岭回归，从冻结的 96 维记忆预测当拍门系有符号短轴偏移（mm），正规方程加 0.01 I。后 512 场报告 RMSE、R²、H 和 B。主组拟合 811 个缺帧样本、测试 821 个。B+V 和四步 BC 的短轴解码误差均小于主方法，却有更低通过率。现有证据不能证明某一物理量的线性可解码性是任务提升的中介机制。

### 独立训练和场景复核

[追加训练](evidence/fresh/results.json)和[图像矩权重检查](evidence/fresh-controls/results.json)改用训练种子 921–926、评测 365019、探针 871227。每格分母 24,576。主方法相对四档图像矩对照中表现最高的 B+0.3V 提高 **2.70 个百分点** [1.88, 3.52]。六个配对训练种子均提高。保持 B+V 后再加入 10H 也提高 **2.20 个百分点** [1.38, 3.06]。

| B | B+0.3V | B+V | B+3V | B+10V | B+V+H | B+V+10H | B+10H |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 10,634 | 10,571 | 10,611 | 10,213 | 10,716 | 11,111 | 11,297 |
| 0.03% | 43.27% | 43.01% | 43.18% | 41.56% | 43.60% | 45.21% | 45.97% |

### 独立传感器压力测试

[复用 911–916 的权重](evidence/robust/results.json)，新评测池 242821。原策略保持上一幅图像矩，重复计算 6 次会得到相同标记，因此只跑 4096 场。其余每格为 6×4096 场。首帧路由均命中 3 号。逐次将缺失图像矩预先改为 NaN，再用历史信息补偿。

| 传感器条件 | 原策略保持上一帧 | B | B+V | B+10V | B+10H | B+10H 去显式动作 |
|---|---:|---:|---:|---:|---:|---:|
| 完整相机 | 57.64% | 57.64% | 57.64% | 57.64% | 57.64% | 57.64% |
| 周期缺帧 | 0% | 0.03% | 42.73% | 41.01% | 45.75% | 45.52% |
| 独立随机缺帧 | 3.66% | 5.05% | 37.79% | 37.50% | 40.36% | 40.32% |

随机缺帧下，主方法相对 B+V 提高 2.58 个百分点 [1.73, 3.43]，距离完整输入仍有 17.28 个百分点。结果不覆盖首帧缺失、其他倾角专家、传感器噪声变化或真实飞行。

[独立核对](evidence/verification.json)重新评估种子 911 的 4096 场，将不可用图像矩先置 NaN 后，成功标记逐场一致。32 拍样例上，独立 NumPy 实现与原 NumPy GRU 使用相同修复输入时逐步核对通过。相同图像矩、JAX 最高矩阵乘精度重放时，动作分量最大绝对差为 7.63×10⁻⁶。直接从 RGB 开始、各自递推并使用默认 GPU 精度时，该值为 0.01955。正式闭环数字来自 JAX 评测器。NumPy 示例用于验证接口，不能据此假定两个后端在净空只有毫米量级时会逐场给出相同结局。

### 重建 Docker 后的差异

为检查重新编译对毫米级净空的影响，另用同一份代码、原始权重、同一台 GPU 和相同的镜像，分别载入初次实验的编译缓存，以及在新的工作树中由 JAX 重新编译。检查点内的数组逐项比对一致。两次评测在每个缓存条件下使用相同的编译结果比较四种方法。支持复核的权重随[原生评测](../native/weights/)提供。

```bash
GPU=0 ./gap python -m experiments.gap.followup.recheck outputs/recheck-compiled
cat outputs/recheck-compiled/summary.json
```

| 编译缓存 | 911 单权重 | 921–926，B + 0.3V → B + 10H | 921–926，B + V → B + V + 10H |
|---|---:|---:|---:|
| [初次实验](evidence/recheck/prior-build/summary.json) | 1930/4096 | 10,634 → 11,297，+2.70 个百分点 | 10,571 → 11,111，+2.20 个百分点 |
| [新工作树](evidence/recheck/fresh-build/summary.json) | 1921/4096 | 10,615 → 11,274，+2.68 个百分点 | 10,562 → 11,109，+2.23 个百分点 |

种子 911 的场景与后两列不同。后两列各项分母都是 24,576。新编译的两组差值区间为 [1.85, 3.50] 和 [1.40, 3.11]，均为六个训练种子同向。新的[隐藏像素检查](evidence/recheck/fresh-build/verification.json)也与同一缓存的闭环成绩一致。这里记录的是两个编译结果的敏感性，不将重复运行当作新训练种子。没有分发二进制编译缓存。
