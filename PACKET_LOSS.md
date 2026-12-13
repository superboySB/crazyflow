# 历史压力测试 · 人工删除整帧

> 这页只复现早期人工丢包协议。示例第 2、7、12、17、22、27 拍被实验脚本屏蔽。正常穿缝没有这个掩码。当前推荐的窄视场策略与自然截断实验见[主指南](README.md)。

**当门倾角绝对值为 65–70°、首帧完整、能从时间戳知道哪些帧缺失时，使用冻结的 3 号 GRU 专家和记忆预测补偿器。** 独立训练和场景复核中，每五拍丢一帧时，解析相机穿越率从同结构图像矩重建对照的 **43.27% 提高到 45.97%**。换到原生 640×480 相机和另一批场景，同一对照从 **44.48% 提高到 46.88%**。完整输入时沿用原专家的动作。其他倾角、首帧缺失、静默重复帧和实机未验证。

本分支基于 [dani-zuanfeng 的 150ad40](https://github.com/superboySB/crazyflow/tree/150ad40cd309af839dcd0a4a8bbf14efb53291f0)。原多专家策略、训练和回放入口见 [穿缝原版指南](README-zuanfeng.md)。新策略显式调用，原有命令继续使用原模型。

[快速启动](#快速启动) · [输入和输出](#输入和输出) · [训练与计分](#训练与计分) · [对照实验](#对照实验) · [五个分支](#五个分支)

## 快速启动

Linux x86-64、Git、Docker、Bash。GPU 训练另需 NVIDIA 驱动和 Container Toolkit。锁定依赖见 [Dockerfile](docker/crazyflow.Dockerfile) 和 [docker](docker/) 目录。下面从全新目录开始，所有输出写入 `outputs/`，用不同输出路径保留旧实验。

```bash
git clone -b dani-jepa https://github.com/superboySB/crazyflow.git crazyflow-jepa
cd crazyflow-jepa
./gap build
./gap test -q experiments/gap/test_gap.py experiments/gap/followup/test_rgb.py
./gap python -m experiments.gap.followup.infer
```

最后一条命令用随库的种子 911 权重逐拍处理一段 32 帧的记录，其中 6 帧缺失。每行给出拍号、是否有帧以及 4 维指令。这是固定观测回放。要让下一帧随控制指令改变，在同一个终端执行下面的闭环评测。

```bash
f=experiments/gap/followup
GPU=0 bash "$f/docker.sh" --checkpoint "$f/evidence/specialist.npz"
```

原测试环境为 RTX 4070 Ti SUPER、Python 3.12、JAX 0.12.0.1、Optax 0.2.9。该权重在默认解析相机评测池中成功 **1930/4096**。新镜像重新编译后为 **1921/4096**。在同一镜像中换回初次编译缓存恢复原计数。六种子主对照的提升从 2.70 变为 2.68 个百分点。[重编译复核](experiments/gap/followup/README.md#重建-docker-后的差异)保留了两次逐场结果。要复核多种子结论，可直接从随库逐场记录重算。

```bash
f=experiments/gap/followup
./gap python -m experiments.gap.followup.audit "$f/evidence" outputs/recheck
diff -u "$f/evidence/summary.csv" outputs/recheck/summary.csv
diff -u "$f/evidence/paired.csv" outputs/recheck/paired.csv
./gap python experiments/gap/native/summary.py > outputs/native.json
diff -u experiments/gap/native/evidence/summary.json outputs/native.json
```

### 在原生 RGB 流上推理

仓库根目录下，Python 3.10+ 和 NumPy 即可使用[逐帧接口](experiments/gap/followup/rgb.py)。下例用随库录像的前两拍演示真实到帧与缺帧。每场飞行重置一次，多架飞机各自持有一个实例。

```python
import numpy as np
from experiments.gap.followup.rgb import RGBSpecialist, BC4_HIDDEN

actor = RGBSpecialist()  # 单步动作 + 隐状态。四步版用 RGBSpecialist(BC4_HIDDEN)
actor.reset()
with np.load("assets/media/demo-rgb.npz") as record:
    u0 = actor.predict(record["rgb"][0], *record["roll_pitch"][0])
    u1 = actor.predict(None, *record["roll_pitch"][1], previous_command=u0)
    print(u0, u1)
```

每 40 ms 调用一次。传入 `(480,640,3)` 的 uint8 RGB 或 `None`，当前 roll、pitch 单位为 rad。黑色图像是有效输入。默认记住上一次输出，若外部修改过指令，应提供实际下发值。另有 [60×80 浮点图像及 8 维图像矩接口](experiments/gap/followup/README.md)。两种相机的特征提取方式不同，应使用各自入口。

## 输入和输出

坐标原点为门心，世界 x 向前、y 向左、z 向上。下表切片从零开始，右端不含。仿真器知道的真值只用于物理推进、训练原专家和计分。

| 对象 | 维数 | 顺序、含义和单位 |
|---|---:|---|
| 仿真刚体状态 | 17 | [0,3) 位置 xyz，m ｜ [3,7) 机体到世界四元数 xyzw ｜ [7,10) 世界速度 xyz，m/s ｜ [10,13) 机体角速度 pqr，rad/s ｜ [13,17) 四电机 RPM |
| 环境扰动 | 5 | 力矩倍率、推力效率、世界风加速度 xyz（m/s²） |
| 视觉特征 v | 8 | [0,2) 亮度质心 ｜ [2,4) 除以表观半径的质心 ｜ [4] 表观半径 ｜ [5,7) 二阶矩方向 ｜ [7] 边界置信度。[原生提取](zuanfeng/deploy.py) |
| 专家输入 | 14 | [0,8) v ｜ [8,10) 当前 roll、pitch 乘 3 ｜ [10,14) 上一指令减中性指令再乘 3。初始中性指令约为 (0, 0, 0, 0.549138) |
| 专家记忆 h | 96 | GRU 递推状态，初始全零。[原专家包](assets/comparison.npz) 的索引 3 固定，无自动路由 |
| 缺帧补偿器输入 | 120 | [0,96) 上一记忆 ｜ [96,104) 上一图像矩 ｜ [104,112) 最近两拍图像矩之差 ｜ [112,114) 当前姿态 ｜ [114,116) 姿态差 ｜ [116,120) 上一条指令。姿态、指令沿用专家缩放 |
| 补偿器输出 | 8 | 估计图像矩相对上一拍的增量，逐维相加后送入原专家。连丢时递归使用预测值 |
| 专家输出 u | 4 | [0] 目标 roll、[1] 目标 pitch，各 ±80°，接口用 rad ｜ [2] 机体 yaw 角速度，±2π/3 rad/s ｜ [3] 总推力比例 [0,1] |

补偿器输入按训练均值和标准差归一化，标准差下限 0.02。网络为 120 → 128 SiLU → 128 SiLU → 8，共 33,032 个可训练参数。原专家的 90,020 个参数固定。有图像就用真实特征更新 GRU。缺帧时才调用补偿器，控制器看不到丢失的图像、未来帧或门姿真值。

## 训练与计分

采用 **JEPA 式冻结教师表征蒸馏**。完整视觉专家给出这一步应有的 96 维记忆和 4 维动作。把本拍视觉拿掉，从历史及当前姿态预测视觉特征，经同一个冻结 GRU 得到学生记忆和动作。梯度穿过专家，只更新补偿器。这里用了 [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA/tree/f0907464299f29a19844fdcae835f8a47749e5d9) 的动作条件预测思路。穿缝没有运行双意图头或 SADL，作者源码的迁移对照见下文。

| 优化或评测量 | 维度与计算 |
|---|---|
| 原专家的训练代价 | BPTT 每条轨迹得到 1 个标量。穿越项约束速度、横向和短轴位置、角速度和姿态。净空项约束碰撞盒。跟踪项含位置 3、速度 3、姿态 2、动作变化 4、角速度 3。另计低高度和未穿越恢复项。[各项公式和系数](experiments/gap/README.md#代价和梯度) |
| 补偿器动作误差 B | 4 维指令差分别除以 80° 对应的弧度值、同一弧度值、2π/3、0.5，平方取均值 |
| 记忆误差 H、视觉误差 V | H 为 96 维记忆的均方差，V 为 8 维图像矩的均方差。默认最小化 **B + 10H** 一个标量，无逐拍强化学习奖励 |
| 四步对照 | 将 B 扩展到本拍和随后三拍，教师后续观测仅用于训练。比较纯动作、加 V、加 10H。每拍部署仍只输出 4 维动作 |
| 闭环成功 | 每场一个布尔值。32 拍共 1.28 s，150 Hz 物理步，每拍先保持旧指令 4 步再执行新指令 2 步。要求穿过门板，末端 x > 0.25 m，状态有限、不触地，碰撞盒与门板重叠时净空始终严格为正。[几何检查](zuanfeng/task.py) |

每种子生成 4096 场完整轨迹，每场单独遮挡第 1–31 拍得到 126,976 个训练样本（首拍编号 0）。每步抽 1024 个，Adam 6000 步，学习率从 0.002 余弦下降到 0.0001。固定取最后一步。测试门高 55 mm。首帧保留，周期组按场随机相位每五拍丢一帧，随机组随后每拍独立以 20% 概率丢帧。

### 从发布专家重新训练

```bash
export GPU=0
r=experiments/gap/followup/docker.sh
bash "$r" --output outputs/sample-gap --seeds 911 --weights 0 10
bash "$r" verify --source outputs/sample-gap/seed911-weight10.npz --output outputs/sample-check
./gap python -m experiments.gap.followup.infer --checkpoint outputs/sample-check/specialist.npz \
  --frames outputs/sample-check/example.npz
```

需要全套对照时运行以下命令。首行包含先导、消融、独立训练、导出和复评，末步打包仅需宿主机 Python 标准库。后四行使用随库相同训练种子的权重，在原生 640×480 相机和 CPU 上复测，默认并行启动 8、12 或 24 个容器。[串行与替换权重方法](experiments/gap/native/README.md)可降低硬件要求或复核自己训练的模型。

```bash
GPU=0 bash experiments/gap/followup/reproduce
bash experiments/gap/native/launch outputs/native
bash experiments/gap/native/launch outputs/native-suite suite
bash experiments/gap/native/launch outputs/native-replica replica
bash experiments/gap/native/launch outputs/native-fresh fresh
```

## 对照实验

首轮在完整视觉上给原 GRU 加预测损失，穿越率从 58.04% 变为 57.98%。这次把预测放到传感器确实缺失的时刻。以下每行使用相同专家、补偿器结构、训练样本、场景和缺帧序列。每个动作都会改变后续状态。表中为成功次数，差值单位为百分点。

| 相机与协议 | 同预算对照 | 加入记忆监督的方案 | 配对差 [95% 区间] |
|---|---|---|---|
| 解析，周期，独立复核 | B + 0.3V，10,634/24,576 | B + 10H，11,297/24,576 | **+2.70 [1.88, 3.52]** |
| 解析，周期，固定视觉损失 | B + V，10,571/24,576 | B + V + 10H，11,111/24,576 | **+2.20 [1.38, 3.06]** |
| 原生 RGB，周期，单步 | B + 0.3V，2733/6144 | B + 10H，2880/6144 | **+2.39 [0.98, 3.81]** |
| 原生 RGB，随机，单步 | B + 0.3V，2306/6144 | B + 10H，2492/6144 | **+3.03 [1.48, 4.57]** |
| 原生 RGB，周期，新场景 | 四步动作，1094/3072 | 四步动作 + 10H，1243/3072 | **+4.85 [1.99, 7.81]** |
| 原生 RGB，随机，新场景 | 四步动作，756/3072 | 四步动作 + 10H，1007/3072 | **+8.17 [5.37, 11.00]** |
| 原生 RGB，周期，新场景 | 四步动作 + V，1207/3072 | 四步动作 + 10H，1243/3072 | +1.17 [−1.04, 3.52] |
| 原生 RGB，随机，新场景 | 四步动作 + V，967/3072 | 四步动作 + 10H，1007/3072 | +1.30 [−0.75, 3.26] |

解析相机复核用 921–926 六个训练种子、4096 个共享场景。第一行对照取四档图像矩权重中的最佳值。缺帧时记忆 MSE 从 0.001687 降至 0.000900，冻结记忆解码门短轴位置的 RMSE 从 11.21 降至 10.97 mm。六个种子的任务成功率都提高。但其他对照有更小的位置误差和更低的通过率，不能单靠一个线性探针解释收益。去掉补偿器的显式上一动作后差距很小，当前证据主要支持记忆监督。

原生单步组沿用 921–926 的权重，在 1024 个新场景复核，两种缺帧协议均为 6 个种子同向。随机缺帧下表现更好的重建对照是 B + V（2364/6144），B + 10H 相对它仍提高 2.08 个百分点 [0.59, 3.61]。随库提供的 [921 权重](experiments/gap/native/weights/seed921-weight10.npz)可按[打包说明](experiments/gap/native/README.md#单步方案的独立场景复核)直接使用。

原生四步组用 911–916 六个训练种子、512 个新场景。相对纯动作，六个种子都提高。与同时重建图像矩的对照相比，区间仍跨零。每组在训练种子和场景两个维度配对重采样 20,000 次，未校正多重比较。完整视觉时，解析相机压力测试的每种方法逐场一致，均为 2361/4096。补偿器仍无法恢复到完整视觉水平。

[解析相机的训练、消融与逐场统计](experiments/gap/followup/README.md) · [原生相机的模型、掩码和评测记录](experiments/gap/native/README.md)

## 五个分支

[第一轮记录](FIRST_ROUND.md)保留了五个原分支的提交号、[CleanJepa](https://github.com/HappyFox001/CleanJepa/tree/702caae54ec954b1df6d635d77154886d43d86bc) 和《CleanJepa_复现与具身表征分析》的版本及对照。第二轮直接调用孙俊涵等人的 [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA/tree/f0907464299f29a19844fdcae835f8a47749e5d9) 和 [SADL](https://github.com/zju3dv/SADL/tree/45dc31a0c7019231932fe28dce28d49037a8cdda) 模块或损失，按各任务提供的传感器和动作做适配。各行只在本任务内比较。链接中的指南包含状态、动作、奖励或代价、训练和闭环评测。

| 原分支 | 接口与计分 | 第二轮建议 |
|---|---|---|
| [dani-zuanfeng](experiments/gap/followup/README.md) | 14 维观测和 96 维 GRU → 4 维指令，碰撞盒完全穿过 | 仅在已知缺帧且满足上述场景条件时加补偿 |
| [dani](experiments/balloon/followup/README.md) | 65 维检测与运动历史 → 3 个角和总推力，首次接触 | 冻结后统一换头，INTACT 多接触 16/4096 场。种子与场景同时重采样的区间跨零，保留长训 BPTT |
| [dani-yopo](experiments/yopo/followup/README.md) | 96×160 深度与 9 维状态 → 150 个候选，执行 9 维终点，无接触到达 | 65% 缺测时，任务微调、加预测和 SIGReg、再加 SADL 分别 52、50、49/54。优先缺测微调 |
| [dani-crazyrl 和 dani-appo](experiments/tof/official/README.md) | 10×28 历史与 8×8 深度 → 4 维命令，按 5 项奖励和到达悬停计分 | 两个发布教师分别采样。缺少目标图像，Direct 用预测目标，效果不及训练时也用预测目标的对照。PPO 长训练保留普通动作头，加 INTACT 和 SADL 后为 92.61% → 92.90%，区间跨零。详见 [历史动作干预](experiments/tof/official/shortcut.md) |

要跑第一轮或 ToF，先从本仓库创建独立的 PPO 工作树。脚本取得固定提交和 APPO 教师，原检出保持不变。气球和 YOPO 追加实验按各自指南准备对应基底。原生相机和穿缝补偿实验直接使用本仓库。

```bash
python3 experiments/verify_results.py
bash experiments/prepare "$PWD" ../crazyflow-tof-je
cd ../crazyflow-tof-je
experiments/tof/run build
TOF_GPU=0 experiments/tof/official/reproduce
```
