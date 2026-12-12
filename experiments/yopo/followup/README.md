# YOPO 单帧深度缺测 · 作者版 SADL 对照

**在这项深度缺测任务上，推荐直接用带遮挡的深度数据微调 YOPO 编码器。** 在新的 18 张地图上，65% 随机缺测时，无接触到达数为 52/54。增加表征预测及 SIGReg 后为 50/54，再加 SADL 后为 49/54。SADL 提高了编码器激发容量，未改善深度解码和闭环表现。这些结果仅覆盖单帧规划任务。

本实验直接调用孙俊涵等人的 [SADL 官方仓库](https://github.com/zju3dv/SADL/tree/45dc31a0c7019231932fe28dce28d49037a8cdda) 的 PyTorch 损失与梯度。数据是独立的静态深度视角，不含动作序列。适配时以同视角完整图像的表征作为预测目标，在训练时比较加入预测和加入 SADL 的各自影响。保留 YOPO 的原规划器、候选选择和推理输入。没有加载作者的四任务模型，也没有复现整套 INTACT 控制系统。

## 复现步骤

使用 Linux、Git、Docker、NVIDIA 驱动和 Container Toolkit。下面命令从本实验所在仓库的根目录运行，工作树与输出目录请选择新路径。已有匹配版本的源码和采集数据时，可以跳过已完成的步骤。

```bash
export EXP="$PWD/experiments/yopo/followup"
export YOPO_ROOT="$(dirname "$PWD")/yopo-ea52563-official"
export SADL_ROOT="$(dirname "$PWD")/SADL-45dc31a"
export YOPO_GPU=0
export YOPO_IMAGE=crazyflow:yopo-sadl-ea52563
rev=ea52563a30898d1b1f95d9245ff143dcbc96e00f
git cat-file -e "$rev^{commit}" 2>/dev/null || git fetch origin dani-yopo
git worktree add --detach "$YOPO_ROOT" "$rev"
git clone https://github.com/zju3dv/SADL.git "$SADL_ROOT"
git -C "$SADL_ROOT" checkout --detach 45dc31a0c7019231932fe28dce28d49037a8cdda
(cd "$YOPO_ROOT" && ./yopo setup --device gpu)
```

本次使用本机 RTX 4070 Ti SUPER 和已有镜像 `crazyflow:dani-yopo`，镜像 SHA256 为 `3e8121ff4541e663e2be7fdfd187905cbfab06b0709f9bd1d2d1035a1dfd7c9c`。实际版本为 Python 3.12、JAX 0.12.0.1、Optax 0.2.9、PyTorch 2.7.0+cpu、MuJoCo 4.0.0。[启动器](run) 只暴露一张 GPU，关闭 JAX 预分配，分配上限为 13.5% 显存，CPU 配额为 3 核。主干由 JAX 在 GPU 执行，作者损失由 PyTorch 在 CPU 执行。SADL 与 YOPO 源码均只读挂载，并且按 [作者代码校验表](author.sha256) 和 [YOPO 校验表](yopo.sha256) 检查。所有模型与报告写入 `$YOPO_ROOT/outputs`。

### 采集和训练

```bash
"$EXP/run" -m crazyflow.yopo.collect --output outputs/jepa-data \
  --seed 2201 --maps 4 --pillars 2 --frames 1024 --batch 16
"$EXP/run" /experiment/official.py --data outputs/jepa-data \
  --output outputs/yopo-official --steps 192 --seeds 3072 3073 3074
```

这里复用 [4 张地图的采集数据](evidence/data.sha256)。前 2 张是柱阵，后 2 张是森林。训练只使用前三张地图，第 4 张整图留作测试。各组从 [dani-yopo 的已训练模型](https://github.com/superboySB/crazyflow/blob/ea52563a30898d1b1f95d9245ff143dcbc96e00f/assets/yopo/jax/policy.npz) 开始。预训练方法请见 [该分支原始指南](https://github.com/superboySB/crazyflow/blob/ea52563a30898d1b1f95d9245ff143dcbc96e00f/README.md)。

每次有放回采 8 帧，配随机状态，含 1 个悬停、1 个低速和 6 个常规状态。每张图划为 6×10 个 16×16 像素块。训练时每块独立地以 50% 概率设成最大量程。每组、每个种子训练 192 步，合计 1,536 条训练样本，使用最后一步的权重。每组配对使用相同初始模型、深度图、遮挡、状态和辅助模块的随机数种子。视觉主干 AdamW 学习率 0.00001，辅助模块 AdamW 学习率 0.0005，均采用 0.01 权重衰减。冻结轨迹头和主干的 BatchNorm 运行统计。9 次微调合计 1,728 步。

### 表征对照

| 组 | 更新视觉编码器的目标 |
|---|---|
| source | 已发布的 YOPO，无微调 |
| task | 只用规划代价，计算同一套辅助模块但把返回编码器的辅助梯度清零 |
| predict | 规划代价 + 完整视角表征预测 MSE + 0.015 × SIGReg |
| sadl | predict 的全部目标 + 0.01 × SADL，除此之外与 predict 完全相同 |

[适配代码](official.py) 使用固定初始主干提取未遮挡图像的特征，逐格做 LayerNorm，作为停止梯度的 64 维目标。学生主干读取遮挡图，产生 H∈ℝ^(8×3×5×64)。每帧 15 个位置折入样本轴，统计时 H 为 120×1×64。采用 [官方 MLP](https://github.com/zju3dv/SADL/blob/45dc31a0c7019231932fe28dce28d49037a8cdda/src/model/module.py) 做 64→128→32 投影，得到按官方约定转置的 Z，形状 1×120×32。另一个 32→128→64 MLP 预测完整视角对应位置的特征。两个 MLP 均在隐藏层使用 BatchNorm1d 和 GELU，推理时移除。预测误差覆盖所有空间位置。

- [官方训练入口的正则构造](https://github.com/zju3dv/SADL/blob/45dc31a0c7019231932fe28dce28d49037a8cdda/src/engine.py#L55-L60) 使用 SIGReg 的 17 个积分节点和 1,024 个投影。采用 [官方配置](https://github.com/zju3dv/SADL/blob/45dc31a0c7019231932fe28dce28d49037a8cdda/src/matrix.json) 的系数。SADL 使用 `reference_excitation_free_energy`、ridge 0.001、SNR 9、demand_alpha 0.5。
- 直接导入 [CanonicalCapacityMatching](https://github.com/zju3dv/SADL/blob/45dc31a0c7019231932fe28dce28d49037a8cdda/src/model/collapse_study/regularizers.py#L436) 计算损失。供给为 H 的激发容量和 H 到 Z 的通道容量的较小值。需求由 Z 的激发容量和相对完全坍塌时的 SIGReg 改善程度决定。桥接项在供给不足时向 H 传梯度，不通过 Z 直接调整投影器。
- PyTorch 求出辅助损失对 H 的梯度 g，JAX 在同一参数和同一图像上重新计算 H，向规划目标加入内积 ⟨H−stop_gradient(H), stop_gradient(g)⟩。这项前向值为零，反向导数为 g。训练日志中的 `task` 是不含辅助项的规划目标，`spectral_penalty` 是未乘系数的桥接惩罚。各组均计算供给和需求，只有 sadl 使用桥接梯度。

### 状态、动作和训练代价

| 接口 | 维度与单位 |
|---|---|
| 仿真状态 | 世界系位置 3 维 m、速度 3 维 m/s、加速度 3 维 m/s²。另有相机到世界的 3×3 旋转和偏航角 |
| 图像 | 单帧前向轴深度，90×160 按最近邻改为 96×160×1，量程 20 m。训练 16 位，闭环量化到 8 位 |
| 状态向量 | 相机系速度 3、加速度 3、相对目标 3，依次除以 6、6、max(目标距离,10)，转到 15 个候选方向，形成 3×5×9 |
| 轨迹输出 | 3×5×10。每格前两维调整偏航、俯仰各 ±15°，第 3 维 u 给出径向长度 5(1+u) m，第 4–6 维给出局部三轴速度各乘 6 m/s，第 7–9 维给出加速度各乘 6 m/s²。前九维经 tanh。最后一维经 softplus 输出非负代价 |
| 执行 | 取预测代价最小的候选，解码为 9 维终点状态，生成时长 10/6 s 的五次轨迹，100 Hz 采样、33 Hz 重规划 |

训练最小化可微代价，无逐步强化学习奖励。每个候选的标量 C 等于以下 4 项之和。平滑项为 jerk 平方范数的时间积分乘 10/6⁵。加速度项为加速度平方范数积分乘 1/6³。安全项为 30 个点上 exp((1.2−d)/0.6) 的均值，其中 d 为中心 ESDF 距离，单位 m。目标项为 0.15 × [SmoothL1(目标距离−沿目标方向位移) + 0.35 × 垂直偏移长度]。规划目标是 mean(C) + mean(SmoothL1(预测代价−stop_gradient(C)))，对批内全部 15 个候选取均值，SmoothL1 阈值为 1。

### 推理和评测

```bash
# 无缺测的单回合推理
"$EXP/run" -m crazyflow.yopo.evaluate play --headless --seed 15401 \
  --checkpoint outputs/yopo-official/task-3072.npz --output outputs/yopo-official/inference

# 冻结探针与 65% 缺测闭环
"$EXP/run" /experiment/probe.py
"$EXP/run" /experiment/flight.py --episodes 18 --seed 15401 --drop 0.65 --workers 3
"$EXP/run" /experiment/verify.py
"$EXP/run" /experiment/summary.py outputs/yopo-official
```

[单次推理记录](evidence/inference.json) 对应原版 YOPO 的无缺测接口。task 种子 3072 在地图 15401 用 9.03 s 无接触到达。这一次不并入以下压力测试。

[闭环脚本](flight.py) 逐个读取原始 NPZ 和 9 份微调 NPZ，直接调用该分支的 MuJoCo 场景、规划器和单回合推理。起点 (−25,0,2) m，目标 (25,0,2) m，直飞路径上至少 1 根柱子，场景共 100 根。每帧深度的各块独立以 65% 概率置为最大量程。每个模型在每张图上重置相同的缺测序列，每张地图检查首帧及初始状态散列。25 s 内进入目标 5 m 范围且未发生半径 0.322 m 球包络接触为主要成功判据，另报中心碰撞。包络接触后仍模拟到中心碰撞、到达或超时。每回合记录最小中心距离和终止时刻。使用运动学仿真，没有运行原生动力学或真机。

[冻结探针](probe.py) 以第 3 张地图的 1,024 帧拟合，对第 4 张地图的 1,024 帧测试。每帧 15 个位置，各由 64 维 H 预测对应 32×32 像素区块的干净深度第 10 百分位数。特征按拟合集标准化，岭回归系数 1。激发容量由作者实现的 `_relative_excitation_capacity_fraction` 直接计算。以下是 3 个微调种子的均值，原模型只评估一次。

| 块缺测 | 组 | 深度 R² ↑ | 平均绝对误差 m ↓ | 激发容量 |
|---|---|---:|---:|---:|
| 0% | source | 0.68741 | 0.74608 | 0.50273 |
| 0% | task | 0.72341 | 0.69950 | 0.46264 |
| 0% | predict | 0.72434 | 0.69834 | 0.46137 |
| 0% | sadl | 0.72321 | 0.70002 | 0.46330 |
| 50% | source | 0.58353 | 0.86372 | 0.44848 |
| 50% | task | 0.65856 | 0.77321 | 0.48072 |
| 50% | predict | 0.66089 | 0.77068 | 0.48024 |
| 50% | sadl | 0.66015 | 0.77190 | 0.48299 |
| 65% | source | 0.52769 | 0.92067 | 0.40906 |
| 65% | task | 0.58637 | 0.85432 | 0.47329 |
| 65% | predict | 0.58860 | 0.85194 | 0.47322 |
| 65% | sadl | 0.58788 | 0.85302 | 0.47549 |

65% 缺测下，predict 相对 task 的 R² 增加约 0.00224。再加入 SADL 后，激发容量增加约 0.00227，R² 在三个种子上分别下降 0.00131、0.00063、0.00023。单独提升激发容量不能证明编码器更擅长估计障碍距离。

[训练记录](evidence/training.jsonl) 每行是连续 32 步的均值。最后 32 步，predict 和 sadl 的输入激发容量分别为 0.34794 和 0.34944。sadl 在全部 576 步都激活了桥接项，平均目标容量在最后 32 步为 0.69493。训练统计在 120 个位置上计算，探针在一张留出地图的 15,360 个位置上计算，两者不可直接比较数值大小。

## 闭环结果与结论

以下为地图 15401–15418 共 180 个仿真回合。[逐回合记录](evidence/flight-0.65-15401.json) 含模型、地图、初态和轨迹的 SHA256。最小中心距离是每回合飞行中心至最近表面距离的最小值，表中给出其均值。若换算成球包络净空需减去 0.322 m。终止时间包含中心碰撞导致的提前结束。

| 组 | 各微调种子球包络成功数，依次为 3072、3073、3074 | 球包络成功 | 中心成功 | 最小中心距离 m | 终止时间 s |
|---|---|---:|---:|---:|---:|
| source | 未微调 | 7/18 | 12/18 | 0.333 | 6.719 |
| task | 17、17、18 | 52/54 | 54/54 | 0.834 | 8.851 |
| predict | 16、18、16 | 50/54 | 53/54 | 0.818 | 8.851 |
| sadl | 17、15、17 | 49/54 | 54/54 | 0.778 | 8.848 |

**SADL 单独增加的效果**由 sadl 与 predict 的配对差衡量。加入 SADL 后 3 次由失败变成功，4 次由成功变失败。差为 −1.85 个百分点，按整图重采样的 95% 区间为 −12.96 至 +7.41 个百分点。两者均无接触到达的 46 对中，sadl 的平均到达时间少 0.010 s。现有样本不能证明 SADL 会稳定增加或降低成功率。与直接微调相比，加入预测和 SADL 后的平均最小中心距离降低 5.56 cm。

[统计脚本](summary.py) 对 3 个训练种子的配对差逐图取均值，再固定这些模型，对 18 张地图有放回抽样 20,000 次，报告经验分布的 2.5% 和 97.5% 分位点。不能将同一组的 54 次飞行视作 54 张独立地图。该区间不含重新训练的波动。[汇总结果](evidence/summary.json) 可直接从已有记录复算，不需要下载模型或使用 GPU。

```bash
python3 "$EXP/summary.py" "$EXP/evidence"
```

[校验结果](evidence/verification.json) 核对了作者代码导入路径、逐模型冻结参数、初始观测一致性和测试地图唯一性。使用人为低激发特征额外检查梯度，SADL 使 H 的梯度变化范数为 0.002179，投影器和预测器参数梯度变化均为 0，JAX 注入梯度的最大绝对误差为 0。所有 9 个训练模型均只改变视觉主干的 64 个参数张量。

这是一项受控的单图适配实验。任务本身给出 15 条候选的可微障碍距离与目标代价，直接遮挡微调已使模型能从剩余深度线索中规划。拟合干净视角的特征、增加激发容量都不直接保证最低预测代价的那一条轨迹能保留更大净空。未测真实相机缺测、时序动作世界模型或多任务表征共享，结果不能外推到这些条件。
