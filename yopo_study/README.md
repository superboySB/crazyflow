# YOPO 深度避障中，学会预测下一段视觉变化能帮助选轨吗？

在原生 YOPO-Simple 里飞行，先用原版模型示教，再微调 `dani-yopo` 的两阶段模型。同一训练种子的各组共享示教、初始权重、采样索引和规划接口。主指标是独立地图上中心未碰撞且按时到达的比例。离线检查同时回答两个问题，预测头能否对准未来的表征变化，以及策略能否更好地读取与选轨有关的信息。

**结论**　保留 `dani-yopo` 原有权重。Hybrid 的方向余弦从 JEPA 的 0.454 提到 0.762，关闭动作输入仍有 0.754。80 张未参与调参的溶洞上，Hybrid 三个种子的中心通过率 90.83%，同预算 BC 为 92.92%。这次实验没有证明额外的 Δz 监督可以提高避障成功率。

## 数据和策略接口

[固定版本的 dani-yopo](https://github.com/superboySB/crazyflow/tree/961dea95ffe161fdae2304bfdf40e63aa98fd06b) 提供原生仿真、原版教师 `assets/yopo/original/epoch50.pth` 和初始学生 `assets/yopo/jax/policy.pth`。两者均在原生仿真中用 Torch 推理。教师和学生按相同的方式解码、选轨和控制。

**本实验是单目深度避障**，独立于仓库里的 RGB 钻缝实验。

| 数据 | 单次规划的形状、顺序和单位 |
| --- | --- |
| 仿真状态 | 每 10 ms 读位置 xyz（m）、实测速度 xyz（m/s）、姿态四元数 xyzw，共 10 维。另维护上次控制的期望位置、速度、加速度及偏航角。 |
| 深度 | 原生 CUDA 相机 33 Hz，轴向深度图 `90×160` 像素，数值单位为米。最近邻变为 `96×160`，截到 20 m 再除以 20。用 8 位图修复缺失及小于 0.04 m 的像素，网络读 `[1,96,160]`、范围 0 到 1。 |
| 运动和目标 | 相机系 9 维，依次为实测速度三维除以 6、上次期望加速度三维除以 6、目标减期望位置三维除以 `max(距离,10 m)`。每组旋转到 15 个候选各自的坐标系，得到 `[9,3,5]`。中心格对应相机系。 |
| 策略输出 | 共 `15×10=150` 个数。每格 9 个 tanh 分量为偏航偏移、俯仰偏移、径向参数、速度 xyz、加速度 xyz。第 10 个是 softplus 非负预测代价。 |
| 选定轨迹 | 代价最小格。第 r 行第 c 列从 0 编号，锚点角为 `((2−c)×18°, (1−r)×20°)`，两项角偏移各乘 15°。距离为 `5×(1+径向参数)` m，速度和加速度各乘 6 后转回相机系，得到相对位置、速度、加速度共 9 维。转到世界系后与当前状态确定一条 `10/6` 秒的五次多项式。 |
| 低层控制 | 每 20 ms 更新 3 维期望加速度和 1 维期望偏航。原生 HGDO、SO(3) 控制器驱动 4 个电机，动力学积分步长 1 ms。下一帧深度到来时重规划。 |
| 奖励 | 无强化学习奖励向量，学生回归教师给出的 15 组轨迹参数和代价。中心碰撞、球接触和到达时间仅参加评测。 |

## 对照设计

[采集器](flight.py) 在教师预热后记录每个真实回调。每张地图保存一个 `npz`，键为 `depth`、`obs`、`end` 和 `cost`，首维都是该航段的规划帧数。数据来自原生闭环，保留失败示教直至终止。

用 10001–10128 的 128 张溶洞训练，10129–10144 的 16 张验证。教师在训练组中心成功 126/128，验证组 16/16。[逐图记录](results/demos/report.json) 共 44,802 帧。每条样本取同一航段从 t 到 t+5 的窗口，间隔约 0.15 秒。去掉各航段最后 5 个无法配对的起点，训练和验证分别有 39,356 和 4,726 个窗口。

[训练器](train.py) 冻结 ResNet-18 的卷积主干到 layer4 以及所有 BatchNorm 统计，缓存每帧 `[512,3,5]`。只微调共享视觉投影 `512→64` 和策略头 `73→256→256→10` 的 1×1 卷积。策略头直接使用投影特征和 9 维状态。视觉表征 z 为投影结果展平后做 L2 归一化的 960 维向量。固定初始投影给出目标 z⁰。缓存时核对分段编码与完整前向一致。

- **BC** 对所有 15 格做教师蒸馏。损失是 9 维参数 Smooth L1（β=0.1）、代价 Smooth L1（β=0.2）以及 0.1 倍的 `KL(教师 || 学生)` 之和。两组分类概率均由负代价除以 0.15 后做 softmax。
- **JEPA** 在 BC 上加 `λ × mean(‖z_t + m − z⁰_{t+5}‖²)`。每帧规划动作由选中格的 15 维独热编码及其 9 维归一化终端参数组成。预测头把 `30 z_t`、当前中心格状态和之后实际采用的 5 个规划动作（t 到 t+4）拼为 1089 维，经过两层宽 512 的 MLP，输出除以 30 得到 960 维 m。
- **Hybrid** 在 JEPA 上加 `λ × tangent_hybrid_loss(m, z⁰_{t+5} − z⁰_t)`。采用 [open_solved_jepa 的损失系数](https://github.com/vanwayplus/open_solved_jepa/blob/06d9d051a2b2f953822b526c07afe4f863726a92/src/train.py)，方向、分量 Smooth L1、范数 Smooth L1、线性 CKA、批内成对差向量方向分别取 1、2、1、0.6、0.5。两项 Smooth L1 的 β 都是 0.05。[实现](tangent.py) 由[参考损失](https://github.com/vanwayplus/open_solved_jepa/blob/06d9d051a2b2f953822b526c07afe4f863726a92/src/cka_losses.py)改编，使用等价的样本 Gram 矩阵以降低 960 维 CKA 的开销，见 [MIT 许可](LICENSE-open_solved_jepa)。
- **NoAct** 和 Hybrid 同结构，训练、验证都将动作块置零，用来检查只靠当前视野和运动信息能否预测变化。

这里把动作作为预测条件，梯度通过当前 z 回传到视觉投影，固定未来目标。任务没有语言指令，没有使用 SigLIP、语义分支、SADL 或原参考的逆动作解码器。实验只检验动作条件表征预测和切向量对齐的迁移。部署时只导出原 YOPO 网络，推理不读取任何教师输出、未来帧或未来动作。

## 复现步骤

Linux x86-64，Git、Docker、支持 CUDA 12.8 的 NVIDIA 驱动和容器运行时。先在仓库根目录构建训练镜像。下面命令进入 `yopo_study` 后不再换目录。已有主实验训练镜像可以跳过第一条构建。

```bash
docker build --network host -t cf-flight:torch -f flight/torch.Dockerfile flight
cd yopo_study
./prepare.sh
docker build --network host -t crazyflow:dani-yopo-native sim2sim/yopo
export GPU=7
```

`prepare.sh` 从固定提交提取原生模拟器和约 90 MB 的两套权重到本目录，缺少提交时从 origin 拉取。训练和原生仿真用不同镜像。

实测训练复用了已有的 `ndm-gym:causal-cu128`，Python 3.12.16、Torch 2.11.0+cu128、NumPy 2.3.5，训练卡 RTX PRO 5000 72GB Blackwell。公开构建配方沿用相同的 Torch wheel 与 NumPy 版本，已在该镜像中用 CPU 检查四组反向传播。原生仿真用 `crazyflow:dani-yopo-native` 的 CPU Torch 2.7.0 和 GPU 相机。

共享服务器的内核驱动与默认用户态库版本不一致，实测通过自定义 `GPU_RUNNER` 只读挂载匹配的 580.126.20 库，按 GPU UUID 映射设备。正常环境不设置该变量，`run.sh` 使用 Docker 的 `--gpus`。只有遇到相同的库版本问题且旧库还在时，才从本目录执行 `export GPU_RUNNER="$PWD/../docker/run-matched-driver"`。

### 采集与短训

输出目录必须是新路径。采集约 706 MiB，训练导出每个模型约 44 MiB。内存紧张可以调低 `--workers`，它影响并发地图数。随机种子、时间步与地图保持不变。

```bash
./run.sh flight --record assets/yopo/original/epoch50.pth \
    --out outputs/demos --seed 10001 --count 144 --workers 12
./run.sh train --out outputs/short-probe --weights 0.02 0.1
./run.sh flight --out outputs/short-dev --seed 10129 --count 16 --workers 8 \
    assets/yopo/jax/policy.pth outputs/short-probe/*.pth
```

种子 31，300 步。每批 256 个有放回抽样的窗口。所有组用 AdamW，策略侧学习率 0.00015，预测头 0.0005，权重衰减 0.001。开启确定性算法，关闭卷积 TF32。验证前向不更新模型。初始学生在 16 张验证图上中心 / 球通过为 16 / 14。短训选用 0.1 做后续等权重对照，理由是 Hybrid 此时的中心通过数、选轨一致率和方向余弦均高于 0.02 组。单独的 JEPA 在 0.02 组中心多过 1 张。

| 300 步 | 选轨与教师相同 | Δz 余弦 | 中心 / 球通过数，各 16 次 |
| --- | ---: | ---: | ---: |
| BC | 36.63% | 无预测头 | 14 / 10 |
| JEPA 0.02 | 36.67% | 0.433 | 13 / 9 |
| JEPA 0.1 | 36.90% | 0.434 | 12 / 9 |
| Hybrid 0.02 | 36.44% | 0.691 | 13 / 12 |
| Hybrid 0.1 | 36.90% | 0.705 | 14 / 10 |

[短训与探针](results/short-probe/report.json) · [验证图逐次飞行](results/short-dev/report.json)。在同机独立重采了 10001，整段 npz 逐字节相同。重跑短训的 5 个策略文件 SHA-256 也全部一致。线性求解的浮点误差会影响个别接近并列的探针选轨结果。

还可以将 Hybrid 的辅助项权重归零，检查它与 BC 是否使用完全相同的数据和更新。[本次对照](results/sanity/report.json) 的 133 个参数和缓冲区逐张量相等。两个文件因内部归档名不同，直接比较文件哈希没有意义。

```bash
./run.sh train --out outputs/sanity --weights 0 --modes bc hybrid
docker run --rm -v "$PWD/outputs:/data:ro" --entrypoint python crazyflow:dani-yopo-native -c '
import torch
def load(name):
    return torch.load("/data/sanity/"+name+"-0-31.pth", map_location="cpu", weights_only=True)
a, b = load("bc"), load("hybrid")
assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
print(len(a), "matching tensors")
'
```

### 长训、单次推理和新地图评测

重置到相同初始学生，3 个种子各跑 4 组，每组 3,000 步、768,000 个训练窗口。只评测最后一步。所有组复用同一张地图与初始观测，重新初始化规划器、控制器和飞机。

```bash
./run.sh train --out outputs/long --weights 0.1 --steps 3000 \
    --seeds 31 47 59 --modes bc jepa hybrid noact

# 单次推理，按教师采集时的格式保存每帧输入、输出
./run.sh flight --record outputs/long/hybrid-0.1-31.pth \
    --out outputs/example --seed 13001 --count 1 --workers 1

# 同一批权重分别飞 80 张新溶洞和 40 张森林
./run.sh flight --out outputs/test --seed 11001 --count 80 --workers 10 \
    assets/yopo/jax/policy.pth assets/yopo/original/epoch50.pth outputs/long/*.pth
./run.sh flight --out outputs/forest --maze 5 --seed 12001 --count 40 --workers 10 \
    assets/yopo/jax/policy.pth assets/yopo/original/epoch50.pth outputs/long/*.pth

# 用 Python 标准库核对报告、配对统计和模型哈希
python3 report.py outputs
python3 report.py results
```

单次推理读取深度与状态，保存 `outputs/example/13001.npz` 和 `report.json`。[实测样例](results/example/report.json) 共 290 帧，8.79 秒到达，两种判据均通过。该图只用于演示，不计入下文的评测。用下面的命令查看首次规划选择的格子和归一化终端参数，实测选中第 2 行、第 2 列（从 0 编号）。

```bash
docker run --rm -v "$PWD/outputs:/data:ro" --entrypoint python crazyflow:dani-yopo-native -c '
import numpy as np
d = np.load("/data/example/13001.npz")
i = int(d["cost"][0].argmin())
print("cell", divmod(i, 5), "end", d["end"][0].reshape(9, 15)[:, i])
'
```

## 结果与解释

### 视觉变化预测和选轨

[长训逐次记录](results/long/report.json) 给出每 100 步的当前批损失及最后一步的验证值。下表按训练种子等权平均。余弦和 CKA 对齐目标为固定初始表征的增量。错配动作时，将每个验证批的动作块沿批维循环移动半批。验证批按采集顺序排列，最多 512 个窗口，批内 CKA 按窗口数加权汇总。

| 3,000 步 | Δz 余弦 | 错配动作余弦 | Δz CKA | 未来向量平方误差 | 线性探针选轨一致率 | 策略选轨一致率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BC | — | — | — | — | 43.22% | 42.81% |
| JEPA | 0.454 | 0.431 | 0.741 | 0.0880 | 43.23% | 42.16% |
| Hybrid | 0.762 | 0.721 | 0.813 | 0.1042 | 43.31% | 42.45% |
| NoAct | 0.754 | 0.754 | 0.804 | 0.1081 | 43.31% | 42.54% |

复制当前固定表征的未来向量平方误差为 0.2214。线性探针固定每个模型的 960 维 z，加上 9 维当前状态，按训练集统计量逐维标准化，岭回归预测 15 个教师代价减去该帧 15 格均值，正则系数为训练窗口数乘 0.01。只在验证图比较最小代价格。初始模型的探针一致率为 42.17%，策略一致率 23.93%。

**Hybrid 对准了变化方向，动作的额外贡献有限。** 相比 JEPA，Hybrid 余弦上升 0.308，未来向量平方误差反而更大。屏蔽动作后仍有 0.754 的余弦，说明当前图像和运动状态已包含较强的短时预测信号。Hybrid 比 BC 的探针一致率仅高约 0.09 个百分点，策略一致率低约 0.36 个百分点。这里的余弦、CKA 测量预测头，和策略读取几何信息的能力应分别看待。

### 原生闭环

飞机从 `(0,0,2)` m 配平悬停起步，目标为 `(50,0,2)` m。25 秒内进入目标 5 m 范围且未接触为成功。中心判据按机体中心进入占据体素，球判据使用半径 0.322 m 的包络。球接触后继续飞至中心碰撞、到达或超时，起点球接触也保留。主指标是中心成功率，同时报告球包络结果。两者都只针对仿真。

[溶洞逐图结果](results/test/report.json) · [森林逐图结果](results/forest/report.json)。每格给出通过次数与总次数。初始学生和教师各飞一次，四个微调组按 31、47、59 三个训练种子各飞一次。森林没有参与本次微调，原始权重已有森林训练背景。

| 权重 | 溶洞中心 | 溶洞球包络 | 森林中心 | 森林球包络 |
| --- | ---: | ---: | ---: | ---: |
| 初始学生 | 74/80 | 51/80 | 38/40 | 27/40 |
| 原版教师 | 79/80 | 55/80 | 39/40 | 26/40 |
| BC | 223/240 | 124/240 | 110/120 | 74/120 |
| JEPA | 216/240 | 127/240 | 113/120 | 76/120 |
| Hybrid | 218/240 | 127/240 | 113/120 | 71/120 |
| NoAct | 223/240 | 131/240 | 111/120 | 78/120 |

溶洞中有 12 张在起点就发生球接触。Hybrid 的中心通过数按训练种子为 72、72、74，同顺序 BC 为 72、74、77。两组配对后，Hybrid 单独通过 6 次，BC 单独通过 11 次。中心成功率差为 **−2.08 个百分点**，95% 区间 [−5.83, +1.25]。球包络差为 +1.25 个百分点，区间 [−5.83, +8.33]。两种判据都没有确认收益。

**BC 在共同成功的溶洞上更快，球包络通过率也更低。** 相对初始学生，BC 在共同中心成功的 209 对溶洞飞行中，配对用时差中位数为 −1.04 秒。与此同时，球包络成功率低了 12.08 个百分点，区间 [−21.67, −2.50]。单看共同成功航段的速度，会忽略这部分损失。

**森林上出现小幅中心收益，但还不足以更换策略。** Hybrid 和 JEPA 各比 BC 多通过 3 次，中心差都为 +2.50 个百分点，区间 [0.00, +5.83]。Hybrid 相对 BC 的球包络差为 −2.50 个百分点，区间 [−10.00, +3.33]。两者中心通过率 94.17%，初始学生为 95.00%。这次森林测试没有显示加入切向量对齐比单独 JEPA 有额外优势。

[报告脚本](report.py) 先在每张地图内对相同训练种子的成败差取均值，再按整张地图有放回抽样 20,000 次，固定随机种子 20261214，取 2.5% 与 97.5% 分位数。区间只反映给定三组模型时的地图采样不确定性。它们不能代表换一批训练种子的波动，也没有做多重比较校正。
