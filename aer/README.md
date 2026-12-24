# Aer-JEPA 单柜实验手册

[双柜绕障、Micro 模型和高柜纠偏请查看新版手册](CHALLENGE.md)。

**用一句指令让飞机绕开遮挡，停到指定的门前。** [四组同步回放](assets/doors.mp4)里的房间编号是 2、5、6、26。每组都从同一个初态起飞，左屏去红门，右屏去蓝门。第 2 间从起点看不到完整的门，第 5、6 间的高柜分别挡在左右两侧，第 26 间把红蓝门的位置对调并加宽障碍。

[![房间 2 的红蓝门指令对照](assets/doors.gif)](assets/doors.mp4)

回放的两侧图像按控制时刻的真实位姿和相同视场重新渲染，便于看清细节。中央俯视图和目标圈属于回放标注，策略只看 96 × 64 的前视 RGB。单条指令的 `aer.fly` 视频直接放大网络输入。

这是基于 [Open Solved JEPA](https://github.com/vanwayplus/open_solved_jepa) 和 [Crazyflow 9e85b64](https://github.com/learnsyslab/crazyflow/commit/9e85b645e20def1cce7c7da840e8bd6d2fe4b487) 的独立仿真实验。参考演示中的双摇杆显示了控制方向，无法据此确定原机的底层协议。本实现选择绝对姿态和总推力设定值。范围限于已起飞的短程室内导航、静态障碍、红蓝两种门、文字指令和门前悬停。语音识别、真实传感器估计、穿门和实机飞行尚未验证。

## 先飞一次

按 [SETUP.md](SETUP.md) 第 1 至 3 节准备环境，激活虚拟环境并从本仓库根目录执行命令。`AER` 指向数据盘工作目录。用附带的 16 条指令时，第 3 节下载命令可以省去 `--siglip`，无需下载语言模型。训练和批量复现用 CUDA，单次飞行可用 CPU。

```bash
export RUN="$AER/runs/doors"
mkdir -p "$RUN"
python -m aer.pilot --checkpoint aer/assets/tiny-fork.pt --text aer/assets/prompts.pt \
  --export "$RUN/tiny.pt" --device cpu --benchmark --iterations 1000

python -m aer.fly --checkpoint "$RUN/tiny.pt" --split test --room 2 \
  --instruction 'fly to the blue door' --out "$RUN/blue.mp4"
python -m aer.fly --checkpoint "$RUN/tiny.pt" --split test --room 2 \
  --instruction 'fly to the red door' --out "$RUN/red.mp4"
```

查看 `hover_confirmed_at`、`stop_confirmed`、`collision`，同时核对悬停颜色、停止信号和接触情况。`--room` 范围为 0 至 511。若指令不在[模板表](language.py)内，用 `python -m aer.setup_refs --root "$AER" --siglip` 安装冻结的编码器，启动时只编码一次。下例在房间 2 实测停在红门前，单例不代表任意语言泛化。

```bash
python -m aer.fly --checkpoint "$RUN/tiny.pt" --split test --room 2 \
  --encoder "$AER/models/siglip-base-patch16-224" \
  --instruction 'Please approach the red door and hover there.'
```

### 与 Crazyflow 对接

[单机示例](fly.py) 使用 [Flight](physics.py) 封装 `Sim(n_worlds=1, n_drones=1, drone=Drone.cf21B_500, dynamics=Dynamics.so_rpy, control=Control.attitude)`。下面的完整示例构造一次 [Pilot](pilot.py)，每次任务重置上条指令。

```python
import os
from pathlib import Path

import torch

from aer.evaluate import HOLD
from aer.physics import Flight
from aer.pilot import Pilot
from aer.render import render
from aer.task import STEPS, contact, sample

pilot = Pilot(Path(os.environ["RUN"]) / "tiny.pt", "fly to the blue door")
scene, initial, _, _ = sample(1024, "test", layout="mixed")
room = scene[4:5]  # 房间 2，每间有两条配对记录
flight = Flight(initial[4:5])
previous, count = None, 0
try:
    for tick in range(STEPS):
        state = flight.state
        rgb = render(torch.from_numpy(room), torch.from_numpy(state.copy()))[0].numpy()
        command = pilot(rgb, state[0, 2:], previous)
        flight.step(command.attitude[None])
        previous = command.normalized
        count = count + 1 if command.stop >= 0.5 else 0
        if contact(room, flight.trace).any() or count == HOLD:
            break
    print(tick + 1, command.attitude, command.stop)
finally:
    flight.close()
```

上例只演示闭环控制。`aer.fly` 还会在结束后核对实际悬停位置。模型一次输出 `[roll, pitch, yaw, thrust]`，单位为 rad 和 N。归一化值裁剪至 ±1 后，前三项分别乘 0.28、0.28、0.80，推力为悬停推力约 0.450 N 加上 ±0.150 N。另一个标量预测停止概率。无需航点、局部规划器、额外 ToF 策略或手写横向控制器。Crazyflow 的拟合姿态动力学仍在运行，模型不直接输出电机 PWM。

`state[0, 2:]` 包括高度、三维速度、滚转/俯仰/偏航和三轴角速度。`sensors` 将水平速度转到航向坐标系，再加入前一条归一化控制量。仿真提供理想状态，未模拟完整的状态估计系统。策略没有水平位置、地图、深度、障碍几何、目标点、场景编号或未来帧。

## 复现权重、评测与回放

```bash
bash aer/reproduce.sh replay
bash aer/reproduce.sh ablate
python -m pytest -q -p no:cacheprovider aer/tests
```

- `replay` 加载发布的 JEPA 与匹配 BC，分别飞 `test` 和 `shift`。它在 `$RUN/scores` 保存逐次轨迹与 JSON，重新积分 JEPA 标准测试记录，并写出 `$RUN/doors.mp4`。训练检查点保留预测器，部署时自动剥离。
- `ablate` 只改观测或指令，保持评分目标与碰撞体不变。各模式的定义和成绩见下表。
- [原始成绩汇总](assets/results.json) 保留各实验的种子、训练预算、选中步数、权重 SHA-256、成功、双指令成功、碰撞、超时、错停和配对胜负。`ht` 为 Tiny JEPA，`htc` 为匹配 BC，`hn` 为未来预测损失置零，末位数字为种子。`hs0` 和 `hb0` 分别为 Small、Base，`mt18` 为较低观察高度的对照。

### 从零训练

```bash
# 先生成一份共享数据，再分别训练各组
bash aer/reproduce.sh data
bash aer/reproduce.sh train fork 0 tiny
bash aer/reproduce.sh train bc 0 tiny
bash aer/reproduce.sh train no-forward 0 tiny
bash aer/reproduce.sh test "$RUN"/tiny-*-0/best.pt

# 独立核对房间交集、500 Hz 轨迹、悬停、碰撞和侧向通过
python -m aer.audit "$RUN/scores/assets-tiny-fork-test-normal-mixed.npz" \
  --data "$RUN/survey"
```

`data` 使用空数据目录，生成数据后可供多组共用。训练目录已有配置时应设置新的 `RUN` 或使用不同的种子。需要从 Google 原始权重重新计算指令时，先按安装说明获取 SigLIP，再运行以下命令，后续 `train` 和 `test` 会读取 `TEXT`。精确重放已发权重时建议使用随附的缓存。

```bash
export TEXT="$RUN/prompts.pt"
python -m aer.language --model "$AER/models/siglip-base-patch16-224" \
  --device cuda --out "$TEXT"
```

三种子对照把 `0` 换成 `1` 和 `2` 重复三种方法。规模对照执行 `bash aer/reproduce.sh train fork 0 small` 和 `bash aer/reproduce.sh train fork 0 base`。最后用 `bash aer/reproduce.sh test "$RUN"/*/best.pt` 对选定的检查点统一评测。所有命令在已分配的单卡上运行，不会自行选择其他卡。

## 训练到底学了什么

1. **示教**。按固定种子生成 16 × 1,024 次带扰动的飞行。训练时专家能读到柜子位置和目标，生成姿态与推力标签，并记录加噪后实际执行的动作。保留无碰撞且末段稳定的 16,048 条轨迹，来自 8,188 个房间。显式升高观察只出现在专家中，测试时由网络自己发出升力指令。
2. **动作条件转移**。从相同状态复制两架飞机，对示教动作施加相反扰动，各保持 4 个控制周期，在 Crazyflow 中分别积分 0.20 秒。训练使用 131,072 对分叉，验证使用 2,048 对。两条分支中有碰撞则整对剔除。预测器拟合两个未来表征及其差值，目标停止梯度。上一条指令只进控制头，不能由未来状态编码器直接读取答案。
3. **语言与控制**。从零训练 [Camera](model.py)，从 [Open Solved JEPA](SETUP.md) 引入 SpatialSoftmax、居中切向量头和线性 CKA，使用 SADL 的 ARPredictor、SIGReg、IntentActionActor 等模块。冻结 SigLIP 文本向量按 12 条训练指令均值居中，将语言意图对齐到相邻 50 ms 的表征变化。粗网格颜色查询和机载状态也进入动作头。部署只看当前一帧与上次指令，不在线搜索轨迹。
4. **损失和对照**。主损失为 4 倍动作 Smooth L1 加 0.1 倍停止 BCE。再加 0.18 倍辅助损失，包括 0.16 倍分叉预测、逆动力学、切向量对齐和 SIGReg，具体缩放见 [训练循环](train.py) 和 [模型](model.py)。`no-forward` 保留分叉计算，只把其损失权重设为 0。`bc` 使用同一部署结构、同种子初始化和相同示教窗口，去掉所有辅助目标，训练计算量较低。
5. **选模**。每组 18,000 步，batch 192，连续 3 帧作为训练窗口，AdamW，学习率 0.00035，预热和余弦退火。每 1,000 步及初期检查固定验证窗口，按 4 个归一化动作的 MAE 之和加 0.15 倍停止 BCE 取最低值。部署选用混合验证集成功 512/512 的最小模型，保留预先确定的种子 0。不同硬件、库和训练随机性可能影响重训结果。

### 训练场景与独立评测

- `mixed` 每 8 间含 1 间空房、1 间中央矮柜、2 间中央高柜和 4 间偏置高柜。门距房间原点 4.35 至 5.85 m，高柜高 1.86 至 1.98 m。侧向门位置、柜子宽深、外观、光照和初始状态都随机化。门颜色和左右位置没有固定绑定。
- 训练、验证、测试和加难集分别用 92001、72001、52001、32001 作为初始种子。验证集有独立示教用于选模。`test`、`shift` 没有训练或选模示教。用完整的 18 维场景参数核对，两个测试集各自与训练、验证房间的交集都为零。仍共享同一种程序化场景生成器。
- `shift` 把前墙移至 5.85 至 6.35 m，高柜加至 1.98 至 2.13 m，放宽初始横移与偏航，并换成训练未见的 `please fly up to the … door`。这一组同时改变多项条件，无法用它单独估计语言泛化。
- 固定 `--layout mixed --count 1024` 后，每个测试集有 512 间房，每房两次独立飞行。`both` 统计两次都成功的房间数。更改 `count` 会改变采样结果。`blocked` 指起点到目标点的三维线段上，181 个等距球心样本中有接触。
- 单次最多 170 帧，8.5 s。每个 20 Hz 控制步执行 25 次物理积分。半径 0.105 m 的球体在 500 Hz 下逐次检查柜子、四壁、地板和天花板。碰撞优先判负。悬停点在门前 0.65 m、高 1.25 m。连续 10 帧停止概率 ≥ 0.5 且执行后水平误差 < 0.45 m、高度误差 < 0.28 m、速度 < 0.35 m 才算成功。提前停、错门、超时、碰撞均算失败。没有靠真值强制刹车。

## 哪些变化真正影响结果

发布模型标准测试 1,024 次全部成功，平均用时 6.78 s，终点平均三维误差 1.72 cm。626 条直线会撞柜的飞行全部成功。在最接近柜体中心横截面的控制帧，这 626 架次都从柜体侧面留足了机身半径。加难集成功 994 次，其中 491 间房红蓝两次都成功。失败包括 2 次碰撞、5 次超时、23 次错误停止，其中 22 次停在另一扇门。

| 只改推理条件，每列共 1,024 次 | Tiny JEPA 成功 | 同结构 BC 成功 |
|---|---:|---:|
| 正常 | 1,024 | 1,023 |
| 未训练的措辞 `stop by the … door` | 1,024 | 1,023 |
| RGB 延迟一帧，机载状态保持当前时刻 | 1,024 | 1,023 |
| RGB 与机载状态同时加零均值高斯噪声 | 1,019 | 1,017 |
| RGB 去掉柜子，物理碰撞体不变 | 739 | 740 |
| 灰度图 | 483 | 628 |
| 语言替换为训练指令均值 | 510 | 512 |
| 交换红蓝指令，按原目标计分 | 0 | 0 |
| 只交换切向量头的语言输入 | 0 | 5 |
| 只交换粗网格颜色查询的语言输入 | 1,023 | 1,013 |

去掉柜子图像后，JEPA 出现了 285 次碰撞。交换整条指令后，JEPA 全部在对侧门满足悬停条件。两条语言输入的冲突测试说明，选择哪扇门主要依赖切向量头。它不能证明某一种训练损失单独带来了改进。`noise` 用像素标准差 5、速度 0.03 m/s、高度 0.02 m、姿态 0.005 rad、角速度 0.02 rad/s 的独立扰动。详见 [evaluate.py](evaluate.py)。

### 训练消融

较低观察高度的 Tiny 对照在混合验证集成功 464/512，碰撞 48 次。改进版将专家巡航参考高度从 1.81 m 提到 1.99 m，把开始水平运动的高度从 1.50 m 推迟到 1.89 m，达到 512/512。两组采用同一批初始房间、训练步数、种子和损失，筛选后分别保留 16,307 和 16,048 条示教。复现较低观察高度时，把 `aer/reproduce.sh data` 中的 `--survey` 改为 `--peek`，单独指定新 `RUN` 重新生成数据，再训练相同 Tiny。

| 每组各 1,024 次，种子顺序 0 / 1 / 2 | 标准测试成功 | 加难测试成功 | 加难测试碰撞 |
|---|---|---|---|
| 完整 JEPA | 1,024 / 1,022 / 1,024 | 994 / 975 / 962 | 2 / 1 / 5 |
| 仅移除分叉预测损失 | 1,024 / 1,022 / 1,024 | 979 / 951 / 949 | 0 / 0 / 0 |
| 同结构 BC | 1,023 / 1,021 / 1,022 | 979 / 965 / 938 | 3 / 1 / 0 |

三个种子共用相同测试房间。JEPA 相对 BC 标准测试平均多 0.13 个百分点，加难集多 1.60 个百分点。加难集共 90 次只有 JEPA 成功，41 次只有 BC 成功。三轮 JEPA 和 BC 分别发生 8 与 4 次碰撞。这些结果不足以支持更高安全性的结论。去掉分叉预测损失后，标准集的三组成功数不变。完整模型在加难集分别多成功 15、24、13 次，平均提高 1.69 个百分点，代价是碰撞从 0 增至 8 次。

### 动作预测单独检查

```bash
python -m aer.probe --checkpoints aer/assets/tiny-fork.pt \
  --forks "$RUN/survey/forks-validation.npz" --out "$RUN/probe.json"
```

[2,048 对验证分叉](assets/probe.json)中，完整观测下，两种动作和对应未来表征的匹配全部正确。相对直接复制当前表征，均方误差降低 92.85%。去掉上一条动作的结果完全相同。只留图像、清零机载状态后，配对正确率下降到 83.94%，均方误差比复制高 55.17%。这个指标只检查 0.20 秒的状态转移，不能代替飞行成功率，也不等于模型仅凭图像就能精确预测运动。

## 部署选型与后续工作

| 同一训练方案与 18,000 步预算，种子 0 | 训练参数 | 每帧参数 | 标准成功 | 加难成功 | CPU 单帧中位数 |
|---|---:|---:|---:|---:|---:|
| Tiny | 1,465,614 | 1,343,866 | 1,024 | 994 | 1.83 ms |
| Small | 3,859,158 | 3,378,114 | 1,023 | 970 | 2.78 ms |
| Base | 19,605,758 | 16,575,466 | 1,024 | 986 | 10.97 ms |

优先使用 Tiny。同一训练环境中从零复跑了完整的 18,000 步 Tiny，19 个数据文件逐字节一致，20 个记录点的损失和验证指标一致，最佳检查点的 124 个张量逐个相等。每帧 1,343,866 个参数中，视觉网络 517,169，状态编码和投影 38,848，语言切向量头 615,936，颜色查询和融合 33,216，动作头 126,152，停止头 12,545。导出时删去 121,748 个训练专用动力学参数。导出的 FP32 文件带 16 条指令，约 5.20 MiB。导出策略在两组评测上与训练权重的动作、停止概率、轨迹和判定逐项一致。

[Google SigLIP 文本塔](https://huggingface.co/google/siglip-base-patch16-224) 单独有 110,271,744 个冻结参数。若把生成新指令的编码器也计入，Tiny 为 **111,615,610**，Base 为 **126,847,210**。已知指令只需 48 KiB 的查找表，每个任务激活一个 3 KiB 向量。在线策略没有外挂预训练视觉网络。[上游数据加载器](https://github.com/vanwayplus/open_solved_jepa/blob/fe5a80305fbfded21a6a9d4c81e4aad59253b38d/src/dataset.py#L62-L91) 用 AutoModel 加载完整的 SigLIP，共 203,155,970 参数，其中图像塔 92,884,224，另有两个标量。这里仅用 SiglipTextModel 生成文本向量。16 条指令的归一化向量与完整模型的文本输出对比，最大绝对差为 2.39 × 10⁻⁷。直接调用 `aer.pilot --benchmark` 时，计时从主机端 RGB 和传感器输入开始，到主机收到弧度、牛顿和停止概率为止，不含文本编码、渲染、物理积分或视频编解码。

实测环境为单线程 AMD EPYC 9K65 和 NVIDIA RTX PRO 5000 72GB Blackwell，batch 1，预热 50 次，测量 1,000 次。Tiny 在 CPU 的 P50/P95 为 1.83/1.87 ms，在 GPU 为 1.49/1.51 ms。20 Hz 是仿真控制周期，尚未测量 Mac mini 或真实图传的端到端时延。

下一步优先把延迟、速度漂移和近距离擦碰纳入训练，按碰撞和错门单独选模。还需测试多个障碍、不同门型和全遮挡后重新定位。语言压缩可先蒸馏 615,936 参数的切向量头，保留中心化指令与动作变化的对齐，并在未见措辞和交换指令上复测。
