# 固定视场、冻结 GRU，能否从缺了一角的门框恢复控制？

**可以恢复一部分。** 原生 87° × 58° 的同相机示范上，冻结策略、训练相同大小的校正器，保留动作和图像矩监督，再加入当拍 GRU 记忆监督，穿越率从 41.54% 升到 45.77%。这是当拍表征蒸馏的增量。允许更新整个策略时，优先考虑[直接训练穿越](../fov_bptt/)。[下一拍预测](../fov_native/d455/future87.md)单独检验时序与动作条件是否必要。

## 截断何时发生

视场在起飞前固定。原 80×60 解析针孔相机横向 120°，焦距 23.094 px。4:3 组在相同角坐标下只保留居中的 w × 0.75w 个像素。代号 87 特指水平方向 ±43.5°、垂直方向 ±29°，解析保留 44×26，原生保留 350×204。两种栅格均按像素中心是否落在指定视锥内选择。不改变观测频率、曝光或飞行过程中每个像素的视线。视场和可用像素数随裁切一起变化。分辨率独立变化的影响未分离。

[固定轨迹投影](reference.py)先让原专家用 120° 画面飞行，再对同一条轨迹算包含整个门灯外包盒所需的视角。首次与门板重叠前至少 18 个物理步（120 ms）出画记为提前截断。恢复要求后来确实看全，且新动作来得及在首次重叠时生效。将 pitch 置零时保持光心、roll、yaw 不变。把门加宽时只改投影中的宽度。这些都是几何反事实，没有重新飞行。

| 目标水平视场 | 提前截断 / 4096 | 随后看全 | 置零 pitch 后提前截断 | 门宽增至 1.5 倍后提前截断 |
|---|---:|---:|---:|---:|
| 120° | 0 | 0 | 0 | 0 |
| 92.20° | 70 | 70 | 0 | 1346 |
| 81.79° | 2440 | 2440 | 3 | 3965 |
| 69.43° | 4089 | 4067 | 305 | 4096 |
| 54.91° | 4096 | 1731 | 2698 | 4096 |
| 87° × 58°，独立场景 | 4023 | 4019 | 91 | 4096 |

[4:3 逐场统计](evidence/reference.csv) · [87° × 58° 统计](evidence/d455-reference.csv)。后一组第一次提前截断的中位时刻为 0.20 s，绝对俯仰角中位数为 23.18°。查看[同一时刻宽窄图](../fov_native/d455/frames.png)和[不同策略各自的画面](../flight_pair/)可以区分投影与控制效果。

## 校正器的输入输出

一拍 40 ms。只看本拍实际可见的蓝通道，外缘一圈像素最大值超过 0.10 或全幅最大值不超过 0.03 时启用校正。原生 8 位图像取外侧 8 像素宽的边带，阈值乘 255。第 0 拍始终使用测量。触边是预警，不能当作实际出画标签。校正器没有门角、相机外的像素、未来图像或真值触发器。它使用 [128 维输入](study.py) 和 8 维输出。

| 零基区间 | 数据 |
|---|---|
| [0,96) | 上一拍控制器记忆，初始全零 |
| [96,104)，[104,112) | 上一拍实际送进 GRU 的图像矩及其与再前一拍的差。第 1 拍差为零 |
| [112,114)，[114,116) | 当前 roll、pitch 乘 3，及相同尺度的姿态差 |
| [116,120) | 上一指令减中性指令再乘 3 |
| [120,128) | 本拍从当前视场实测的 8 维图像矩 |
| 输出 [0,8) | 加到本拍实测图像矩的残差。将校正值送入原 GRU，更新 96 维记忆并输出 4 维指令 |

按训练均值和标准差归一化，标准差下限 0.02。128 → 128 SiLU → 128 SiLU → 8，34,056 个可训练参数。冻结的索引 3 专家参数、控制尺度和成功判据见[主指南](../../../README.md#输入和输出)。未触发时仍更新历史与记忆。原生评测每个控制器只能看到裁出的区域。

### 训练目标与时间顺序

教师用全幅图闭环飞行，学生训练时在相同位姿拿到窄图。用第 1–19 拍中满足触发条件的时刻，各自从教师历史预测。评测从第 0–31 拍只使用学生自己的历史。两者的分布可能不同。所有模式用相同训练预算，批量 512，Adam 学习率从 0.002 余弦下降至 0.0001，保留末步。

| 模式 | 校正器收到的监督 |
|---|---|
| b | B，4 维指令各除以量程 (80° 对应弧度、80° 对应弧度、2π/3、0.5) 后的均方误差 |
| v、v03、v3、v10 | B 加 8 维宽图图像矩均方误差 V，系数依次为 1、0.3、3、10 |
| h、h1、vh | B + 10H、B + H、B + V + 10H，H 是当拍更新后的 96 维教师与学生记忆均方误差 |
| b4、v4、h4、vh4 | 同样的单步项外，再把学生动作和记忆递推最多 3 拍，累加动作误差。随后三拍使用离线教师图像矩和姿态，超出训练段的目标不计，部署无前瞻 |
| ctrl、vf、nof、f | [预测下一拍教师记忆](prediction.py)。四组均训练预测头，分别隔离预测反传、当前动作输入和图像矩监督。每组的探针向量依次是 B、V、H、未来误差和复制当拍记忆的误差 |

raw 始终直接使用实际视场。old 仅供历史对照，触发时让旧补偿器以历史预测整拍特征，未添加随机缺帧。所有结果的动作都会改变下一拍状态。

## 配对结果

[逐场证据](evidence/) · [4:3 总计](evidence/scores.csv) · [配对差](evidence/paired.csv) · [独立复核与长训](evidence/extended-scores.csv) · [配对区间](evidence/extended-paired.csv) · [探针](evidence/extended-probe.csv)

| 解析相机 | raw | v | h | h − v，百分点，95% 区间 |
|---|---:|---:|---:|---:|
| 120° | 57.64% | 57.10% | 57.37% | +0.27 [0.01, 0.56] |
| 92.20° | 54.17% | 54.82% | 55.36% | +0.55 [0.13, 0.99] |
| 81.79° | 20.83% | 35.18% | 38.95% | +3.77 [2.61, 4.92] |
| 69.43° | 0.02% | 14.32% | 21.20% | +6.88 [5.15, 8.49] |
| 54.91° | 0.00% | 3.13% | 6.75% | +3.62 [2.74, 4.58] |
| 87° × 58° 专项长训 | 1.07% | 40.48% | 44.76% | +4.28 [3.25, 5.36] |

4:3 正式组种子 321–326，原专家每档 4096 场，每个学习方案在同一批场景评测六次。独立种子 331–336、独立场景中，81.79° 和 69.43° 分别为 +4.79、+6.08 个百分点。换[原生渲染](../fov_native/)复核，前者 +3.16 [0.60, 5.73]，后者 +0.72 [−0.90, 2.33]。在原宽图上，校正器都不如直接使用原专家。

87° × 58° 解析专项使用种子 341–346，每种子 8192 场示范，更新 16,000 步。vh − v 为 +3.81 [2.73, 4.95]，h4 − v4 为 +2.03 [1.10, 2.92]。h 的留出 H 误差 0.000503，v 为 0.000489，故通过率差不能简单归因于更低的离线 H。

[原生专项](../fov_native/d455/)中，将这批解析权重直接转到 MuJoCo，v 与 h 只通过 237 和 241/6144 场。改用 4096 场原生配对示范和 512 场独立探针，分别得到 47,970 / 6,004 个窗口，v 与 h 通过 2552 和 2910/6144，vh 通过 2812/6144。原生示范采用评测分布的门高和扰动幅度，还改变了示范数与种子。组间差距不能单独归因为渲染。原生组内所有种子共用同一示范集，配对区间覆盖训练随机性与测试场景，未覆盖重新采集示范的随机性。

## 复现

在仓库根目录构建镜像。默认在 Linux 单张 GPU 上训练。以下每条训练命令写入新目录，已存在时应换名。4:3 数据每个种子训练 32 批 × 128 场，每场随机固定 w ∈ {24,32,40,48,56,80}，更新 4000 步。所有测试场景从指定 map 号起每批递增 1，每批 128 场。

```bash
./gap build
export GPU=0
d=experiments/gap/fov
"$d"/launch --out outputs/roi-first --eval-batches 8 --modes b v h vh v03 h1
c=(--seeds 321 322 323 324 325 326 --map 671310 --probe 673512)
"$d"/launch --out outputs/roi-confirm "${c[@]}" --modes b v h vh v03
"$d"/launch --out outputs/roi-strong "${c[@]}" --modes v3 v10 b4 v4 h4 vh4
"$d"/launch --out outputs/roi-new --seeds 331 332 333 334 335 336 \
  --map 884120 --probe 884470 --widths 80 40 32 --modes v h vh
s=(--d455 --train-batches 64 --steps 16000 --seeds 341 342 343 344 345 346 --map 722430 --probe 723640)
"$d"/launch --out outputs/roi-d455 "${s[@]}" --widths 87 80 --modes v h vh b
"$d"/launch --out outputs/roi-d455-strong "${s[@]}" --widths 87 --modes v4 h4 vh4 b4 v03 v3 v10
./gap python -m experiments.gap.fov.reference outputs/roi-reference.npz
./gap python -m experiments.gap.fov.reference outputs/roi-d455-reference.npz --d455 --map 722430
```

完整原生采集、训练、评测与留出探针的顺序如下。额外的 b 用相同初始化和采样种子单独运行。原生预测组的配置、训练末 100 步平均、探针分别留在 [config.json](evidence/native-pred/config.json) 和 [results.json](evidence/native-pred/results.json)。评测不用 `*-head.npz`。

```bash
n=experiments/gap/fov_native
d=experiments/gap/fov
FOV_WORKERS=4 FOV_ENTRY=collect bash "$n/launch" outputs/roi-teacher-raw
GPU=cpu ./gap python -m experiments.gap.fov_native.collect --merge outputs/roi-teacher-raw --out outputs
GPU=0 "$d"/fit-native
GPU=0 "$d"/fit-native --out outputs/roi-native-b --modes b
GPU=0 "$d"/predict-native
mkdir -p outputs/fit-weights
cp outputs/roi-native-{fit,b,pred}/seed*.npz outputs/fit-weights/
FOV_WORKERS=4 bash "$n/launch" outputs/roi-recheck --base 946801 --count 64 --widths 87 \
  --modes wide raw v h vh b ctrl vf nof f --seeds 351 352 353 354 355 356 --weights outputs/fit-weights
```

[打包原生逐场结果](../fov_native/d455/)和[预测消融](../fov_native/d455/future87.md)的指南使用随库权重核对哈希。换训练权重时应把对应的权重目录一同交给统计脚本。下例可独立推理、重跑解析闭环，或不训练直接核对归档。

```bash
d=experiments/gap/fov
GPU=cpu ./gap test -q "$d/test_fov.py"
GPU=0 "$d"/launch --models "$d/weights" --out outputs/roi-replay --seeds 341 \
  --d455 --widths 87 --modes h --map 722430 --probe 723640
GPU=cpu ./gap env OPENBLAS_NUM_THREADS=1 python -m experiments.gap.fov.audit outputs/fov-check
for f in "$d"/evidence/*.csv; do diff -u "$f" "outputs/fov-check/$(basename "$f")"; done
```

```python
import numpy as np
from experiments.gap.fov_native.native import Stream

actor = Stream("h", 87, "experiments/gap/fov/weights/seed351-h.npz")
actor.reset()
with np.load("experiments/gap/fov_native/d455/example.npz") as data:
    commands = np.stack([actor.predict(frame, *rp)
                         for frame, rp in zip(data["rgb"], data["angles"], strict=True)])
print(commands.shape)
```

本例在模拟器的 640×480 缓冲区上调用，函数先提取中心 350×204。已有窄图可以用 [measure](../fov_native/native.py) 测出八维矩和两项边缘统计，再交给 [Controller.step](infer.py)。所有检查均以仿真为限。
