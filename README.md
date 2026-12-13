# Crazyflow · 窄视场与非矩形窄缝穿越

**相机按时出图，飞机俯仰时门框会离开画面。** 对绝对倾角 65–70° 的矩形门和 87° × 58° 视场，本分支推荐用窄图直接微调原 3 号 GRU 专家。原生 MuJoCo RGB 闭环中，原专家通过 **18/1024**，三个独立微调种子分别通过 **542、530、531/1024**。平均通过率从 **1.76% 升到 52.18%**。训练只让穿越代价的梯度更新策略，部署不需要宽图、丢帧标记或 JEPA 预测头。

若只能冻结专家，训练校正器时加入当拍隐状态监督，能让同架构校正器的通过率从 **41.54% 提至 45.77%**。单独改用记忆监督得到 **47.36%**。预测下一拍表征是另一项实验，下面单列结果。跨方法的训练数据、可更新参数和预算不同。不能把窄图微调的 50.42 个百分点算作 JEPA 收益。

[查看一次飞行](#一次飞行中发生了什么) · [快速启动](#快速启动) · [输入和输出](#输入和输出) · [训练与计分](#训练与计分) · [实验结果](#实验结果) · [五个分支](#五个分支)

## 一次飞行中发生了什么

[场景 935713/0](experiments/gap/flight_pair/) 的门倾角为 −66.18°。两架模拟飞机从相同初态出发，风和动力学扰动一致。从第一拍开始各自执行命令，后续姿态与画面随之改变。上排原专家，下排仅用任务损失微调的先导模型 1801。

![87° × 58° 下两条闭环轨迹的四个时刻](experiments/gap/flight_pair/pair.png)

| 时刻 | 原专家 pitch | 可见亮点 / 同姿态全幅 | 窄图 BPTT pitch | 可见亮点 / 同姿态全幅 |
|---|---:|---:|---:|---:|
| 0.20 s | 25.67° | 250 / 318 | 18.81° | 277 / 277 |
| 0.40 s | 32.61° | 198 / 1092 | 17.46° | 653 / 653 |
| 0.56 s | 28.52° | 113 / 4783 | 6.79° | 3754 / 3754 |
| 0.60 s | 26.77° | 0 / 3542 | 4.97° | 8725 / 12150 |

原专家 0.20 s 已有亮点出画，0.60 s 全暗。此拍动作第 95 个物理步才生效，第 91 步已撞框。微调后首次出画推迟到 0.60 s，0.64 s 窄图也全暗，最终以 **1.32 mm** 最小净空通过。[逐拍姿态和动作](experiments/gap/flight_pair/frames.csv) · [原专家全幅与窄图对照](experiments/gap/fov_native/d455/frames.png)

**原来的 120° 相机会怎样？** [普通门 +10.11° 这一场](experiments/gap/visibility/evidence/normal-3.png)在 0.20 s 俯仰 29.79°，仍能看清整个框。0.56 s 镜头距门 177.6 mm，仍完整。到 0.60 s 只剩 52.2 mm，俯仰已经回落到 0.75°，两条短边都在画外，中心线总长只看得到 54.0%。0.64 s 光心已过门。最终成功。[逐帧证据](experiments/gap/visibility/)中，256 场共收到 8192 张图，189 场有一拍局部裁切，另 67 场从完整门框直接变为背景。189 次裁切对应的新指令全部晚于机体首次进入门板厚度范围，仍可能影响后半段穿越。

**此前演示的每五拍缺一帧由脚本人工添加。** 示例中删掉的是 0.08、0.28、0.48、0.68、0.88、1.08 s 六拍。[历史压力测试](PACKET_LOSS.md)单独归档。[正常宽视场对照](experiments/gap/timing/)里把出画当成整帧缺失，陡门由 2328/4096 降到 2323/4096，救回 4 场，损失 9 场。本页所有新场景都按 25 Hz 连续出图，黑画面也照常输入。

## 快速启动

Linux x86-64、Git、Bash、Docker。GPU 训练另需 NVIDIA 驱动和 Container Toolkit。依赖锁定见 [Dockerfile](docker/crazyflow.Dockerfile) 和 [docker/](docker/)。使用随库模型时可以只用 CPU。下列命令从新目录开始。

```bash
git clone -b dani-jepa https://github.com/superboySB/crazyflow.git crazyflow-jepa
cd crazyflow-jepa
./gap build
d=experiments/gap/fov_bptt
"$d"/launch test
"$d"/launch controller
GPU=cpu ./gap python -m experiments.gap.flight_pair.replay --out outputs/flight-pair
```

`controller` 输出录制画面对应的 32×4 指令。最后一条从相同初态重飞两条轨迹，写出上图、逐拍 CSV 和 16 场成绩。离线回放只能验证推理。用自己的控制器做评测时需要闭环重飞。

### 从发布专家训练、推理和评测

以下命令在同一个终端运行，复现先导训练及确认组。设 `GPU` 为一张可用 GPU 的编号。启动器只挂载这张卡，关闭 JAX 显存预分配。请给每次运行选择空目录。

```bash
d=experiments/gap/fov_bptt
r="$d/replay-example"
GPU=0 "$d"/launch study --output "$r/pilot"
GPU=0 "$d"/launch study --output "$r/confirm" --parallel --seeds 1811 1812 1813 \
  --eval-seed 1828000 --chunk 50
"$d"/launch controller --policy "$r/pilot/1801-bptt.npz"
CPUS=8 "$d"/launch native --out "$r/rgb" --initial --base 946801 --batches 64 --workers 4 \
  "$r"/confirm/181{1,2,3}-{bptt,h10,f10}.npz
"$d"/launch probe "$r/confirm" --seed 1849000 > "$r/confirm/probe.json"
"$d"/launch audit "$r/confirm"
```

[完整训练与原生评测指南](experiments/gap/fov_bptt/)含低权重消融、固定轨迹探针、单机合并、独立复核存档和已发布模型复评。需要优先验证表中数字时运行以下命令。最后两项只读取逐场记录，不重新训练。

```bash
d=experiments/gap/fov_bptt
"$d"/launch rgb_audit "$d/confirm" "$d/native.npz" | diff -u "$d/confirm/native.json" -
GPU=cpu ./gap env OPENBLAS_NUM_THREADS=1 python -m experiments.gap.fov.audit outputs/fov-check
GPU=cpu ./gap env OPENBLAS_NUM_THREADS=1 python -m experiments.gap.shapes.audit outputs/shape-check
```

## 输入和输出

单机流式推理仅需 NumPy 与本仓库。在根目录运行以下代码。每个回合重置一次，每架机各持一个实例，默认加载先导种子 1801，未按测试排名挑模型。

```python
import numpy as np
from experiments.gap.fov_bptt.controller import Controller

actor = Controller()
actor.reset()
with np.load("experiments/gap/fov_native/d455/example.npz") as flight:
    commands = np.stack([
        actor.predict(frame, *rp)
        for frame, rp in zip(flight["roi"], flight["angles"], strict=True)
    ])
print(commands.shape)  # (32, 4)
```

[RealSense D400 数据表第 67 页](https://www.realsenseai.com/wp-content/uploads/2025/09/Intel-RealSense-D400-Series-Datasheet-October-2025.pdf#page=67)中，87° × 58° 对应 D455 的 HD 深度视场。此处只借用这个角度，用 RGB 模拟发光门框，未接入深度、实机、真实背景、运动模糊或 USB 掉包。固定光心、焦距和像素间距，改变感光范围，因此窄图像素数也减少。原生端接收 `uint8[204,350,3]`，或由 `uint8[480,640,3]` 取 `[138:342,145:495]`。解析端从 60×80 取 `[17:43,18:62]`。各自按原坐标补零，不缩放。裁切在飞行中固定，未按测试真值遮挡图像。真实相机若有不同内参，不能仅调整图像尺寸就套用权重。

坐标原点是门心，世界 x 向前、y 向左、z 向上。切片从零计，右端不含。推理只传 RGB 和当前 roll、pitch 两个弧度值，控制器维护记忆和上一条命令，假定该命令已下发。

| 对象 | 维数 | 顺序、含义和单位 |
|---|---:|---|
| 仿真刚体状态 | 17 | [0,3) 位置 xyz，m ｜ [3,7) 机体到世界四元数 xyzw ｜ [7,10) 世界速度 xyz，m/s ｜ [10,13) 机体角速度 pqr，rad/s ｜ [13,17) 四电机 RPM |
| 环境扰动 | 5 | 力矩倍率、推力效率、世界风加速度 xyz（m/s²） |
| 视觉特征 v | 8 | [0,2) 亮度质心 ｜ [2,4) 除以表观半径的质心 ｜ [4] 表观半径 ｜ [5,7) 二阶矩方向 ｜ [7] 边界置信度。[原生提取](zuanfeng/deploy.py) |
| 专家输入 | 14 | [0,8) v ｜ [8,10) 当前 roll、pitch 乘 3 ｜ [10,14) 上一指令减中性指令再乘 3。初始中性指令约为 (0, 0, 0, 0.549138) |
| 专家记忆 h | 96 | GRU 递推状态，初始全零。[初始专家包](assets/comparison.npz) 的索引 3 初始化，微调后单独加载，无自动路由 |
| 专家输出 u | 4 | [0] 目标 roll、[1] 目标 pitch，各 ±80°，接口用 rad ｜ [2] 机体 yaw 角速度，±2π/3 rad/s ｜ [3] 总推力比例 [0,1] |

传感器特征提取在 8 维中编码亮度质心、尺度和朝向。[原生编码器](zuanfeng/deploy.py)可见四条边时还利用角点和姿态校正。[解析编码器](zuanfeng/vision.py)直接计算图像矩。策略不接收仿真位置、速度、门角、门形、全幅教师记忆或未来帧。

## 训练与计分

每条轨迹 32 拍，共 1.28 s。物理频率 150 Hz，每拍前 4 步保持旧指令，后 2 步执行新指令。训练使用可微动力学和整段时间反向传播（BPTT）。**没有逐拍强化学习奖励**。每场产生一个训练标量和一个独立的成功标记。下面的误差都用仿真真值计分。

| 项 | 维度与计算 |
|---|---|
| 过门速度与居中 | 前速 1 维目标 2.87 m/s，机体系角速度 p、q 共 2 维，门长短轴位置 2 维，沿短轴速度 1 维，机身两根轴到门短轴的投影 2 维。按机心距门远近对 192 步加权 |
| 接近与净空 | 接近时光轴侧向分量 1 维。发生重叠时逐物理步算旋转机体盒到各边的最小有符号距离 1 维。训练预留 1.5 mm，过近时平滑惩罚 |
| 跟踪与恢复 | 参考位置 3、速度 3、姿态 2、动作变化 4、角速度 3 维。另罚轨迹最低高度不足与终点未越过目标。先对主代价做稳健变换，再加恢复项 |
| 成功判据 | [每场一个布尔值](zuanfeng/task.py)。机体与门板的前向区间有重叠，重叠期间所有净空严格为正，末端 x > 0.25 m，未触地且状态有限。每场均进分母 |
| 额外实验 | 当前记忆蒸馏对齐两个 96 维 GRU 状态。JEPA 式预测把学生记忆 96 与当前动作 4 拼接，经残差预测头估计下一拍教师记忆 96，训练后丢弃预测头。纯 BPTT 组阻断该项传回策略的梯度 |

[精确公式](zuanfeng/train.py) · [代价项解释](experiments/gap/README.md#代价和梯度) · [训练参数](experiments/gap/fov_bptt/confirm/settings.json) · [冻结专家校正器的 128 维输入与 8 维输出](experiments/gap/fov/)

窄图微调每步用 64 场，训练 1600 步。训练门高 53.5–55.5 mm，评测固定 55 mm。保留第 1600 步 EMA。原生评估在相同的 1024 个新初态上各自闭环，比较时按训练种子与场景两个维度进行 20,000 次配对重采样。以下区间均为 95%，未做多重比较校正。同一批初态用于多个消融，不能当作多批独立样本。不同 JAX 编译、设备和渲染器可能改变个别像素或整条轨迹，建议先复核随库记录。

## 实验结果

### 固定矩形门，只改视场

| 原生相机，87° × 58° | 纯 BPTT | 当拍宽图记忆蒸馏 | JEPA 式下一拍预测 | 预测相对纯 BPTT 的变化，百分点 |
|---|---:|---:|---:|---:|
| 1811–1813，辅助梯度 ×10 | 52.18% | 47.33% | 39.97% | −12.21 [−22.17, −0.78] |
| 1821–1823，辅助梯度 ×1 | 52.73% | 51.56% | 35.61% | −17.12 [−48.63, +0.29] |

各行只在同一行内比较。普通宽图专家用原生 120° 画面时为 591/1024。窄图重训会牺牲宽图表现，原 120° 相机建议沿用[原专家及路由](README-zuanfeng.md)。第二行均值受一个预测种子仅通过 39/1024 影响，不能断言预测在所有设置下都会变差。

[解析飞行诊断](experiments/gap/fov_bptt/#飞行轨迹如何变化)显示，窄图微调让接近阶段峰值绝对 pitch 的中位数从 30.33° 降至 18.25–18.64°。能赶在首次机体重叠时生效的决策中，窄图平均保留的灯框信号从 68.82% 升至 98.94–98.99%。同一批确认实验里，当拍蒸馏让离线短轴位置解码 RMSE 从 18.49 降到 17.57 mm，原生穿越率却低了 4.85 个百分点。控制器会改变下一拍能看到什么，离线表征分数很难单独预测闭环表现。

### 只允许冻结原专家时

[校正器训练与 4:3 视场扫描](experiments/gap/fov/) · [原生数据采集、评测与训练分布差异](experiments/gap/fov_native/d455/) · [下一拍预测和动作输入消融](experiments/gap/fov_native/d455/future87.md)

在原生画面上直接训练六个校正器种子，每种目标均保留动作监督。只拟合动作通过 2/6144。加图像矩重建通过 2552/6144，保留重建再加当拍记忆监督通过 2812/6144，净增 **4.23 [2.29, 6.15] 个百分点**。只用动作和记忆监督通过 2910/6144。反过来，用解析图像训练同样长再转去原生评测，记忆与图像矩两组只有 241 和 237/6144。相机模型、特征管线和训练分布都会影响结果。

在同样的原生示范和测试场景中，两组都训练预测头，只有一组让预测误差反传给校正器。反传后，下一拍预测误差降低 20.75%，当拍记忆和命令误差却分别上升 19.38% 和 8.94%。通过率从 **41.39% 降到 33.68%**，差 −7.71 [−9.86, −5.52] 个百分点。预测头显式读动作相对屏蔽动作多 2.23 [−0.21, 4.82] 个百分点，区间跨零。当前证据支持校准此刻的控制记忆，尚未证明预测未来有额外价值。

### 固定 120° 相机，只改门形

![矩形、六边形、八边形、梯形、椭圆和跑道形的实际渲染及净空](experiments/gap/shapes/profiles.png)

六种门形都保持 263.529 × 55 mm 的外包尺寸，轮廓同时决定发光像素和碰撞判据。六种形状等权，原策略平均 17.98%，在混合门形上做任务微调达到 22.74%，加入下一拍矩形教师预测为 22.60%。提高长轴居中权重并训练 3200 步后，纯 BPTT 与预测同形状下一拍记忆分别通过 8470 和 8467 场，各 36864 场。八边形和跑道形从任务训练受益，六边形和椭圆仍接近零。原策略沿缝偏心峰值的中位数为 38.78 mm，六边形和椭圆即使姿态对齐、短轴居中，也只容许约 13.85 和 19.19 mm。

[训练、推理和逐门形统计](experiments/gap/shapes/) · [碰撞公式、几何误差分解与可复现脚本](experiments/gap/shapes/geometry.md)

### 和 INTACT 抓取任务有什么关系

[INTACT 原文 §III–IV](https://arxiv.org/pdf/2607.26056v2#page=4)中的 Cube 是目标图像条件下的物块操纵任务，策略使用当前图、预先给定的目标图和过去动作块。论文没有要求每五拍删一帧。这里没有逐场提供理想穿越照片。能借鉴的是用动作和时序约束训练对控制有用的表征。当前记忆对齐属于教师蒸馏，下一拍预测属于 JEPA 式辅助实验。两者均未复刻完整的 INTACT 双意图控制器。本轮没有使用对比负样本。SADL 与原版代码迁移的记录见下表。

### 完整回归测试

下面在 Docker 内用虚拟显示器同时执行渲染测试、控制器接口检查和几何单测。本次运行 141 项通过。

```bash
GPU=cpu ./gap env MUJOCO_GL=glfw xvfb-run -a python -m pytest -q -p no:cacheprovider -o addopts='' \
  tests experiments/gap/{test_gap.py,followup/test_rgb.py,fov/test_fov.py,fov_native/test_native.py,fov_bptt/test_controller.py,shapes/test_geometry.py,shapes/test_mixed.py}
```

## 五个分支

[第一轮记录](FIRST_ROUND.md)保留了五个原分支的提交号、[CleanJepa](https://github.com/HappyFox001/CleanJepa/tree/702caae54ec954b1df6d635d77154886d43d86bc) 和《CleanJepa_复现与具身表征分析》的版本及对照。第二轮直接调用孙俊涵等人的 [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA/tree/f0907464299f29a19844fdcae835f8a47749e5d9) 和 [SADL](https://github.com/zju3dv/SADL/tree/45dc31a0c7019231932fe28dce28d49037a8cdda) 模块或损失，按各任务提供的传感器和动作做适配。各行只在本任务内比较。链接中的指南包含状态、动作、奖励或代价、训练和闭环评测。

| 原分支 | 接口与计分 | 分支建议 |
|---|---|---|
| [dani-zuanfeng](experiments/gap/fov_bptt/) | 14 维观测和 96 维 GRU → 4 维指令，碰撞盒完全穿过 | 宽图留原策略，窄图优先任务微调，冻结时可用当拍记忆监督 |
| [dani](experiments/balloon/followup/README.md) | 65 维检测与运动历史 → 3 个角和总推力，首次接触 | 冻结后统一换头，INTACT 多接触 16/4096 场。种子与场景同时重采样的区间跨零，保留长训 BPTT |
| [dani-yopo](experiments/yopo/followup/README.md) | 96×160 深度与 9 维状态 → 150 个候选，执行 9 维终点，无接触到达 | 65% 缺测时，任务微调、加预测和 SIGReg、再加 SADL 分别 52、50、49/54。优先缺测微调 |
| [dani-crazyrl 和 dani-appo](experiments/tof/official/README.md) | 10×28 历史与 8×8 深度 → 4 维命令，按 5 项奖励和到达悬停计分 | 两个发布教师分别采样。缺少目标图像，Direct 用预测目标，效果不及训练时也用预测目标的对照。PPO 长训练保留普通动作头，加 INTACT 和 SADL 后为 92.61% → 92.90%，区间跨零。详见 [历史动作干预](experiments/tof/official/shortcut.md) |

要跑第一轮或 ToF，先从本仓库创建独立的 PPO 工作树。脚本取得固定提交和 APPO 教师，原检出保持不变。气球和 YOPO 追加实验按各自指南准备对应基底。原生相机和穿缝实验直接使用本仓库。

```bash
python3 experiments/verify_results.py
bash experiments/prepare "$PWD" ../crazyflow-tof-je
cd ../crazyflow-tof-je
experiments/tof/run build
TOF_GPU=0 experiments/tof/official/reproduce
```
