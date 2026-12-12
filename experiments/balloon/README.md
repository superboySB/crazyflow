# dani · 带噪声气球接触的表征实验

**建议保留原版长训 BPTT。** 在同为 200 次更新的短训对照中，λ=4 的动作条件预测和方差下限在种子 45–50 上提高了接触率。之后固定配置再测 18 个新训练种子，平均接触率从 77.98% 变为 74.67%。全部 27 个训练种子合计，原动作头差值为 -1.65 个百分点，统一重拟合动作头后为 +0.35 个百分点。

[全部结果](#追加验证-d-和全部结果) · [冻结后重新拟合](#冻结编码器后重新拟合动作头) · [方法和接口](#方法和输入输出) · [分项消融](components.md)

## 如何复跑

实验固定在 [dani 的 7285978](https://github.com/superboySB/crazyflow/tree/7285978c51ff9bb16c3796e8ea6fb4beef07c5ea)。从含本目录的仓库根目录执行。Linux 需要 Bash、Git、tar、patch、Docker、NVIDIA 驱动和 Container Toolkit。下列命令解包到新目录，原工作区的源码及分支不受影响。训练脚本保留基线和失败组，结果分为初始实验、调参、多种子确认实验以及换头验证。

```bash
rev=7285978c51ff9bb16c3796e8ea6fb4beef07c5ea
git cat-file -e "$rev^{commit}" 2>/dev/null || git fetch origin "$rev"
mkdir -p outputs
src=$(mktemp -d "$PWD/outputs/balloon-src-XXXXXX")
git archive "$rev" | tar -x -C "$src"
mkdir -p "$src/experiments"
cp -R experiments/balloon "$src/experiments/"
cd "$src"
patch -p1 < experiments/balloon/observations.patch
docker build -f .devcontainer/Dockerfile -t crazyflow:dani .
experiments/balloon/run.sh -c 'import jax; print(jax.devices())'
experiments/balloon/run.sh experiments/balloon/check_aux.py
experiments/balloon/run.sh experiments/balloon/audit.py
```

[检查脚本](check_aux.py)验证前后拍配对和梯度隔离。[记录审计](audit.py)读取随附结果，复算配对接触数并比较换头前后编码器参数。

[补丁](observations.patch)只额外返回每一拍已经传给策略的观测。Docker 镜像用固定版本的 Python 3.12、JAX 0.12.0.1、Optax 0.2.9、NumPy 2.5.5 和 MuJoCo 4.0.0。初始组和 A、B、C 组在本机 RTX 4070 Ti SUPER 复用已构建镜像，[启动器](run.sh)只读挂载上述源码，使用 GPU 0、默认 4 核 CPU 配额（`BALLOON_CPUS=1` 可降至 1 核），关闭 JAX 显存预分配并限制分配池为显存的 12%。下列命令继续在解包目录（`$src`）执行。

### 直接验证随附权重

[6 份训练终点权重](results/policies/)合计约 216 KB。若只看结果，跳过训练，执行以下命令。脚本同时读取原分支随附的 `examples/balloon/policy.npz` 作较长训练预算的参考。探针使用独立的拟合与测试轨迹。[小权重补充组](results/small/policies/)、[独立确认 A](results/confirm/policies/) 和 [独立确认 B](results/repeat/policies/)各有 6 份权重。另附 λ=4 的 [确认 A](results/strong-a/policies/)、[确认 B](results/strong-b/policies/)、[追加确认 C](results/strong-c/policies/) 和 [追加确认 D](results/strong-d/policies/)。每个目录都同时保留相同种子的基线。

```bash
experiments/balloon/run.sh experiments/balloon/evaluate.py \
    --checkpoints experiments/balloon/results/policies --output /outputs/check-eval
cat outputs/check-eval/summary.json
experiments/balloon/run.sh experiments/balloon/evaluate.py \
    --checkpoints experiments/balloon/results/small/policies --output /outputs/check-eval-small
cat outputs/check-eval-small/summary.json
experiments/balloon/run.sh experiments/balloon/evaluate.py \
    --checkpoints experiments/balloon/results/confirm/policies \
    --eval-seeds 6905 6906 --probe-seeds 6907 6908 --output /outputs/check-eval-confirm
cat outputs/check-eval-confirm/summary.json
experiments/balloon/run.sh experiments/balloon/evaluate.py \
    --checkpoints experiments/balloon/results/repeat/policies \
    --eval-seeds 6909 6910 --probe-seeds 6911 6912 --output /outputs/check-eval-repeat
cat outputs/check-eval-repeat/summary.json
experiments/balloon/run.sh experiments/balloon/evaluate.py \
    --checkpoints experiments/balloon/results/strong-a/policies \
    --eval-seeds 6905 6906 --probe-seeds 6907 6908 --output /outputs/check-eval-strong
experiments/balloon/run.sh experiments/balloon/evaluate.py \
    --checkpoints experiments/balloon/results/strong-b/policies \
    --eval-seeds 6909 6910 --probe-seeds 6911 6912 --output /outputs/check-eval-strong-b
experiments/balloon/run.sh experiments/balloon/evaluate.py \
    --checkpoints experiments/balloon/results/strong-c/policies \
    --eval-seeds 6913 6914 --probe-seeds 6915 6916 --output /outputs/check-eval-strong-c
```

### 从头训练、推理与评测

```bash
experiments/balloon/run.sh experiments/balloon/train.py \
    --seeds 42 43 44 --iterations 200 --batch 128 --weight 4 --output /outputs/train

# 单拍推理。一个回合只构造一次 Controller，开始新回合前 reset()
experiments/balloon/run.sh -c '
from crazyflow.balloon.policy import Controller
c = Controller("/outputs/train/200/42-jepa.npz")
print(c.step([300, 220, 340, 260], [0., 0., 0., 1.], [0., 0., 0.]))
'

experiments/balloon/run.sh experiments/balloon/evaluate.py \
    --checkpoints /outputs/train/200 --episodes 256 --eval-seeds 6901 6902 \
    --probe-seeds 6903 6904 --output /outputs/eval

# 辅助项降至 0.25，同时重跑一份相同预算的 BPTT
experiments/balloon/run.sh experiments/balloon/train.py --weight 0.25 --output /outputs/small
experiments/balloon/run.sh experiments/balloon/evaluate.py \
    --checkpoints /outputs/small/200 --output /outputs/eval-small

# 事后选定 λ=0.25，换训练与评测种子，保持相同样本预算
experiments/balloon/run.sh experiments/balloon/train.py \
    --seeds 45 46 47 --weight 0.25 --output /outputs/confirm
experiments/balloon/run.sh experiments/balloon/evaluate.py \
    --checkpoints /outputs/confirm/200 --eval-seeds 6905 6906 \
    --probe-seeds 6907 6908 --output /outputs/eval-confirm
experiments/balloon/run.sh experiments/balloon/train.py \
    --seeds 48 49 50 --weight 0.25 --output /outputs/repeat
experiments/balloon/run.sh experiments/balloon/evaluate.py \
    --checkpoints /outputs/repeat/200 --eval-seeds 6909 6910 \
    --probe-seeds 6911 6912 --output /outputs/eval-repeat

# 保留同一批基线，用 λ=4 再跑 6 份策略，并按各自的场景种子配对
exp=experiments/balloon
BALLOON_CPUS=1 "$exp/run.sh" "$exp/train.py" \
    --seeds 45 46 47 48 49 50 --weight 4 --jepa-only --output /outputs/strong
mkdir outputs/strong-a-200 outputs/strong-b-200
for s in 45 46 47; do
    cp "outputs/confirm/200/$s-base.npz" "outputs/strong/200/$s-jepa.npz" outputs/strong-a-200/
done
for s in 48 49 50; do
    cp "outputs/repeat/200/$s-base.npz" "outputs/strong/200/$s-jepa.npz" outputs/strong-b-200/
done
"$exp/run.sh" "$exp/evaluate.py" --checkpoints /outputs/strong-a-200 \
    --eval-seeds 6905 6906 --probe-seeds 6907 6908 --output /outputs/eval-strong
"$exp/run.sh" "$exp/evaluate.py" --checkpoints /outputs/strong-b-200 \
    --eval-seeds 6909 6910 --probe-seeds 6911 6912 --output /outputs/eval-strong-b

# 追加确认 C，保持 λ=4 与每个策略的样本预算不变
"$exp/run.sh" "$exp/train.py" --seeds 51 52 53 54 55 56 --weight 4 --output /outputs/final
"$exp/run.sh" "$exp/evaluate.py" --checkpoints /outputs/final/200 \
    --eval-seeds 6913 6914 --probe-seeds 6915 6916 --output /outputs/eval-final
```

单拍输出示例为 `[0.09370804, −0.11325978, −0.05395708, 0.41489488]`，取自初始实验随附的 42-jepa 权重。不同硬件重新训练可能有数值差异。

`/outputs` 映射到解包目录中的 `outputs/`，每次训练和评测请使用新目录。训练保存第 100、200 次更新后的策略，不包含优化器和只在训练时使用的预测器。正式对照只评第 200 次。逐行训练日志按 42、43、44 排列（独立确认 A 为 45–47，B 为 48–50，C 为 51–56，D 为 57–68），每个种子先基线再 JEPA。例外是 `--jepa-only` 将 45–50 六个种子的 JEPA 策略并排训练，基线沿用前两次结果。各项依次为总损失、原任务损失、预测均方差、裁剪前全局梯度范数。基线的预测器不更新。

## 方法和输入输出

[训练脚本](train.py)使用原版 `config/training.yaml`、相机、机体和控制器配置。20% 回合静止，其他气球沿均匀球面方向匀速飞行，速率在 0–1.5 m/s 均匀抽样，直径在 0.03–0.6 m 对数均匀抽样。策略 50 Hz，物理、IMU 和底层姿态控制 500 Hz，单回合 150 拍，共 3 s。保留 noisy 的物理随机化、测量误差、漏检、0–40 ms 图像延迟和各通道 0–20 ms 指令延迟。训练每次更新采样 128 个完整回合，对完整动力学做 BPTT。初始与 A、B 各训练三对，C 同时训练六对。所有策略都从随机权重开始，同一种子共用初始化与环境随机数，Adam 学习率 0.001，全局梯度范数上限 1。同一批训练时程序核对配对首批的任务损失和预测均方差。启用 `--jepa-only` 的 6 个种子也已用日志比对首批结果，各自两项数值完全一致。

部署接口接收像素框 `[左,上,右,下]` 或 `None`、机体到世界的四元数 xyzw、机体系三轴角速度 rad/s。相机 640×480，水平视场 120°，光心向前 3 cm。机体轴向为前、左、上。MLP 为 65 → 64 → 64 → 4，三层均用 tanh。策略输入切片按 Python 左闭右开表示，历史从旧到新，初始补零。

| 切片 | 维数 | 含义 |
| --- | ---: | --- |
| 0–9 | 9 | 机体到世界的旋转矩阵按行拉平 |
| 9–12 | 3 | 机体角速度除以 5 rad/s |
| 12–37 | 25 | 含当前帧的 5 个实收框，每框含中心 x、y，宽、高和有效位。中心以图像中心为零，四个几何值按半宽、半高缩放，失效全零 |
| 37–57 | 20 | 最近 5 拍已下发的 4 维归一化动作，末项是上一拍动作 |
| 57–60 | 3 | 当前框中心指向的机体系单位视线 |
| 60–62 | 2 | 光学框对角长度的自然对数、历史有效帧拟合的对数尺度变化率 |
| 62–65 | 3 | 最近两帧的中心 x、y 和对数尺度差分除以 0.02 s |

归一化动作 `a` 的前三维分别乘以 0.5、0.5、0.8，得到目标 roll、pitch、yaw（rad）。末维换算为总推力 `clip(0.0434 × 9.81 × (1 + 0.65 a[3]), 4Tmin, 4Tmax)` N，单电机 Tmin≈0.02136 N、Tmax=0.2 N。仿真日志另有 12 维状态视图，依次为世界位置 3、欧拉角 3、世界线速度 3、欧拉角变化率 3。积分还维护四元数、转子和控制器内部状态。真值位置、线速度、目标位置、半径与速度均不输入策略。

### 优化量

原任务直接最小化一个标量轨迹代价。10 项在时间和批次上聚合，源公式见该提交的 [trajectory_loss](https://github.com/superboySB/crazyflow/blob/7285978c51ff9bb16c3796e8ea6fb4beef07c5ea/crazyflow/balloon/rollout.py)。

| 权重 | 标量分量 |
| ---: | --- |
| 1 | 碰撞球心到气球中心的平均距离 |
| 5 | 表面间隙的归一化 softmin，温度 0.08 m，再做温度 0.12 m 的 softplus |
| 0.04 | 飞机质心速度模长平方 |
| 0.15 | 相对速率平方超过 2.5² 的部分再平方，按负间隙 softmax 加权，温度 0.15 m |
| 0.8 | 目标中心越出 90% 内视锥或前向分量不足的平方罚 |
| 12 | 物理子步质心高度低于 0.27 m 的平方罚 |
| 3 | 物理子步 roll 或 pitch 绝对值超过 0.85 rad 的平方罚 |
| 0.015 | 三轴欧拉角变化率的均方 |
| 0.025 | 四通道已下发动作均方 |
| 0.08 | 相邻已下发动作差均方，首拍与零比较 |

辅助项从当前观测重算共享策略第二隐层 `z_t`（64 维）。预测器将 `[z_t, a_t]`（68 维）经 64 → 64 的两层 tanh 映射到下一拍的 64 维表征。总损失为下式。

```text
L = L_task + λ × (mean((F(z_t, a_t) − stopgrad(z_{t+1}))²)
                 + mean(relu(0.25 − sqrt(Var(z) + 0.0001))))
```

基线 λ=0，初始实验 λ=4，补充实验 λ=0.25。方差按每个通道跨时间、跨样本计算。观测和已下发动作在辅助路径停止梯度，辅助项只改变共享编码器及预测器，原 BPTT 路径不截断。策略历史已包括上一动作。辅助预测用当前发出的动作，目标为下一拍特征。原始 BPTT 任务不给目标图像，也不依赖教师示范，因此没有套用 [INTACT 的双意图动作头](https://github.com/HappyFox001/CleanJepa/blob/702caae54ec954b1df6d635d77154886d43d86bc/cleanjepa/models/intact.py)。此处测试的是动作条件 JEPA 和简单方差约束的组合。仅采用 [SADL 的激发容量](https://github.com/HappyFox001/CleanJepa/blob/702caae54ec954b1df6d635d77154886d43d86bc/cleanjepa/regularizers/sadl.py)作诊断，训练没有使用 SADL 桥接损失。

## 评测协议

[评测脚本](evaluate.py)用 Crazyflow 做实际闭环仿真。每轮各策略在相同的 2 × 256 个 noisy 场景上运行，沿用原版每个物理子步的两运动球体首次接触判定。飞机碰撞球半径 0.086 m，中心相对机体向上 0.02 m。先出现低于 0.12 m、离起点超过 12 m、连续失视 0.5 s、非有限值或 3 s 超时均计失败。接触时相对速度超过 2.5 m/s 计成功并另列。组内各训练种子复用相同的 512 个场景。同组汇总次数包含重复场景。

用原分支随附的 `examples/balloon/policy.npz` 在独立种子 6903、6904（确认 A 用 6907、6908，B 用 6911、6912，C 用 6915、6916，D 用 6919、6920）各采 256 个回合，分别拟合和测试冻结探针。去除前四拍和首个结局后的帧，所有编码器读取完全相同的实收观测。按探针训练集标准化 64 维表征，带截距的岭回归（正规方程加单位阵）预测气球相对质心的世界系位置 3 维和速度 3 维，R² 逐轴计算后按组平均。激发容量按 `logdet(I + 9 Cov(z)/max(mean(z²),10⁻⁶)) / (64 log(10))` 在探针测试集上计算。

## 初始实验 · λ=4

各对中，左项为 BPTT，右项为 BPTT + JEPA。表征列只使用冻结策略第二隐层。

| 训练种子 | 接触数 / 512 | 接触率差（百分点） | 仅基线成功 / 仅 JEPA 成功 | 激发容量 | 位置 R² | 速度 R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 391 / 393 | +0.39 | 33 / 35 | 0.3116 / 0.3097 | 0.6509 / 0.6552 | 0.4581 / 0.4526 |
| 43 | 412 / 408 | -0.78 | 28 / 24 | 0.3178 / 0.3108 | 0.6473 / 0.6423 | 0.4689 / 0.4663 |
| 44 | 402 / 354 | -9.38 | 74 / 26 | 0.3119 / 0.3164 | 0.6657 / 0.6688 | 0.4481 / 0.4603 |

三次训练合计，接触从 **1,205/1,536（78.45%）降至 1,155/1,536（75.20%）**，差值 −3.26 个百分点。只看运动目标，接触从 918/1,230 降至 873/1,230。超速接触从 0 次增加至 2 次。原分支长训 BPTT 在相同场景下成功 496/512（96.88%），它每次更新用 1,024 个回合，训练 1,500 次后选取第 1,325 次的验证最优权重，预算和选模方式均不同。

冻结探针训练、测试各有 24,760 和 25,022 帧。位置 R² 三种子均值从 0.6546 变为 0.6554，速度从 0.4584 变为 0.4597。种子 44 两个探针均上升，却少接触 48 次。当前输入已含 5 拍历史、尺度斜率和框中心变化率，单步预测还可利用相邻窗口重叠的历史。拟合好下一拍隐层并不保证学会修正接触前误差。这轮初始实验同时改变了预测损失和方差正则，尚未检验长训下的 JEPA 效果。

[训练标量](results/train.jsonl) · [评测及逐轴探针](results/summary.json) · [原始回合结局](results/episodes.csv)。六组并行训练从第一次更新前至最后一次更新时间约 318 秒，含 JAX 编译，使用共享 GPU，仅供参考。

## 调低辅助权重 · λ=0.25

初始实验在种子 44 上出现明显退步。为检查权重过强的可能性，保持相同数据和计算预算，把辅助项权重从 4 降到 0.25，完整重跑基线和辅助组。三份第 200 轮基线权重分别与初始实验逐字节一致，1,536 次评测的结局和时间均相同。这一轮重复使用了初始实验的场景和训练种子，属于调参实验。

| 训练种子 | 接触数 / 512 | 接触率差（百分点） | 仅基线成功 / 仅 JEPA 成功 | 激发容量 | 位置 R² | 速度 R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 391 / 417 | +5.08 | 22 / 48 | 0.3116 / 0.3088 | 0.6509 / 0.6561 | 0.4581 / 0.4558 |
| 43 | 412 / 401 | -2.15 | 26 / 15 | 0.3178 / 0.3173 | 0.6473 / 0.6443 | 0.4689 / 0.4696 |
| 44 | 402 / 427 | +4.88 | 20 / 45 | 0.3119 / 0.3171 | 0.6657 / 0.6661 | 0.4481 / 0.4524 |

接触从 **1,205/1,536（78.45%）升至 1,245/1,536（81.05%）**，净增 40 次。其中运动目标 918 → 956 次，分母均为 1,230。超速接触从 0 次增至 1 次。位置 R² 均值 0.65463 → 0.65547，速度 R² 均值 0.45837 → 0.45925。表征读出变化很小。种子 42 的接触率提高而速度读出下降。

[训练标量](results/small/train.jsonl) · [评测及逐轴探针](results/small/summary.json) · [原始回合结局](results/small/episodes.csv)。此轮训练计时约 140 秒，复用了 JAX 编译缓存。共享 GPU 的负载不同，耗时不能直接比较。

## 独立确认 · 训练种子 45–50

调参阶段的三种子结果没有用于下面的平均值。确认 A 用训练种子 45–47，评测种子 6905、6906。确认 B 用训练种子 48–50，评测种子 6909、6910。每组基线复用于两个辅助权重。组内复用场景，全部 6 个种子合计 3,072 次闭环，但只有 1,024 个不同的评测场景。教师策略在确认 A、B 分别接触 493/512、481/512。确认 A 的探针拟合、测试分别有 24,461、24,930 帧，确认 B 为 24,238、24,038 帧。

### λ=0.25

| 训练种子 | 接触数 / 512 | 接触率差（百分点） | 仅基线成功 / 仅 JEPA 成功 | 激发容量 | 位置 R² | 速度 R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 45 | 398 / 310 | -17.19 | 111 / 23 | 0.3192 / 0.3197 | 0.6635 / 0.6669 | 0.4532 / 0.4524 |
| 46 | 391 / 406 | +2.93 | 41 / 56 | 0.3318 / 0.3324 | 0.6753 / 0.6775 | 0.4755 / 0.4768 |
| 47 | 383 / 424 | +8.01 | 27 / 68 | 0.3177 / 0.3194 | 0.6650 / 0.6679 | 0.4485 / 0.4477 |
| 48 | 412 / 334 | -15.23 | 92 / 14 | 0.3257 / 0.3213 | 0.6611 / 0.6582 | 0.4306 / 0.4278 |
| 49 | 362 / 388 | +5.08 | 25 / 51 | 0.3226 / 0.3241 | 0.6628 / 0.6631 | 0.4254 / 0.4230 |
| 50 | 337 / 369 | +6.25 | 31 / 63 | 0.3158 / 0.3159 | 0.6669 / 0.6685 | 0.4366 / 0.4414 |

确认组接触从 **2,283/3,072（74.32%）降至 2,231/3,072（72.62%）**。各训练种子的配对差均值 −1.69 个百分点，样本标准差 11.38 个百分点。虽然 6 个种子中有 4 个上涨，但种子 45 和 48 各少接触 88 和 78 次，调参阶段的平均收益未在新种子保持。位置 R² 均值 0.66576 → 0.66701，速度 R² 均值 0.44496 → 0.44486。

[确认 A 训练与评测](results/confirm/) · [确认 B 训练与评测](results/repeat/)

### λ=4

| 训练种子 | 接触数 / 512 | 接触率差（百分点） | 仅基线成功 / 仅 JEPA 成功 | 激发容量 | 位置 R² | 速度 R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 45 | 398 / 375 | -4.49 | 41 / 18 | 0.3192 / 0.3150 | 0.6635 / 0.6709 | 0.4532 / 0.4555 |
| 46 | 391 / 430 | +7.62 | 36 / 75 | 0.3318 / 0.3280 | 0.6753 / 0.6793 | 0.4755 / 0.4819 |
| 47 | 383 / 429 | +8.98 | 9 / 55 | 0.3177 / 0.3254 | 0.6650 / 0.6720 | 0.4485 / 0.4541 |
| 48 | 412 / 408 | -0.78 | 32 / 28 | 0.3257 / 0.3190 | 0.6611 / 0.6644 | 0.4306 / 0.4318 |
| 49 | 362 / 413 | +9.96 | 26 / 77 | 0.3226 / 0.3204 | 0.6628 / 0.6657 | 0.4254 / 0.4319 |
| 50 | 337 / 355 | +3.52 | 35 / 53 | 0.3158 / 0.3139 | 0.6669 / 0.6694 | 0.4366 / 0.4528 |

新种子接触从 **2,283/3,072（74.32%）升至 2,410/3,072（78.45%）**。两批分别净增 62 和 65 次。运动目标 1,753 → 1,856 次，分母均为 2,469。超速接触从 4 次降至 3 次。位置和速度探针在六个种子上都提高，均值分别为 0.66576 → 0.67029、0.44496 → 0.45134。激发容量均值反而从 0.32214 降至 0.32028。

原动作头接触率的训练种子配对差为 **+4.13 个百分点**，样本标准差 5.81 个百分点。以训练种子为单位，双侧配对 t 区间为均值 ± t(0.975, n−1) × 样本标准差 / √n，n=6 的探索性 95% 区间为 −1.96 至 +10.23 个百分点。它只反映当前固定评测集上的种子波动。把最初 3 个种子也列入描述性汇总，接触从 3,488/4,608 到 3,565/4,608，配对差 +1.67 个百分点，9 个种子中 5 个上升，95% 区间为 −3.30 至 +6.64 个百分点。

[λ=4 追加训练标量](results/strong-train.jsonl) · [确认 A 评测](results/strong-a/) · [确认 B 评测](results/strong-b/)。新增的两批在两个权重下共用同一组训练种子、环境随机数和评测场景。λ=4 的确认实验由初始实验的换头收益触发。这些数据没有覆盖默认 1,500 次更新的训练预算。

## 追加确认 C

### 原动作头 · 51–56

训练和评测仍使用 λ=4、200 次更新、每次 128 个完整回合。此次同时训练六对，RTX 4070 Ti SUPER 训练计时约 149 秒，包含编译。评测使用种子 6913、6914，教师读出和线性探针在 6915 拟合，在 6916 测试。

| 训练种子 | 接触数 / 512 | 接触率差（百分点） | 仅基线成功 / 仅 JEPA 成功 | 激发容量 | 位置 R² | 速度 R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 51 | 356 / 417 | +11.91 | 25 / 86 | 0.3135 / 0.3121 | 0.6582 / 0.6617 | 0.4499 / 0.4457 |
| 52 | 384 / 271 | -22.07 | 140 / 27 | 0.3128 / 0.3000 | 0.6614 / 0.6633 | 0.4585 / 0.4554 |
| 53 | 353 / 340 | -2.54 | 55 / 42 | 0.3197 / 0.3214 | 0.6692 / 0.6761 | 0.4378 / 0.4463 |
| 54 | 390 / 418 | +5.47 | 11 / 39 | 0.3074 / 0.3028 | 0.6527 / 0.6659 | 0.4654 / 0.4708 |
| 55 | 398 / 393 | -0.98 | 36 / 31 | 0.3219 / 0.3170 | 0.6849 / 0.6913 | 0.4698 / 0.4658 |
| 56 | 425 / 420 | -0.98 | 39 / 34 | 0.3184 / 0.3291 | 0.6837 / 0.6805 | 0.4617 / 0.4739 |

追加组 C 的接触从 **2,306/3,072（75.07%）降至 2,259/3,072（73.54%）**，配对差 −1.53 个百分点。6 对中有 2 对上升。种子 51 增加 61 次，种子 52 减少 113 次。运动目标从 1,740/2,442 到 1,717/2,442，超速接触从 6 次降至 2 次。教师在相同评测场景下成功 484/512。探针的 24,505 个拟合帧与 24,035 个测试帧来自不同回合，位置 R² 均值从 0.66835 上升到 0.67313，速度 R² 均值从 0.45717 上升到 0.45966。两项读出改善同时伴随平均任务接触率下降。

[确认 C 训练标量](results/strong-c/train.jsonl) · [评测及逐轴探针](results/strong-c/summary.json) · [原始回合结局](results/strong-c/episodes.csv)

## 冻结编码器后重新拟合动作头

为检验同一训练规则能否从不同表征读出更有用的动作，丢弃每份模型原来的最后一层，固定两个隐层，使用[统一的岭回归读出](readout.py)。每组沿用自己的冻结探针轨迹和闭环场景。教师使用原版长训 BPTT。拟合前将训练集的 64 维隐层输出逐维标准化，回归目标为 `atanh(clip(教师归一化动作, −0.999999, 0.999999))`，带截距且正规方程加单位阵。将中心和尺度折回线性层，再用 tanh 输出动作。

报告两个指标。动作均方误差在另一批教师轨迹上计算。接触数用新读出独立飞行评测，策略接收自己发出的动作历史，闭环不调用教师。这个对照检验冻结表征在给定读出规则下的可用性，无法单独确定原策略训练过程中收益的因果来源。

```bash
exp=experiments/balloon
"$exp/run.sh" "$exp/readout.py" --checkpoints "$exp/results/policies" \
    --fit-seed 6903 --test-seed 6904 --eval-seeds 6901 6902 --output /outputs/refit-main
"$exp/run.sh" "$exp/readout.py" --checkpoints "$exp/results/small/policies" \
    --fit-seed 6903 --test-seed 6904 --eval-seeds 6901 6902 --output /outputs/refit-small
"$exp/run.sh" "$exp/readout.py" --checkpoints "$exp/results/confirm/policies" \
    --fit-seed 6907 --test-seed 6908 --eval-seeds 6905 6906 --output /outputs/refit-confirm
"$exp/run.sh" "$exp/readout.py" --checkpoints "$exp/results/repeat/policies" \
    --fit-seed 6911 --test-seed 6912 --eval-seeds 6909 6910 --output /outputs/refit-repeat
"$exp/run.sh" "$exp/readout.py" --checkpoints "$exp/results/strong-a/policies" \
    --fit-seed 6907 --test-seed 6908 --eval-seeds 6905 6906 --output /outputs/refit-strong
"$exp/run.sh" "$exp/readout.py" --checkpoints "$exp/results/strong-b/policies" \
    --fit-seed 6911 --test-seed 6912 --eval-seeds 6909 6910 --output /outputs/refit-strong-b
"$exp/run.sh" "$exp/readout.py" --checkpoints "$exp/results/strong-c/policies" \
    --fit-seed 6915 --test-seed 6916 --eval-seeds 6913 6914 --output /outputs/refit-final
```

若验证重新训练的编码器，将上述七个 `--checkpoints` 参数依次换成 `/outputs/train/200`、`/outputs/small/200`、`/outputs/confirm/200`、`/outputs/repeat/200`、`/outputs/strong-a-200`、`/outputs/strong-b-200`、`/outputs/final/200`。

每个 `--output` 目录的 `policies/` 保存重新拟合后的推理权重。加 `--fit-only` 则导出即结束。脚本会拒绝重复的拟合、测试或评测种子。拟合阶段只用教师的因果观测和动作，仿真事件时间仅用于排除结局后的样本。保存后重新加载并逐值核对两层编码器参数与推理结果，之后才读取测试和评测轨迹。例子中直接加载随附的初始实验换头策略，单拍推理输出约 `[−0.01428, 0.19937, −0.00480, 0.45384]`。

```bash
experiments/balloon/run.sh -c '
from crazyflow.balloon.policy import Controller
c = Controller("experiments/balloon/results/readout/policies/42-jepa.npz")
print(c.step([300,220,340,260], [0.,0.,0.,1.], [0.,0.,0.]))
'
experiments/balloon/run.sh experiments/balloon/evaluate.py \
    --checkpoints experiments/balloon/results/readout/policies \
    --eval-seeds 6901 6902 --probe-seeds 6903 6904 --output /outputs/roundtrip-main
```

| 组别 | 训练种子 | 冻结读出后的接触数 / 512 | 动作均方误差 |
| --- | ---: | ---: | ---: |
| [λ=4](results/readout/) | 42 | 377 / 384 | 0.007967 / 0.007905 |
| [λ=4](results/readout/) | 43 | 371 / 381 | 0.009251 / 0.009463 |
| [λ=4](results/readout/) | 44 | 341 / 382 | 0.009198 / 0.008213 |
| [λ=0.25 调参](results/small/readout/) | 42 | 377 / 386 | 0.007967 / 0.008243 |
| [λ=0.25 调参](results/small/readout/) | 43 | 371 / 371 | 0.009251 / 0.009095 |
| [λ=0.25 调参](results/small/readout/) | 44 | 341 / 345 | 0.009198 / 0.008970 |
| [λ=0.25 确认 A](results/confirm/readout/) | 45 | 365 / 362 | 0.009932 / 0.010110 |
| [λ=0.25 确认 A](results/confirm/readout/) | 46 | 421 / 412 | 0.008379 / 0.008622 |
| [λ=0.25 确认 A](results/confirm/readout/) | 47 | 286 / 268 | 0.009983 / 0.010083 |
| [λ=0.25 确认 B](results/repeat/readout/) | 48 | 355 / 331 | 0.011329 / 0.011635 |
| [λ=0.25 确认 B](results/repeat/readout/) | 49 | 364 / 386 | 0.010550 / 0.010399 |
| [λ=0.25 确认 B](results/repeat/readout/) | 50 | 384 / 385 | 0.012184 / 0.012243 |
| [λ=4 确认 A](results/strong-a/readout/) | 45 | 365 / 364 | 0.009932 / 0.009720 |
| [λ=4 确认 A](results/strong-a/readout/) | 46 | 421 / 414 | 0.008379 / 0.008251 |
| [λ=4 确认 A](results/strong-a/readout/) | 47 | 286 / 254 | 0.009983 / 0.009973 |
| [λ=4 确认 B](results/strong-b/readout/) | 48 | 355 / 351 | 0.011329 / 0.010569 |
| [λ=4 确认 B](results/strong-b/readout/) | 49 | 364 / 386 | 0.010550 / 0.010513 |
| [λ=4 确认 B](results/strong-b/readout/) | 50 | 384 / 392 | 0.012184 / 0.011712 |
| [λ=4 确认 C](results/strong-c/readout/) | 51 | 407 / 397 | 0.009205 / 0.009789 |
| [λ=4 确认 C](results/strong-c/readout/) | 52 | 402 / 381 | 0.009494 / 0.009759 |
| [λ=4 确认 C](results/strong-c/readout/) | 53 | 362 / 388 | 0.010019 / 0.008915 |
| [λ=4 确认 C](results/strong-c/readout/) | 54 | 380 / 404 | 0.011847 / 0.010821 |
| [λ=4 确认 C](results/strong-c/readout/) | 55 | 407 / 391 | 0.009458 / 0.009563 |
| [λ=4 确认 C](results/strong-c/readout/) | 56 | 386 / 403 | 0.009002 / 0.008588 |

初始实验 λ=4 的换头结果从 1,089/1,536 增至 1,147/1,536，3 个种子都提高。确认 A、B 的 6 个种子上，教师动作均方误差也全部降低，均值从 0.010393 到 0.010123。然而闭环从 **2,175/3,072（70.80%）降至 2,161/3,072（70.35%）**，配对差 −0.46 个百分点，探索性 95% 区间为 −4.13 至 +3.22 个百分点。改用 λ=0.25 后，A、B 的换头接触降至 2,144/3,072（69.79%）。各批读出的训练轨迹与测试轨迹按种子分开。最先完成的 18 份换头权重另行导出后复跑，9,216 次逐回合结局全部一致。其余换头权重在拟合后先导出再加载评测。

| 42–50 两档权重共用的 9 个种子 | BPTT | λ=0.25 | λ=4 |
| --- | ---: | ---: | ---: |
| 原动作头接触数 / 4,608 | 3,488 | 3,476 | 3,565 |
| 冻结后统一读出接触数 / 4,608 | 3,264 | 3,246 | 3,308 |

## λ=4 的阶段汇总（42–56）

追加确认 C 的换头接触数从 2,344/3,072 到 2,364/3,072，平均提高 0.65 个百分点。下表将 A、B、C 合并，并列出包含原始三种子的汇总。每对策略保持相同训练种子和评测场景。每个训练种子的差值等权，区间以训练种子为单位计算。

| 训练种子 | 动作头 | BPTT 接触数 | JEPA 接触数 | 平均差（百分点） | 探索性 95% 区间（百分点） | 提高的种子 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 45–56 | 原动作头 | 4,589/6,144 | 4,669/6,144 | +1.30 | −4.50 到 +7.11 | 6/12 |
| 45–56 | 统一读出 | 4,519/6,144 | 4,525/6,144 | +0.10 | −2.26 到 +2.46 | 5/12 |
| 42–56 | 原动作头 | 5,794/7,680 | 5,824/7,680 | +0.39 | −4.35 到 +5.13 | 7/15 |
| 42–56 | 统一读出 | 5,608/7,680 | 5,672/7,680 | +0.83 | −1.32 到 +2.98 | 8/15 |

以上 15 个种子中，位置 R² 均值 0.66457 → 0.66846，速度 R² 均值 0.45253 → 0.45635。重新拟合的教师动作均方误差 0.00985 → 0.00958。这些指标反映给定轨迹上的线性可读性和动作逼近精度。闭环还取决于策略自身动作产生的后续观测。当前结果不足以把接触率变化归因于表征改善，也没有证明超过原分支的长训策略。所有结果限于 Crazyflow 仿真。

## 追加验证 D 和全部结果

看到训练种子 45–50 在原动作头下的正差后，再固定 λ=4、200 次更新、批量 128，分别训练 C（51–56）与 D（57–68）。两批都在读取其评测结果前确定条件，合并 18 对作为这轮复核。各批使用未参与本轮调参的独立场景。训练种子 42–68 全部合并只作描述统计。

D 组在另一台机器上使用单张 RTX PRO 5000 72 GB 的第 7 号 GPU，复用总指南中 ToF 的 `crazyflow:dani-crazyrl` 镜像，挂载 dani 版本的代码、配置、资源和补丁。镜像与本地训练组均为 Python 3.12、JAX 0.12.0.1。本组容器 CPU 配额 8，显存池 20%，24 份策略一批并行训练，含编译共 217 秒，原头与换头同时评分。默认启动器使用本地构建的 dani 镜像。使用随附 [D 组权重](results/strong-d/policies/) 可跳过训练，两个 `--checkpoints` 都改为 `experiments/balloon/results/strong-d/policies`。

```bash
exp=experiments/balloon
export BALLOON_CPUS=8 BALLOON_FRACTION=0.20
# 如在同一服务器环境，设置 BALLOON_GPU=7 和 BALLOON_IMAGE=crazyflow:dani-crazyrl
"$exp/run.sh" "$exp/train.py" --weight 4 --seeds {57..68} --output /outputs/last
"$exp/run.sh" "$exp/evaluate.py" --checkpoints /outputs/last/200 \
    --eval-seeds 6917 6918 --probe-seeds 6919 6920 --output /outputs/last-eval
"$exp/run.sh" "$exp/readout.py" --checkpoints /outputs/last/200 \
    --eval-seeds 6917 6918 --fit-seed 6919 --test-seed 6920 --output /outputs/last-readout
python3 "$exp/compare.py"
```

[训练日志](results/strong-d/train.jsonl) · [原头逐场结局](results/strong-d/episodes.csv) · [探针与成对独赢独输](results/strong-d/summary.json) · [冻结读出](results/strong-d/readout/summary.json) · [换头逐场结局](results/strong-d/readout/episodes.csv)

下列区间以训练种子为单位，取配对成功率差的均值 ± t₀.₉₇₅ × 样本标准差 / √n，自由度为 n−1。相同训练组内的模型复用评测场景。区间只反映给定场景下的训练波动，未校正多组比较。C、D 两批还涉及设备和场景差异。请分别看每批的变化方向。[统计脚本](compare.py)重算的是随附结果。

| 训练种子 | 动作头 | BPTT | 加 JEPA | 差值（百分点） | 95% 区间 | 提高的种子 |
|---|---|---:|---:|---:|---:|---:|
| 51–56 | 原动作头 | 2,306 / 3,072 | 2,259 / 3,072 | -1.53 | [-13.53, +10.47] | 2/6 |
| 51–56 | 统一读出 | 2,344 / 3,072 | 2,364 / 3,072 | +0.65 | [-3.72, +5.02] | 3/6 |
| 57–68 | 原动作头 | 4,881 / 6,144 | 4,623 / 6,144 | -4.20 | [-9.60, +1.21] | 3/12 |
| 57–68 | 统一读出 | 4,403 / 6,144 | 4,388 / 6,144 | -0.24 | [-2.49, +2.00] | 5/12 |
| 51–68 | 原动作头 | 7,187 / 9,216 | 6,882 / 9,216 | -3.31 | [-7.95, +1.33] | 5/18 |
| 51–68 | 统一读出 | 6,747 / 9,216 | 6,752 / 9,216 | +0.05 | [-1.76, +1.87] | 8/18 |
| 42–68 | 原动作头 | 10,675 / 13,824 | 10,447 / 13,824 | -1.65 | [-5.09, +1.79] | 10/27 |
| 42–68 | 统一读出 | 10,011 / 13,824 | 10,060 / 13,824 | +0.35 | [-1.11, +1.82] | 13/27 |

| 训练种子 | 位置 R² | 速度 R² | 统一读出动作 MSE |
|---|---:|---:|---:|
| 51–56 | 0.66835 → 0.67313 | 0.45717 → 0.45966 | 0.00984 → 0.00957 |
| 57–68 | 0.65876 → 0.66305 | 0.46507 → 0.46629 | 0.01042 → 0.01031 |
| 51–68 | 0.66196 → 0.66641 | 0.46244 → 0.46408 | 0.01023 → 0.01006 |
| 42–68 | 0.66199 → 0.66605 | 0.45810 → 0.46077 | 0.01010 → 0.00991 |

### D 组逐种子结果

每列左为 BPTT，右为加 JEPA。每个接触数的分母为 512。同批场景上的原分支长训参考策略接触 491 次。

| 种子 | 原动作头 | 统一读出 | 位置 R² | 速度 R² | 统一读出动作 MSE |
|---|---:|---:|---:|---:|---:|
| 57 | 414 / 293 | 388 / 383 | 0.64683 / 0.65279 | 0.46998 / 0.47292 | 0.009522 / 0.009120 |
| 58 | 411 / 410 | 362 / 379 | 0.65914 / 0.66658 | 0.47059 / 0.48985 | 0.010893 / 0.010261 |
| 59 | 405 / 328 | 365 / 378 | 0.65254 / 0.65450 | 0.47965 / 0.47668 | 0.010646 / 0.010525 |
| 60 | 408 / 398 | 389 / 409 | 0.67034 / 0.67575 | 0.45345 / 0.46716 | 0.010658 / 0.009512 |
| 61 | 421 / 428 | 396 / 409 | 0.65379 / 0.66501 | 0.46770 / 0.46081 | 0.010390 / 0.009771 |
| 62 | 394 / 353 | 334 / 330 | 0.64433 / 0.64597 | 0.46443 / 0.46539 | 0.010372 / 0.010556 |
| 63 | 421 / 428 | 312 / 268 | 0.65709 / 0.65916 | 0.44010 / 0.43209 | 0.012282 / 0.012524 |
| 64 | 423 / 402 | 419 / 416 | 0.67712 / 0.67598 | 0.46607 / 0.46661 | 0.007715 / 0.007699 |
| 65 | 417 / 397 | 389 / 374 | 0.65732 / 0.65447 | 0.48090 / 0.47846 | 0.009498 / 0.009901 |
| 66 | 376 / 369 | 356 / 349 | 0.66247 / 0.67511 | 0.46093 / 0.45956 | 0.009461 / 0.009866 |
| 67 | 416 / 392 | 347 / 334 | 0.66844 / 0.65842 | 0.46053 / 0.44769 | 0.013618 / 0.014528 |
| 68 | 375 / 425 | 346 / 359 | 0.65572 / 0.67285 | 0.46650 / 0.47831 | 0.009974 / 0.009421 |

只看复核的 18 个训练种子，原动作头和统一读出的平均差值分别为 -3.31 和 +0.05 个百分点。初筛中出现的收益未在复核中稳定重现。这里的冻结读出测试仅考察线性动作头对同一位教师的模仿能力，不能穷尽表征的其他用途。
