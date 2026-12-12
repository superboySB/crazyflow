# 将作者的 INTACT-JEPA 和 SADL 训练代码接入 ToF

这里评估两个独立任务。一个用 PPO 发布策略的轨迹，另一个用 APPO 发布策略的轨迹。两者都要在连续多步的避障和悬停任务中模仿教师。原论文有目标图像，本任务只有目标方向、高度和传感器历史。为此，Direct 推理使用当前观测预测的第七拍目标。另测保留普通动作头、仅在训练中使用作者损失的方案。

[作者源码校验表](sources.sha256) · [原环境及奖励](../README.md#部署接口) · [动作历史诊断](shortcut.md) · [配对统计](evidence/summary.csv)

## Direct 闭环结果

[清除历史动作](evidence/official-confirm-holdout/results.csv)组每格 6144 场，[保留历史动作](evidence/official-keep-holdout/results.csv)组每格 3072 场。前两行每种教师六个训练种子，最后一行三个。各列均使用自己的训练动作头。

| 教师与历史 | plain | actor | control | intact | sadl |
|---|---:|---:|---:|---:|---:|
| PPO 清除 | 577 | 1576 | 1974 | 10 | 8 |
| APPO 清除 | 349 | 1512 | 1799 | 5 | 11 |
| PPO 保留 | 721 | 1118 | 1283 | 9 | 9 |

短预算下所有模型都远低于第一轮的长训学生。用训练时真实未来构造意图、部署改为预测目标的两个组尤其差。以 APPO 为例，control、intact、sadl 的速度探针 R² 从 0.546 到 0.571 和 0.582，动作误差却从 0.01393 增至 0.02109 和 0.02102。在真实历史中，[只换下一帧里的四维动作记录](shortcut.md)会使局部动作误差扩大 4 倍以上。清除这条捷径后仍未追上 control。真实第七帧离线也没有补上差距。这些证据支持在该任务上保留行为克隆，不能据此给作者的原图像任务下结论。

## 保留行为克隆头的长训练

为检查 Direct 低分是否会掩盖表征学习的价值，单独用完整 PPO 历史、普通动作头和 5000 次更新重新训练。只变动编码器收到的辅助梯度。每个条件有 3 个训练种子 × 1024 场。此处的 sadl 组同时含 INTACT。取 [同一批起始状态的逐模型结果](evidence/official-aux-eval/results.csv)和[配对区间](evidence/summary.csv)中 ref 为 plain 的行。

| 训练目标 | 原头成功 | 相对纯动作，百分点 [95% 区间] | 冻结换头成功 | 速度 R² | 净空 R² | 距离 R² |
|---|---:|---:|---:|---:|---:|---:|
| 纯动作 plain | 2845（92.61%） | — | 2862 | 0.382 | 0.152 | 0.165 |
| 加 INTACT | 2836（92.32%） | −0.29 [−1.61, 0.97] | 2841 | 0.550 | 0.150 | 0.174 |
| 加 INTACT 与 SADL | 2854（92.90%） | +0.29 [−1.10, 1.55] | 2844 | 0.553 | 0.151 | 0.175 |

原头的第三组在 3 个种子上均比纯动作高，一共多成功 9 场。单独比较加不加 SADL 提高 0.59 个百分点，区间 [−0.10, 1.26]。换头后第三组比纯动作少成功 18 场。现有结果支持速度在冻结表征中更易读出，尚不能确认任务收益。两类实验的训练时长、部署方式和学习率均不同，不能把长短组之差归因于单一模块。

## 准备与直接推理

宿主机用 Linux x86-64、Git、Bash、Docker、Python 3.10+ 和 pip，训练需要一张支持 CUDA 的显卡、NVIDIA 驱动和 Container Toolkit。从 dani-jepa 根目录开始，已有对应工作树时直接进入。准备脚本创建基于 dani-crazyrl 的独立工作树，不切换原目录。两个教师的 NPZ 都会校验。

```bash
bash experiments/prepare "$PWD" ../crazyflow-tof-je
cd ../crazyflow-tof-je
experiments/tof/run build
d=experiments/tof/official
TOF_GPU=cpu experiments/tof/run "$d/direct.py" --inputs "$d/evidence/weights" \
  --packet "$d/evidence/packet.npz" --out outputs/packet-example
```

单次推理无需下载作者源码。[样例](evidence/packet.npz)是 PPO 探针世界 0 的首拍，取教师标准化观测反变换为环境输入。传入 `obs`（344 个已按传感器倍率缩放、尚未用教师统计标准化的 float32）和 `previous`（4 个 tanh 空间分量）。重置传 4 个零。下次传实际执行命令的四个 tanh 值。返回的也是 tanh 空间命令。两个[随库权重](evidence/weights/)的首拍输出约为 INTACT [0.12810, 0.24657, −0.29798, 0.61440]、INTACT 加 SADL [0.10267, 0.27016, −0.31431, 0.59457]。这两个权重用于检查接口。

每拍取 10×28 历史和最新 8×8 深度。28 维由机体速度 3、旋转矩阵 9、角速度 3、水平目标方向和目标高度 3、高度差 1、期望速度 1、前一指令 4、侧后下测距 4 构成。除以教师标准差加 0.01 前先减均值。输出转换为 roll、pitch 各 ±π/6 rad，yaw 角速度 ±π/1.5 rad/s，推力为 `(q[3]+1)/2 × 0.775313294` N。环境内部执行一次 tanh，送入仿真前对 q 限幅到 ±0.999999 并取 atanh。控制频率 15 Hz，物理频率 150 Hz。环境使用 [5 项奖励、失败优先级及终止判据](../README.md#奖励和评测)。学生只用示范训练，评测时用仿真器真值判定成功。

## 重跑全部实验

```bash
export TOF_GPU=0
experiments/tof/official/reproduce
```

[脚本](reproduce)中每条命令也能分开运行。若复用了第一轮相同的完整训练和探针数据，跳过其中的 `data.py`。其他输出用全新目录。默认训练容器为 `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime`，可设 `TORCH_IMAGE` 指向已有等价镜像。首次训练会用 Git 获取下面两个固定提交，校验所用源文件和 einops 0.8.1 的 wheel，解压在 `outputs/official-src/`，不修改宿主机安装的包。

- 作者损失和 Direct 训练实测用 RTX PRO 5000 72 GB、Python 3.12.16、PyTorch 2.11.0+cu128、NumPy 2.3.5，已有镜像 `ndm-gym:causal-cu128`。本地保留动作头的长训练用 RTX 4070 Ti SUPER 的 `ndm-gym:reimplementation`，PyTorch 2.11.0+cu126，同版 Python 和 NumPy。未用默认公共镜像重跑整套训练。
- [采样和仿真容器](../run)来自 PPO 基底的 `docker/crazyflow.Dockerfile`。实测 JAX 0.12.0.1。主评测用服务器卡，保留历史及长训练评测用本地卡。每一组内统一设备和初始状态。不同设备、编译缓存和库版本可能改变逐场标记。训练的随机种子和参数、地图与冻结探针均固定。
- 采样用 [data.py](../data.py)，训练 1024 个世界、探针 256 个，每个 256 拍。地图和初态种子分别为 (5711, 71) 和 (5712, 72)。8 帧窗口剔除前 7 个转移中任一次跨回合的样本，保留有效窗口的 7 个动作。上一拍命令取同回合教师日志，重置时清零。

只跑一个 PPO 种子时用下列命令代替完整脚本。优先运行作者 PyTorch 与 JAX 的逐动作核对，再做闭环。

```bash
export TOF_GPU=0
d=experiments/tof/official
"$d/torch-run" setup
experiments/tof/run experiments/tof/data.py --output outputs/teacher
"$d/torch-run" "$d/fit.py" --out outputs/mini --teacher ppo --seeds 71
"$d/torch-run" "$d/parity.py" outputs/mini outputs/reference
TOF_GPU=cpu experiments/tof/run "$d/check.py" outputs/mini outputs/reference
experiments/tof/run "$d/direct.py" --inputs outputs/mini --out outputs/mini-eval --readout
```

## 哪些地方沿用了原版

1. [INTACT-JEPA f090746](https://github.com/zju3dv/INTACT-JEPA/tree/f0907464299f29a19844fdcae835f8a47749e5d9) 的 JEPA、ARPredictor、Embedder、MLP、IntentActionActor、SIGReg 都直接导入。为避免导入训练服务，[fit.py](fit.py) 从该提交的 train.py 提取三个未修改的纯张量函数 `construct_intents`、`predict_adjacent_latents`、`paired_intent_action_loss`。使用 3 帧历史，预测 7 个相邻转移。局部意图看下一步和当前的表征差，目标意图看同一窗口末帧的停止梯度表征和当前表征之差。
2. [SADL 45dc31a](https://github.com/zju3dv/SADL/tree/45dc31a0c7019231932fe28dce28d49037a8cdda) 的 CanonicalCapacityMatching 直接接收投影前 h（批×时间×通道）及投影后 z（时间×批×通道）。用 `reference_excitation_free_energy`，α = 0.5，SNR = 9，ridge = 0.001。SIGReg 用 1024 个投影、17 个积分节点。桥接损失的 0.01 权重只计一次。
3. [parity.py](parity.py) 调用作者 `JEPA.get_action(horizon=1)`，[check.py](check.py) 对比 [JAX 推理](direct.py)。PPO 种子 71 在 1024 个探针窗口、三种模型、预测目标及零意图两种条件上的动作分量最大绝对差为 1.014 × 10⁻⁶ 以内。[逐项误差](evidence/parity.json)的 future 列使用真实未来，仅用于离线诊断。

**针对飞行做的改动**包括用 344 → 64 → 64 → 32 的 ELU 编码器替代图像骨干，32 → 128 → 32 的 BN 投影器，2 层 2 头预测器，动作 4 维，动作嵌入 32 维，意图头宽 96、深 3。动作直接在 tanh 空间学习，使用 PyTorch 默认的注意力算子。采用 SADL 主线的 SIGReg 系数 0.015 和 1% 预热加余弦衰减。INTACT 单仓默认的逐维动作标准化、0.02 系数和固定学习率没有照搬。本文未使用原图像数据集、论文权重或规划器。

## 训练对照

Direct 组每次 256 个窗口，1000 次更新。AdamW 峰值学习率 0.0005，权重衰减 0.001。模型、目标预测器和普通动作头分别裁剪梯度范数到 1。MLP 目标预测器为 344 → 128 → 128 → 344，以窗口首帧预测末帧，单独优化均方误差，不接收策略梯度。部署只读当前观测 x 和上一实际命令，目标意图为 `z(guide(x)) − z(x)`。

| 标识 | 动作头和训练信号 |
|---|---|
| plain | 32 → 4，tanh 后模仿前 7 拍动作，均方误差 |
| actor | 作者意图头，意图恒为 0，前 7 拍动作负对数似然乘 0.15 |
| control | 同意图头，训练和部署都用因果预测目标，动作负对数似然乘 0.15 |
| intact | 表征预测 MSE + 0.015 SIGReg + 0.1 局部动作 NLL + 0.05 目标动作 NLL。训练目标为真实未来，部署用预测目标 |
| sadl | 完整 intact 再加 SADL 的桥接损失 |
| 后缀 -linear | 同一个已训练编码器，重新用相同规则拟合 32 → 4 的线性头，完全不需要意图输入 |
| 后缀 -zero | 只在推理时将意图置零，见[初步排查](evidence/official-first-eval/results.csv)和[先导](evidence/official-pilot-eval/results.csv) |

Direct 组中，除 plain 外也训练了从 h 停梯度的普通头以供诊断，部署用作者动作头的前四个均值。control 训练会将真实与预测输入先后送入共享 BN，预测目标分支的编码器接收梯度。与 intact 的差异包括训练目标可用性和归一化统计，不能全部归给一个损失。

- 主组将标准化后每帧 [20,24) 的动作历史全置零，共 40 维，仍单独提供上一动作。PPO、APPO 各 81–86 六个种子。另有 PPO 81–83 保留完整历史的 `--keep` 对照。两组地图和初态种子均为 (9413, 111)，每个权重 1024 场。
- 长训练单独保留全部历史和普通动作头，动作均方误差直接训练编码器。原版的完整损失整体乘 0.002，仅作辅助，执行时丢弃所有预测与意图模块。PPO 91–93 三个新种子，5000 次更新，学习率峰值 0.002，地图和初态 (9414, 112)。与同预算 plain 配对。
- 冻结探针使用全部有效窗口。岭回归从 h 预测七拍后速度 3、净空和距离各 1 维，报告留出数据 R²，速度为三轴均值。统一换头对教师的 atanh 动作拟合同形式回归，执行时取 tanh。协方差矩阵加 0.0001 I，截距无惩罚。
- 闭环对所有方法复用相同初态和逐拍噪声。只计每个世界首回合。95% 探索性区间独立重采样训练种子和地图编号 20,000 次，整张地图内的初始世界共同计入，重复训练不增加独立地图数量。没有多重比较校正。

## 如何核对

[训练记录](evidence/training.json)保存了 89 个训练模型的配置和损失轨迹。前期 1000 步运行在增加命令行选项之前，未写 lr 与 aux 字段时分别按 0.0005 和无辅助缩放模式解读。[report.py](report.py)逐场读取成功、超时、碰撞、失稳和非法值，核对奖励均值、场数和成败计数，重新汇总成功率、动作误差、冻结探针和配对区间。重复出现的同名模型使用不同的 ref 列。先导 PPO 71 的两份样例权重也核对 SHA-256。重训后传 `outputs --weights` 验证各次新导出与新评测一致。

```bash
d=experiments/tof/official
TOF_GPU=cpu experiments/tof/run "$d/report.py" > outputs/official-check.csv
diff -u "$d/evidence/summary.csv" outputs/official-check.csv
```
