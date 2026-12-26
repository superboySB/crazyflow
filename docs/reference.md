# 参考轨迹控制器与原有的飞行基准

[返回用户手册](../README.md) · [论文直出策略](direct.md)

[离线交互回放](../reports/flight.html) · [21 秒 MP4](../assets/media/flight.mp4) · [逐回合结果](../assets/results/episodes.csv) · [动力学辨识](identification.md) · [模型接口](models.md)

[![五种镜头的实际闭环飞行，左侧展示三维轨迹，右侧展示固定机载相机的投影。点击观看 MP4。](../assets/media/flight.gif)](../assets/media/flight.mp4)

这个分支在 **Crazyflow 的 cf21B_500 四旋翼模型**上复现 *Learning Agile Aerial Cinematography from Egocentric Videos* 的机动效果。控制器每秒输出 50 条推力和机体角速度指令，Crazyflow 每秒积分 150 次。预览来自同一个测试种子的第 0 回合，包含实际姿态和出画时刻。下载仓库后，直接在浏览器打开 `reports/flight.html` 即可看 13 条完整或截至碰撞的飞行，无需安装软件。

**先了解复现范围。** 这里在给定拍摄意图、主体三维定位和已知地图的条件下训练。用物理可行的参考机动和可微闭环控制保证飞行，再独立验证视频先验驱动的 PPO/AMP 风格残差。动作类型由拍摄规划器指定。论文的七段原始示范、主体三维真值和原机型辨识参数不全。环绕和接近使用另一个复现项目的 VGGT 位姿估计，特技风格先验由程序生成。成绩属于本分支的仿真协议，不能推出原论文的指标、单目自主定位能力或实机可靠性。

## 1. 用 Docker 跑第一次飞行

在 Linux x86_64 主机的 Crazyflow 仓库根目录执行。已在本分支时可以直接从构建开始。

```bash
git switch dani_aerial_cinematography
./cine setup cpu
./cine python -m cinema.evaluate --episodes 8 --seed 91001 --out outputs/demo
./cine python -m cinema.viewer outputs/demo/flights/*.npz --out outputs/demo/flight.html
```

用浏览器打开 `outputs/demo/flight.html`。左边拖动三维视角，右边查看机载视野。按空格暂停，左右键逐帧，点击「跳至最小净空」检查最近障碍或接触。底部四条曲线分别是推力除以质量、滚转、俯仰和偏航角速度。**先看垂直回环的前 2 秒**，留意机体倒置时主体何时离开画面。完整的 30 秒均值会稀释这段出画。

- 默认每种镜头飞 8 场，导出每组第 0 场。所有 40 场都写入 `episodes.csv`，汇总、参数和权重校验值写入 `summary.json`。更换实验请用新的输出目录，避免混入旧的回放。
- CPU 足以推理和复算。训练推荐 NVIDIA GPU。执行 `./cine setup gpu` 后，将 `GPU=0` 放在训练命令前，卡号按自己的空闲设备修改。每个进程只使用一张卡。
- [Docker 依赖与设备检查](docker.md)介绍构建、参数文件挂载和本地 TensorBoard。[回放与导出](viewer.md)列出 NPZ 字段、相机约定、GIF 和 MP4 操作。

## 2. 复飞指定场景

以下三组命令对应正式评测中的常规风格、密集圆柱和一次失败的变速跟拍。每个回合使用 `seed`、风格和从 0 开始的编号生成，单独重跑不用先生成前面的回合。

```bash
./cine python -m cinema.evaluate --style orbit approach powerloop corkscrew \
  --episodes 64 --seed 91001 --seconds 30 --save 0 1 --out outputs/styles
./cine python -m cinema.evaluate --style track --count 20 --seconds 80 \
  --episodes 64 --seed 91002 --save 0 1 --out outputs/pillars
./cine python -m cinema.evaluate --style track --path stop --count 20 --stress 1.5 \
  --speed 4 --seed 91001 --offset 1 --episodes 1 --out outputs/failure
./cine python -m cinema.viewer outputs/failure/flights/*.npz \
  outputs/pillars/flights/*.npz outputs/styles/flights/*.npz --out outputs/compare.html
```

`--path` 可取平面多频曲线 `random`、直线往返 `line`、八字 `eight`、带高度变化的八字 `climb` 和变速近停 `stop`。`--speed` 调整轨迹时间尺度，实际速度由路径决定。`--stress` 同比例缩放初始位姿、速度、角速度、推力效率和恒定风扰动。`--count` 只影响跟拍，允许 0、5、10、15、20 根柱。只有主体路径被预留净空。

### 推理与换模型

| 用途 | 默认或可选权重 | 输入 → 输出 |
| --- | --- | --- |
| 跟拍 | [rushfocus](../assets/models/rushfocus/actor.npz) | 32 维跟踪状态 + 5 维视线及尺度特征 → 4 维 CTBR 修正 |
| 四种镜头 | [base61](../assets/models/base61/actor.npz) | 32 维跟踪状态 → 4 维 CTBR 修正 |
| 强扰动和辅助任务对照 | [hard61](../assets/models/hard61/actor.npz)、[hard62](../assets/models/hard62/actor.npz)、[jepa61](../assets/models/jepa61/actor.npz) | 相同的 32 → 4 接口。JEPA 训练头从 96 维隐变量和 4 维动作预测下一拍 96 维表征 |
| 每种风格各自的 PPO | `assets/models/{amp,shot}-风格/residual.npz` | 58 维观测 → 4 维高斯均值和 1 个价值，确定性推理使用均值 |
| AMP 判别器 | 与对应 PPO 在同一文件 | 相邻两帧各 24 维 → 1 个实数风格分数，仅训练使用 |

控制器将网络修正、前馈和弱反馈合成最终 CTBR。推理需要同步的参考状态，输入不包含电机转速。完整的索引、归一化、动作限幅和物理单位见[模型说明](models.md)。

```bash
# 只启用控制器，随后比较完整回合和短窗口 PPO/AMP
./cine python -m cinema.evaluate --style powerloop --out outputs/base
./cine python -m cinema.evaluate --style powerloop --amp-dir assets/models --out outputs/amp
./cine python -m cinema.evaluate --style powerloop --amp-dir assets/models --shot-only --out outputs/shot

# 从已录制的状态重算所有动作，核对单步推理与闭环指令
./cine python -m cinema.infer outputs/base/flights/*.npz outputs/amp/flights/*.npz
```

普通换模用 `--weights 路径/actor.npz`。PPO 文件绑定风格和基础模型的 SHA-256。用自己的模型时，`--weights` 需指向训练残差时用的同一文件，`--amp-dir` 指向包含 `amp-powerloop/` 等子目录的父目录。无学习对照用 `--control`，固定跟拍距离对照用 `--fixed-radius`。

### 在自己的循环中调用

示例从刚才导出的轨迹读取观测。接入模拟器时，每次改为取得当前状态和当前参考，执行返回的指令 20 ms，再读取新状态。

```bash
./cine python - <<'PY'
from pathlib import Path
import numpy as np
from cinema import policy, infer

actor = policy.load(Path("assets/models/rushfocus/actor.npz"))
memory = None
with np.load("outputs/demo/flights/track-91001-0.npz") as f:
    x, desired, target = f["x"], f["desired"], f["target"]
    obstacles = f["obstacles"][None]
    for i in range(int(f["valid"].sum()) - 1):
        u, memory = infer.command(actor, x[i:i+1, :13], desired[i:i+1],
                                  target[i:i+1], obstacles, memory)
    print(u[0])  # m/s², rad/s, rad/s, rad/s
PY
```

每个新回合把 `memory` 重置为 `None`。批量输入的形状依次为 B×13、B×17、B×3、B×N×3。机体系前、左、上，四元数顺序 xyzw。控制器只适用于提供上述状态和拍摄参考的仿真接口。

## 3. 动力学与训练

```mermaid
flowchart LR
    A[主体定位与地图] --> B[拍摄参考]
    C[回环与螺旋的动力学求解] --> B
    B --> D[可微跟踪控制器]
    D --> E[CTBR]
    E --> F[Crazyflow 四电机与刚体]
    F -->|当前状态| D
    G[视频位姿或解析示范] --> H[七通道 DMP]
    H --> I[AMP 判别器]
    F -->|相邻状态| I
    I -->|训练奖励| J[可选 PPO 风格残差]
    J --> E
    F --> K[独立评测与回放]
```

### 确认机体与示范

默认机体质量 43.4 g。复飞发布权重直接使用[原始动力学参数](../config/dynamics/first_principles/params.toml)。如需更换机体，先读[完整辨识教程](identification.md)。下列命令用合成日志验证拟合和留出误差，再创建实测模板。不会修改默认参数。

```bash
./cine python -m crazyflow.identify_physics check
./cine python -m crazyflow.identify_physics init
./cine python -m cinema.priors --output outputs/priors
```

换表后用 `CINE_PARAMS=outputs/measurements/physical.toml` 指定新文件，并重新求解机动和训练。视频链路从已归档的数值位姿开始，支持导入自己的有主体轨迹标注的 NPZ。详见[数据来源、尺度和 DMP 拟合](priors.md)。

### 先短训，再复训

训练目录包含 `config.json`、`metrics.jsonl`、TensorBoard 事件和最终权重。每次用新目录。以下命令分别是软件检查、基础长训、跟拍微调和风格训练。后两条各自从发布权重开始。

```bash
./cine python -m cinema.train --steps 2 --batch 8 --horizon 8 --interval 1 --out outputs/smoke

GPU=0 ./cine python -m cinema.train --steps 4200 --batch 2048 --horizon 72 \
  --lr .0025 --seed 61 --out outputs/base61
GPU=0 ./cine python -m cinema.tracking --init assets/models/hard61/actor.npz \
  --camera --difficult --horizon 100 --seed 84 --framing 6 --out outputs/rushfocus
GPU=0 ./cine python -m cinema.amp --style powerloop --tracker assets/models/base61/actor.npz \
  --steps 2200 --out outputs/amp-powerloop
./cine python -m cinema.evaluate --style track --weights outputs/rushfocus/actor.npz --out outputs/refly
```

完整重训用一条命令按依赖顺序训练全部 20 个模型，随后复跑开发集、正式评测和比较图。默认使用随仓库发布的动力学轨迹，设 `SOLVE=1` 可连轨迹一起重算。单卡顺序执行，同一目录不能重复使用。固定种子不能消除跨硬件的浮点差异。

```bash
SOLVE=1 GPU=0 ./scripts/reproduce.sh outputs/retrain
./cine tensorboard --logdir assets/models
```

浏览 [127.0.0.1:6006](http://127.0.0.1:6006) 查看发布曲线。把日志目录换成 `outputs/retrain` 可看新训练。全部运行合计约 **47.20 亿个 50 Hz 训练样本**，包含重采样和随机窗口，不能视为同等数量的独立飞行。模型目录只保留终点权重、配置和训练记录。需要查看参数取舍、分支来源和评测协议时，见[实验记录](experiments.md)。

## 4. 独立测试与结果

正式评测固定模型后在 CPU Docker 中重飞，共 **5,632 个模型与场景组合**。两个测试种子为 91001 和 91002，每组按编号配对。相同场景被多个策略使用。下表风格测试各 128 场、每场 30 秒，无柱体，主体按随机多频曲线移动。几何判据只看实际状态，整段无接触且动作几何通过才计成功。

| base61 镜头 | 完整且通过 | 出画帧 | 光轴平均偏差 | 对参考位置 RMSE |
| --- | ---: | ---: | ---: | ---: |
| 环绕 | 128/128 | 0.0016% | 8.98° | 4.14 cm |
| 接近 | 128/128 | 0% | 3.69° | 1.88 cm |
| 垂直回环 | 128/128 | 2.5769% | 13.92° | 1.53 cm |
| 螺旋翻滚 | 128/128 | 0% | 12.29° | 1.46 cm |

垂直回环前 2 秒的出画率为 **38.30%**。这是固定相机跟随机身翻转的代价。完整回合 AMP 使该值降至 37.31%，但四种镜头的平均构图角误差均增加。因此默认演示采用 base61。对独立重建或解析示范的相似度只有 0.225–0.293，完成动作几何不等于复现原视频的运动细节。

跟拍在 20 × 20 × 3 m 范围内进行，柱半径 1 m。5、10、15、20 柱各 128 场、每场 80 秒，rushfocus 自适应距离共 **512/512** 完整，出画率各约 0.019%，主体峰值速度 6.06 m/s。20 柱下固定距离只完成 66/128 场。压力测试把扰动提高到 1.5 倍，每场 30 秒。高速组完成 **62/64**，变速近停组 **51/64**，高度变化组 **63/64**。最后一条交互回放保留变速跟拍接触失败。

![独立风格、圆柱和压力测试，按相同场景配对，包含提前终止回合](../assets/media/comparisons.png)

### 复算表格、重新飞行和导出视频

```bash
# 检查代码、物理、推理、权重和日志，复算发布数据
./cine python -m pytest -q
./cine python -m cinema.benchmark --from-csv assets/results/episodes.csv --out outputs/recount

# 换成真正的闭环重飞，包含全部消融组和失败
./cine python -m cinema.benchmark --out outputs/benchmark
./cine python -m cinema.figures --results outputs/benchmark/episodes.csv --out outputs/charts
./cine python -m cinema.gallery --preview --out outputs/gallery
```

最后一条生成 `flight.html`、`flight.mp4`、`flight.gif` 和逐条观测 NPZ。它还从记录观测复算动作，并检查飞行结论与发布表一致。更多数据见[逐回合 CSV](../assets/results/episodes.csv)、[64 组汇总](../assets/results/summary.csv)、[权重校验值](../assets/results/frozen.json)与[几何检查说明](geometry.md)。

Crazyflow 动力学沿用 [MIT 许可](../LICENSE)。示范数据和评测适配的来源见[附带许可](../assets/priors/LICENSE)。
