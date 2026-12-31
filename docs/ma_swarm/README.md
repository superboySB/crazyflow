# 四机交叉换位 · MA-BPTT 与 MAPPO

[18 个分支的筛选依据](branches.md) · [查看原始计数](release/scores.json) · [算法和公平性核对](method.md) · [三机追逃对比](https://github.com/superboySB/crazyflow/blob/dani-pursuit/docs/marl.md) · [三对三排球对比](https://github.com/superboySB/crazyflow/blob/dani-hcsp/docs/comparison.md)

四架 Crazyflie 同时穿过五根方柱之间的空隙，飞到对角位置。给三种方法各 **51.2 万个团队回合**，MAPPO 的全队安全到达率为 **98.57%**，MA-BPTT 为 **95.81%**，MAPPO-WM 为 **98.59%**。计入世界模型的采集与拟合后，MA-BPTT 的训练速度约为直接仿真 MAPPO 的 9.3 倍，用同一世界模型采样的 MAPPO-WM 也有相近的加速。

[![左侧 MAPPO、右侧 MA-BPTT 同一场地逐帧对照，下方为 A 机近景和实时安全间隔](media/nominal.gif)](media/nominal.mp4)

| MuJoCo 同步录像 | 观测要点 |
|---|---|
| [原始对角换位](media/nominal.mp4) | A–D 四机绕开中央柱，虚线同色圆标记目标 |
| [起点、目标和柱子同时偏移](media/jitter.mp4) | 同一份扰动施加到左右两组，比较转弯与机间距 |
| [叠加横风](media/wind.mp4) | 观察相同初态下 A 机的侧向修正、队友与方柱间距 |

录像固定取训练种子 1103、每组第 0 局，均使用主实验验证集选出的模型。画面是 25 fps 的 MuJoCo 双视角回放，轨迹来自每秒 500 步的 Crazyflow 仿真。指标按全部物理步判定，两个视频帧之间的违规也会亮灯。录像用同一批权重在 RTX 4070 Ti SUPER 上复飞。对照训练卡上的记录，位置分量的最大绝对差小于 0.35 mm，全部违规标志一致。没有实机数据。

## 1. 独立测试

**通过条件**为 9 秒结束时四机都距离各自目标不超过 0.25 m，且全过程机间距、柱距、场地和高度全部合格。机间距下限为 0.48 m，机心到方柱表面至少 0.12 m，水平场地为 ±2.7 m，航高为 1 ± 0.3 m。具体计算见[任务实现](../../ma_swarm/task.py)。

每个训练种子使用同一组 768 个随机测试回合。下表各随机列分母为 5 个种子 × 256 局，标准场地另计。± 为五个训练种子的样本标准差。团队回报按 45 步求和。

| 方法 | 原始场地 | 初态扰动 | 叠加横风 | 更强扰动 | 随机组成功率 | 团队回报 | 五个种子总用时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [MAPPO](release/mappo) | 5/5 | 1,280 | 1,280 | 1,225 | 98.57 ± 0.21% | 33.02 | 302.62 s |
| [MA-BPTT](release/mabptt) | 5/5 | 1,275 | 1,268 | 1,136 | 95.81 ± 2.16% | 32.63 | 32.68 s |
| [MAPPO-WM](release/mappo_wm) | 5/5 | 1,280 | 1,280 | 1,226 | 98.59 ± 0.31% | 33.02 | 30.71 s |

训练和验证在每个水平轴上独立随机偏移起点、终点和柱心 ±0.13 m，并给每机独立的恒定风加速度 ±0.22 m/s²。测试分别使用 ±0.18 m 无风、±0.18 m 加 ±0.38 m/s²、±0.25 m 加 ±0.50 m/s²。统计包含全部起点。相同种子的测试初态跨算法复用。

| 训练种子 | MAPPO | MA-BPTT | MAPPO-WM | MA-BPTT 减 MAPPO | 各自验证选出的轮次 |
|---:|---:|---:|---:|---:|---|
| 1103 | 98.44% | 97.92% | 98.44% | −0.52 个百分点 | 798 / 800 / 798 |
| 1511 | 98.70% | 97.53% | 98.70% | −1.17 个百分点 | 798 / 790 / 798 |
| 2309 | 98.31% | 96.09% | 98.31% | −2.21 个百分点 | 800 / 790 / 800 |
| 3001 | 98.83% | 94.92% | 99.09% | −3.91 个百分点 | 790 / 790 / 790 |
| 4793 | 98.57% | 92.58% | 98.44% | −5.99 个百分点 | 798 / 798 / 798 |

五次配对中 MA-BPTT 的成功率均低于 MAPPO，差值均值为 −2.76 个百分点，样本标准差为 2.21 个百分点。双侧配对符号翻转检验 p = 0.0625。五个训练种子不足以作普遍推断。差距主要来自更强扰动组。三个随机组合计，MA-BPTT 有 72 局违反柱距，MAPPO 有 4 局。未能全员到达的回合分别有 68 局和 6 局。两类失败可能重叠。

[逐局结果](release/outcomes.npz)的布尔数组维度依次为方法、训练种子、测试组、组内局号。前三轴的名称见 `methods`、`seeds` 和 `suites`。`success` 要求 `safe` 与 `reached` 同时成立。`pair`、`obstacle`、`bounds` 分别标记机间距、柱距、场地或高度违规。

![成功率与训练预算、验证回报与累计用时、随机分组、逐训练种子比较](media/comparison.png)

## 2. 如何比较预算

三种算法各跑 800 轮，使用相同的 5 个初始网络、场景序列、动作噪声、底层飞控和团队回报。每种方法累计 2,304 万次团队决策。**主表对齐的是策略采样量**。世界模型额外用了 230,400 个单机决策。把这笔采集费全部计入每个种子时对比第 790 与 800 轮，按五个种子分摊时对比第 798 与 800 轮。三组在两个预算下的最优验证成功率都是 100%。主要差距出现在独立的更强扰动下。

取三组最短的 30.71 秒作为共同用时上限，MAPPO、MA-BPTT 和 MAPPO-WM 分别完成到第 40、720、800 轮验证。预算内最佳**验证**成功率分别为 72.19%、100.00%、100.00%。这项比较受验证间隔影响，不等同于独立测试。计时包括训练、验证、当次发生的 JAX 编译与缓存读取，两种模型方法分别计入约 13.30 秒建模时间。设备为 RTX PRO 5000 72GB Blackwell，五种子并行，主实验三种算法在同一张卡上依次训练。

### 把省下的时间用于继续训练

两种模型方法均从头跑 26,000 轮，各 1,664 万个团队回合。为控制对照变量，冻结模型、策略初值、批次、训练输入、验证集和 23 次验证机会对齐。两组在同型号的两张卡上各占一张卡，时间包含各自建模成本。每个算法只通过验证选择权重。

| 方法 | 轮次上限 | 五种子总用时 | 随机组成功率 | 团队回报 | 各种子入选轮次 |
|---|---:|---:|---:|---:|---|
| [MAPPO](release/mappo_520) | 520 | 198.16 s | 97.94 ± 0.54% | 32.98 | 520 / 520 / 520 / 520 / 520 |
| [MAPPO](release/mappo) | 800 | 302.62 s | 98.57 ± 0.21% | 33.02 | 798 / 798 / 800 / 790 / 798 |
| [MA-BPTT](release/mabptt_time) | 26,000 | 201.12 s | 99.90 ± 0.06% | 33.72 | 26000 / 26000 / 25998 / 26000 / 26000 |
| [MAPPO-WM](release/mappo_wm_long) | 26,000 | 253.62 s | 99.79 ± 0.15% | 33.66 | 20800 / 22100 / 24700 / 26000 / 24700 |

按相近用时比较，201.12 秒的 MA-BPTT 比 198.16 秒的 MAPPO 高 **1.95 个百分点**。与跑完 800 轮的 MAPPO 相比，MA-BPTT 也高出 **1.33 个百分点**。它使用了 32.5 倍的策略采样量，均在世界模型中生成。

把同一个世界模型交给 MAPPO-WM，再对齐到 26,000 轮，两者都接近满分。3,840 局中 MA-BPTT 失败 4 局，MAPPO-WM 失败 8 局。五组配对中 MA-BPTT 三胜、一平、一负，差值为 +0.10 ± 0.17 个百分点，双侧符号翻转检验 p = 0.375。这组数据支持利用世界模型加速采样，难以单凭这 4 局的差距认定哪种梯度算法更好。

![延长训练后随用时变化的验证回报和五种子配对测试成功率](media/extended.png)

第 520 轮是根据试跑耗时预设的近似对照，沿用 800 轮的退火计划，只有 14 次验证机会。800 轮 MAPPO 与两组长训都有 23 次验证机会。延长训练与主实验使用相同的测试场景。这个补充实验考察如何使用可用时间，样本量和梯度更新次数都未对齐。

## 3. 复现 MA-BPTT 的哪一部分

依据 [MA-BPTT 项目与论文](https://mabptt.github.io/) 学习单机闭环转移。将它复制到四架飞机，实时重算相对几何与观测，共同构成可微团队模型。整个回合的团队回报可以通过一架飞机对另一架飞机的影响反传。MAPPO 由集中式价值网络估计团队优势，各机独立执行同一套策略。MAPPO-WM 只替换 MAPPO 的采样环境，用它和 MA-BPTT 对照，可以在相同的模型误差下比较更新方法。

```mermaid
flowchart TD
    C["Crazyflow · 500 Hz 四旋翼与状态飞控"] -->|单机轨迹| D["监督拟合闭环转移，再冻结"]
    O["每机 14 维观测"] --> A["共享 actor · 14 → 32 → 32 → 2"]
    A --> U["四个二维速度指令 · 5 Hz"]
    U -->|MAPPO| C
    D --> W["同一模型复制四份，重算相对几何"]
    U -->|MA-BPTT / MAPPO-WM| W
    W --> O
    C --> O
    W --> R["同一团队回报"]
    C --> R
    R -->|MA-BPTT| G["跨时间和队友反传 45 步"]
    R -->|两种 MAPPO| V["全队 critic、GAE、裁剪策略梯度"]
    V --> A
    G --> A
    C --> T["统一闭环验证、独立测试与 MuJoCo 回放"]
```

[世界模型](release/model)在 4,096 条单机轨迹上训练 4,000 次，独立选模集 1,024 条，选中第 3,800 次。在另外 1,024 条开环测试轨迹上，0.2、1、3、9 秒的水平位置 RMSE 分别为 0.28、0.41、0.63、1.14 cm。模型误差没有涵盖全部闭环状态分布。[完整算法、奖励公式与局限](method.md)

## 4. 从空目录启动 Docker

Linux x86-64 主机已有 Docker 和 Bash 即可运行。Python、MuJoCo、JAX、FFmpeg、TensorBoard 和下载代码用的 Git 都在容器中。首次构建需要联网，训练和评测容器关闭外网。默认使用 CPU。GPU 加速要求已有驱动和 Docker GPU 支持，构建和运行都可指定 `CF_DEVICE=gpu CF_GPUS=device=0`。

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" -w /work alpine/git@sha256:9715cfe170c5ace9f686bf65e325bca30296b8ad7ba20a910e4db2df17a224d5 \
  clone --depth 1 --single-branch --branch swarm-diagonal-swap https://github.com/superboySB/crazyflow.git swarm-diagonal-swap
cd swarm-diagonal-swap
./swarm setup
./swarm test
./swarm audit
./swarm evaluate
./swarm movie
./swarm plot
./swarm tensorboard
```

- `audit` 把每套策略单独和成批复飞，与验证日志核对。逐项差值保存在 `outputs/ma/audit.json`，可与[发布的核对结果](release/audit.json)比对。
- `evaluate` 使用随附的[发布权重与训练记录](release)，生成 `outputs/ma/scores.json`、`outcomes.npz` 和 `traces.npz`。复飞全部种子需要一定时间。CPU 主实验按 MAPPO、MA-BPTT、MAPPO-WM 的顺序复测，成功率依次为 98.57%、95.81%、98.59%，临界回合会因设备和编译变化而产生微小差别。
- `movie` 从新生成的轨迹绘制 `outputs/ma/movies/` 下三段视频和 GIF，不需要桌面或 X11。仅录制横风组可用 `./swarm movie --suite wind`。默认 `plot` 用发布数据再绘制 `outputs/ma/comparison.png` 和 `extended.png`。复评曲线改用 `./swarm plot --results outputs/ma/scores.json`。
- 在 [TensorBoard](http://127.0.0.1:6006) 查看 `success`、`reward`、`train_return` 和模型 `rmse_45`。端口可改为 `TB_PORT=16106 ./swarm tensorboard`，按 Ctrl+C 停止。源码、权重与日志只读挂载，脚本仅写入本地 `outputs/`。

### 从头长训

正式训练使用同版本 JAX 0.12.0.1、Optax 0.2.9 和 TensorBoard 2.21.0 的既有 GPU 容器。独立[镜像和依赖锁](../../ma_swarm/docker)用于从空环境复现。训练和验证均用当前分支里的 Crazyflow 源码。多机部署或更换编译环境时不保证逐位重现。

```bash
export CF_DEVICE=gpu CF_GPUS=device=0
./swarm setup
./swarm fit
./swarm train
./swarm time-trial
./swarm wm-trial
./swarm audit --release outputs/ma --out outputs/retrained/audit.json
./swarm evaluate --release outputs/ma --out outputs/retrained
./swarm movie --input outputs/retrained/traces.npz --out outputs/retrained/movies
./swarm plot --root outputs/ma --results outputs/retrained/scores.json --out outputs/retrained/comparison.png
./swarm tensorboard outputs/ma
```

只复现 800 轮主实验可跳过 `time-trial` 和 `wm-trial`。训练目录已存在时会中止以保护记录，可用 `--out outputs/run2` 指定新目录并同步修改后续路径。仅验证链路可用小批量冒烟测试，结果没有比较意义。

```bash
./swarm fit --out outputs/smoke --smoke
./swarm train --out outputs/smoke --smoke
./swarm evaluate --smoke --release outputs/smoke --out outputs/smoke-eval
./swarm movie --input outputs/smoke-eval/traces.npz --out outputs/smoke-eval/movies
```
