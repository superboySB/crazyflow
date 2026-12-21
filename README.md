# Dani JEPA · 小飞机 RGB 钻缝

让 Crazyflie 从不规则孔洞中穿过。飞机每秒用 25 帧 RGB 和机载横滚、俯仰角做闭环控制，Crazyflow 以 150 Hz 推进动力学。机载策略用 64 维 GRU 记忆更新控制命令。训练时借鉴 [open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa/tree/06d9d051a2b2f953822b526c07afe4f863726a92)，用当前表征和动作预测短程表征变化。

**本轮结果**　在第一轮四类新轮廓上，先导集选出的 field 策略在常规和强扰动下分别成功 **97.39% 和 87.81%**。同预算、同视觉输入的 bank 对照为 97.10% 和 88.01%。混合示教 BC 为 31.43% 和 6.43%。[第二轮窄缝](#更窄的开口)中的 JEPA 成功率为 90.22% 和 71.09%，与同预算闭环 BC 的差值区间均跨零。

![Crazyflow 闭环仿真。左侧为外部轨迹，右侧为机身投影、实际机载 RGB 和飞行状态。](assets/media/gap-flight.gif)

图中是已公开的折返支臂场景 3，策略为 [field-63](flight/results/pulse/field-63.npz)。动画以四分之一速度播放，在最小净空处短暂停留。它取自一次实际闭环仿真，作为观察飞行行为的例子。评测使用全部场景。

[启动回放](#1-启动回放) · [看结果与复评](#2-看结果与复评) · [训练](#3-训练) · [接入策略](#4-接入策略) · [数据与复现](#5-数据与复现)

## 1. 启动回放

主机需要 Git、Bash 和 Docker。以下命令从分支根目录运行。CPU 可以生成交互回放、复核统计和重新飞行。GPU 训练需要 NVIDIA 驱动及 Container Toolkit，所有 Python 依赖装在镜像里。

```bash
git clone --branch dani-jepa https://github.com/superboySB/crazyflow.git
cd crazyflow
./jepa setup cpu
./jepa play --gif
```

用浏览器打开 `outputs/viewer/index.html`。页面可直接离线打开，无需显示服务器或端口。空格播放或暂停，左右键逐帧，拖动时间轴定位，点击“最小净空”跳到最容易擦碰的时刻。菜单可在成功与失败示例间切换。

- **左侧**按模拟机位、姿态、转速重画飞行器和航迹，墙面以斜视图展示。机身图案只用于显示。
- **右上**沿飞行方向看开口。金色轮廓是旋转碰撞盒投影。只有时间轴金色段才检测墙面接触，擦边记失败。净空单位为毫米，负值表示按该判据发生接触。
- **右下**为实际送入策略的相机图像，附仿真速度和姿态。相机越过灯带后会出现黑帧。默认展示已知分布下的两条折返支臂轨迹。场景 3 穿过墙面，最小净空 +24.8 mm。场景 20 发生接触，最小净空 −5.9 mm。
- 回放保留所有重叠物理步，其余每 3 个物理步显示一帧。使用 `--stride 1` 展示全部 192 个物理步。`--gif` 另存首例的 `flight.gif`。每个场景还有独立的 NPZ，包含全部物理状态、32 张传感器图、墙厚重叠区间、各步投影余量和权重校验值。

```bash
./jepa play --split test --ids 0 1 2 3 --domain 1 --stride 1 --out outputs/strong
./jepa play --weights flight/results/pulse/bank-63.npz --ids 3 20 --out outputs/control
```

## 2. 看结果与复评

```bash
./jepa report
./jepa evaluate
```

`report` 在 CPU 上从[逐场记录](flight/results/pulse/paired.npz)重算成功标志、分族结果和配对区间，三轮统计分别写入 `outputs/pulse-summary.json`、`outputs/narrow-summary.json` 和 `outputs/consensus-summary.json`。`evaluate` 用已发布的 field-63 实际重飞三个分布、两档扰动，结果在 `outputs/pulse/replay/`。单个种子与下表五种子汇总的分母不同。

| 新轮廓测试 | 常规扰动 0.25 | 强扰动 1.0 |
|---|---:|---:|
| field · 配对边缘 + JEPA | 97.39%（9973） | 87.81%（8992） |
| bank · 配对边缘 | 97.10%（9943） | 88.01%（9012） |
| transit · 四步预测 | 96.19%（9850） | 87.44%（8954） |
| guidance · 近墙控制 | 96.30%（9861） | 87.53%（8963） |
| jepa · 一步预测 | 96.74%（9906） | 87.74%（8985） |
| bc · 闭环优化 | 96.56%（9888） | 87.96%（9007） |
| initial · 上轮初值 body-bc | 95.49%（9778） | 85.41%（8746） |
| WM+CEM · 世界模型搜索 | 49.88%（5108） | 13.81%（1414） |
| 混合示教 BC | 31.43%（3218） | 6.43%（658） |

每格为 5 个训练种子 × 2,048 个配对场景。扰动影响风、力矩增益与推力效率。新测试集的对向凹口、分叉、斜钩和阶梯四族各 512 例。每个方法的初态、随机数和判定口径相同，五个种子的结果分别记录。选择依据只来自先导集，详见[冻结记录](flight/results/pulse/freeze.json)。

**转移辅助项的增量**　field 相对同初值、同视觉输入的 bank，常规和强扰动下的成功率差分别为 +0.29 [0.06, 0.53]、-0.20 [-0.54, 0.14] 个百分点。95% 区间用相同初态配对重采样 4,096 次计算，固定五个训练种子。常规档有小幅正增益，强扰动档的区间跨零。主体提升来自可微闭环训练和视觉几何特征。

**已知分布上的变化**　上一轮四族支臂轮廓上，body-bc 到 field 的成功次数从 7,547 / 5,942 提升至 9,298 / 7,992。凸孔开发集则从 10,238 / 10,114 变为 10,235 / 10,030。每对数字均按常规、强扰动排列，分母各 10,240。分布变化时应查看[完整结果](gap_jepa/pulse_summary.json)。

**读表注意**　混合示教 BC 只拟合示范。WM+CEM 是[本仓库重建的视觉世界模型和搜索对照](flight/SHAPES.md)。闭环 BC 继承了完整的物理穿越优化，只关闭对应辅助目标。比较同预算控制器时应看配对组。不同批次的孔洞难度差别很大，前轮已看过的样本在本轮列为开发集。实验只覆盖合成 LED 开口、当前动力学及选定初态，尚无实机验证。

```bash
# 同一批新场景，重飞一对完整的五种子策略
GPU=0 ./jepa evaluate --methods field bank --seeds 61 62 63 64 65 --splits test
```

**CPU 复核**　JAX 0.12.0.1 和 NumPy 2.5.5 下对 field-63 重飞全部 12,288 场，12,287 场的成功标记与 GPU 记录相同。新轮廓强扰动场景 1900 的投影净空从 −0.131 mm 变为 +0.426 mm，该档 CPU 通过 1,820 场，GPU 为 1,819 场。上表保留原始 GPU 统计。

### 更窄的开口

第二轮把中央矩形高度改为 90–138 mm，另留出双拱、弯鳍、切口和弯钩四类开口。每类 512 个新初态。窄缝 JEPA 与闭环 BC 都从相同种子的 bank 出发，额外训练 550 次更新。每格仍为 10,240 次闭环飞行。详见[窄缝实验](gap_jepa/NARROW.md)与[权重及逐场记录](flight/results/narrow24/)。

| 新窄缝测试 | 常规扰动 0.25 | 强扰动 1.0 |
|---|---:|---:|
| 窄缝 JEPA | 90.22%（9239） | 71.09%（7280） |
| 窄缝闭环 BC | 90.61%（9278） | 71.33%（7304） |
| 原 field | 85.02%（8706） | 67.80%（6943） |
| 原 bank | 85.03%（8707） | 67.49%（6911） |
| 混合示教 BC | 14.29%（1463） | 3.03%（310） |
| WM+CEM | 19.72%（2019） | 6.04%（618） |

窄缝 JEPA 相对同预算窄缝 BC 的成功率差在常规和强扰动下分别为 -0.38 [-0.78, 0.01]、-0.23 [-0.78, 0.31] 个百分点。

```bash
./jepa play --split narrow --ids 0 1 --weights flight/results/narrow24/jepa-63.npz --out outputs/slits
./jepa data
GPU=cpu ./gap_jepa/run narrow data
GPU=0 ./gap_jepa/run narrow fly --release --seeds 63 --methods jepa bc
```

### 74–104 mm 极窄开口与集成

第三轮使用[另一组 2,048 个开口](gap_jepa/limit_data.py)。五个窄缝策略读取相同的实时画面，分别更新记忆，飞机执行五个控制命令的均值。每个集成每档飞 2,048 场。

| 极窄测试 | 常规扰动 0.25 | 强扰动 1.0 |
|---|---:|---:|
| 窄缝 JEPA 五模型集成 | 91.94%（1883） | 71.39%（1462） |
| 窄缝闭环 BC 五模型集成 | 91.85%（1881） | 72.22%（1479） |

JEPA 集成相对五个单独模型的平均表现提升了 4.17 和 5.76 个百分点。与同样集成的闭环 BC 相比，差值分别为 +0.10 和 −0.83 个百分点，两档的 95% 区间均跨零。窄缝专项训练在上一轮支臂开口上有退步，通用回放仍选用单模型 field-63。完整对照见[逐场记录](flight/results/consensus/)与[配对统计](gap_jepa/consensus_summary.json)。

```bash
# 复用上一节生成的两轮数据
GPU=0 ./gap_jepa/run consensus fly
GPU=cpu ./gap_jepa/run consensus summary --root outputs/pulse/consensus --json outputs/consensus-replay.json
```

## 3. 训练

先执行 `./jepa setup` 构建带 CUDA 依赖的镜像，替换仅 CPU 的镜像。下列第一个训练命令只续训一组，以便先核验流程。训练、验证与复飞各自使用独立文件。

```bash
./jepa setup
./jepa data
GPU=0 ./jepa train
GPU=0 ./jepa play --weights outputs/pulse/field/field-63.npz --out outputs/my-flight
```

`./jepa train` 默认从已发布的 [body-bc-63](flight/results/body/body-bc-63.npz) 继续 880 次更新，训练集 32,768 个开口，先导集 2,048 个，批量 96。六组闭环续训对照按种子共享同一份初值。每 110 步检查一次先导表现，按穿越数、净空中位数依次选择。训练随机化风、推力、曝光和控制延迟。策略训练以可微动力学展开的穿越、姿态恢复和控制代价为基础，JEPA 组额外训练动作条件转移。

| 训练组合 | 控制组 | 主要差别 |
|---|---|---|
| `jepa` | `bc` | 同机身支撑图输入，增加一步转移与切向对齐 |
| `transit` | `guidance` | 都增加近墙几何控制代价，前者增加短程表征及四步动作条件预测 |
| `field` | `bank` | 都增加配对边缘的视觉特征，前者增加一步转移与切向对齐 |

六组使用相同的训练场景和更新次数。主方案及对应的闭环 BC 保留 61–65 全部种子，其他四组各保留种子 63，全部方法的逐场判定均已归档。若要重训所有组，在独立工作目录运行以下命令。可以按方法或种子拆分到多卡，每个进程负责不同的检查点。在各组训练完成后再冻结选择并重飞。若只传入部分参数，请同时明确方法和训练种子，例如 `./jepa train --methods field bank --seeds 63`。输出均留在 `outputs/`，已发布文件只读。

```bash
./jepa data
GPU=0 ./gap_jepa/run pulse train
GPU=cpu ./gap_jepa/run pulse freeze
GPU=0 ./gap_jepa/run pulse fly
GPU=cpu ./gap_jepa/run pulse_report --collect --root outputs/rebuilt --json outputs/rebuilt.json
```

## 4. 接入策略

```python
from gap_jepa.actor import load, step

policy = load("flight/results/pulse/field-63.npz")
state = None
for rgb, roll_pitch in sensor_stream:
    command, state = step(policy, rgb, roll_pitch, state)
    simulator.send(command)
```

`sensor_stream`、`simulator` 由应用提供。完整可执行示例见[回放程序](flight/viewer.py)。相机输入为 `float32[B, 60, 80, 3]`、范围 [0, 1]，姿态为弧度制 `[B, 2]`。每回合重置记忆为 `None`。输出依次为横滚目标、俯仰目标、偏航角速度、归一化油门。推理只需单个策略文件，`-predictor.npz` 用于训练分析。

计分在每个 150 Hz 物理步检查半轴 70 × 70 × 20 mm 的机身盒。姿态和油门按 25 Hz 更新，前四个子步仍执行上一拍命令。一次飞行 1.28 秒，要求确实经过门板、重叠时投影净空严格大于零、未触地、末帧 x 大于 0.25 m 且状态有限。模拟器提供的真实位姿用于训练代价、评测和回放，执行策略只读取机载传感器与递归状态。

## 5. 数据与复现

| 用途 | 入口 |
|---|---|
| 新实验、固定训练参数、场景和逐场统计 | [详细实验](gap_jepa/PULSE.md) · [配方](gap_jepa/pulse.py) · [训练轮廓](gap_jepa/pulse_data.py) · [保留轮廓](gap_jepa/pulse_holdout.py) · [策略与记录](flight/results/pulse/) |
| 上一轮初始化和历史对照 | [机身支撑](gap_jepa/BODY.md) · [局部观测](gap_jepa/SPATIAL.md) · [侧翼课程](gap_jepa/README.md) |
| 几何、传感器和动力学 | [凹形碰撞与搜索基线](flight/SHAPES.md) · [独立深凹测试](flight/SEALED2.md) · [物理参数](config/dynamics/first_principles/params.toml) |
| 重建早期示范和初值 | [轨迹数据与生成器](trajectory/README.md) · [参考损失与许可](flight/vendor/README.md) · [训练器](flight/train.py) |

从发布的策略开始续训或复评只需 JAX 镜像。需要从示范重建闭环训练初值时，另建 PyTorch 镜像，按下列步骤获取两个初始化组。接下来按侧翼课程、局部观测、机身支撑和本轮训练的顺序运行。早期窄缝和跨任务的完整对照归档在[历史提交 9756c2e](https://github.com/superboySB/crazyflow/tree/9756c2effa0f69415e99a79333ec5e79b4630500)。

```bash
docker build -f flight/torch.Dockerfile -t cf-flight:torch flight
export GPU=0
./flight/reproduce collect
for arm in bc hybrid; do
  if [[ $arm == bc ]]; then mask=--no-history; name=gc-rgb-nohist-long; else mask=--no-prev; name=gc-rgb-action-long; fi
  ./flight/run train --train outputs/gc-rgb-train/teacher.npz --probe outputs/gc-rgb-pilot/teacher.npz \
    --pixels "$mask" --weight .003 --steps 3200 --seeds 61 62 63 64 65 \
    --arms "$arm" --out "outputs/$name"
done
./jepa test
```

运行回归测试使用 CPU。不同硬件、JAX 版本和浮点舍入可能改变个别擦边场景，批次和仿真随机键应与基准一致。命令行入口通过 Docker 执行，默认镜像为 `crazyflow:dani-jepa`，已有兼容镜像可用 `GAP_IMAGE` 指定。
