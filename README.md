# Crazyflow 钻缝 · 单目 RGB、roll 和 pitch

在暗室里穿过发光矩形窄缝。机体碰撞盒 **140 × 140 × 40 mm**，净口 **263.53 × 55 mm**，居中且对齐时上下各余 **7.5 mm**。策略只接收机载 RGB 和 roll、pitch。训练、回放与测试使用同一套 Crazyflow cf21B_500 动力学。以下结果均为仿真。

**推荐优先试姿态 + 总推力。** 在四组新场景种子、每个区间 4096 场的配对复测中，±65° 均匀抽样时，基础姿态策略通过 **3720/4096（90.82%）**，基础角速度策略通过 **3678/4096（89.79%）**。限定在 60–65° 时，补训后的姿态策略为 **75.73%**，角速度为 **73.22%**。两种控制都能完成大倾角机动，现有结果不支持角速度普遍更准。

| 要做的事 | 选择的权重 | 说明 |
|---|---|---|
| 复现 ±65° 的基础姿态成绩 | [comparison.npz](assets/comparison.npz) | 原生 MuJoCo RGB，90.82% |
| 重点测试 60° 以上的门 | [refined-attitude.npz](assets/refined-attitude.npz) | 65–70° 从 56.91% 提高到 63.06% |
| 需要直接输出机体系角速度 | [policy.npz](assets/policy.npz) 或 [refined-rate.npz](assets/refined-rate.npz) | 65–70° 补训后从 57.37% 提高到 62.18% |

为了复现原有命令，省略 `--checkpoint` 仍加载基础角速度模型 `assets/policy.npz`。推荐的姿态模型请显式指定。**只测 60° 以上时，两种控制均未达到 90%。**

[配置](#配置) · [推理](#推理) · [GUI](#gui) · [训练](#训练) · [评测](#评测) · [控制方式对比](#控制方式对比) · [参数辨识](#参数辨识) · [云端同步](#云端同步)

![三个连续种子的 MuJoCo 外视与同步机载 RGB](assets/media/demo.gif)

[同步回放](assets/media/demo.mp4) · [仅机载 RGB](assets/media/demo-rgb.mp4) · [主权重](assets/policy.npz) · [大倾角训练和分段结果](docs/steep.md) · [控制和算法对照](docs/experiments.md) · [cf21B_500 参数辨识教程](docs/identification.md)

左侧为带辅助线的外视，右侧为本次决策实际使用的机载图像。机载画面没有地面、辅助线或状态叠加。越过门框后画面会变黑。为了展示两个方向，从连续种子中挑选了 32、33、34。门倾角依次为 +62.87°、+63.48°、−62.50°，最小净空为 1.31、3.55、1.07 mm。演示半速播放，三次均为角速度控制，成功率见下方批量验收。

## 配置

在 Linux 上使用 Git、Bash 和 Docker。CPU 可以运行已有模型、MuJoCo 相机、GUI 和测试。单卡训练另需宿主机已有的 NVIDIA 驱动和 NVIDIA Container Toolkit。Python、JAX、MuJoCo 和其他运行依赖均在容器中。以下命令在仓库根目录执行。

### 取得代码并构建

```bash
git clone --branch dani-zuanfeng --single-branch https://github.com/superboySB/crazyflow.git
cd crazyflow
./gap build
./gap python -c 'import jax, mujoco; print(jax.__version__, mujoco.__version__, jax.devices())'
sha256sum assets/policy.npz assets/comparison.npz
```

镜像为 `crazyflow:dani-zuanfeng`，固定 Python 3.12、JAX 0.12.0.1 和 MuJoCo 4.0.0，详见 [Dockerfile](docker/crazyflow.Dockerfile)、[CPU 依赖](requirements-cpu.lock) 和 [CUDA 12 依赖](requirements-gpu.lock)。默认 CPU 和 OSMesa。脚本将工程只读挂载到 `/work`，容器内的 `/work/outputs` 对应本地可写的 `outputs/`。**每次训练或评测请选一个新输出目录**，复跑时改名即可。

| 基础发布权重 | SHA-256 |
|---|---|
| [角速度](assets/policy.npz) | `efacea74ff3b136fcd222062c59fe63c0ee761bdda9f6f88134765a8e3166803` |
| [姿态](assets/comparison.npz) | `9703982a669664c78f0e44ca8bd1d3b99510fabe2826fadcc63d1c803899d093` |

### 单卡检查

```bash
GPU=0 ./gap python -c 'import jax; print(jax.devices()); assert len(jax.devices()) == 1 and jax.default_backend() == "gpu"'
```

`GPU` 指宿主机上的卡号。容器只能看到这一张卡，所以腾讯上指定 `GPU=7` 后仍会看到 `CudaDevice(id=0)`。完整训练和参数辨识需要本地 Git 历史。浅克隆缺少祖先提交时先运行 `git fetch --unshallow`。直接运行发布模型无需提取祖先权重。

## 推理

先运行两组各 32 场的闭环检查。MuJoCo 每 40 ms 生成一帧 640 × 480 的原始 RGB，独立 NumPy 策略产生动作，Crazyflow 推进 6 个物理步。

```bash
for model in policy comparison; do
  ./gap evaluate --camera mujoco --actor numpy --checkpoint "assets/$model.npz" \
    --episodes 32 --batch 16 --seed 123 --min-roll 60 --max-roll 65
done
```

在本次构建中，两条命令依次报告 `rate-multi` 通过 20/32、`attitude-multi` 通过 24/32。这是小样本流程检查，推荐选择依据见[控制方式对比](#控制方式对比)。

策略每 40 ms 接收一张 `uint8[480,640,3]` RGB 图和弧度制 roll、pitch。它自行维护上一条指令和 96 维 GRU 记忆。没有深度、VIO、位置、线速度、偏航角、角速度、门姿、时间索引或参考轨迹输入。角速度内环使用陀螺仪反馈。

姿态和角速度策略分别训练。每次重置后用首帧发光矩形的二阶图像矩和当前 roll、pitch [估计开口倾角](zuanfeng/deploy.py)，选定一个 GRU，整段飞行保持不变。首帧过暗或置信度过低时使用小角度模型。部署端每步只执行选中的 GRU，JAX 批量评估对各网络做矩阵运算后逐环境选取相应输出。分段边界和消融见[大倾角实验](docs/steep.md)。

| 权重 | `policy.control` | 头两个动作 | 后两个动作 |
|---|---|---|---|
| [角速度](assets/policy.npz) | `rate-multi` | 机体系 p、q，各 ±6 或 ±10 rad/s | 机体系 r（±120°/s，单位 rad/s）及归一化总推力（0–1） |
| [姿态](assets/comparison.npz) | `attitude-multi` | roll、pitch 目标角，各 ±50° 或 ±80°，单位 rad | 同上 |

用 `policy.rate` 判断动作单位。以下示例的 `frame` 是一帧 RGB，两个角度以弧度计。每次开始新飞行时调用 `reset()`。只复制 [deploy.py](zuanfeng/deploy.py) 和 NPZ 到已有 NumPy 的独立环境时，改用 `from deploy import RGBPolicy` 即可。

```python
from zuanfeng.deploy import RGBPolicy

policy = RGBPolicy("assets/policy.npz")
policy.reset()
# 每次收到相机帧和对应的姿态角
command = policy.predict(frame, roll, pitch)
```

### 用原始录像复算动作

```bash
./gap play --seed 32 --episodes 3 --min-roll 60 --max-roll 65 \
  --speed 0.5 --fps 25 --record outputs/demo.mp4
./gap python -m zuanfeng.predict --checkpoint assets/policy.npz \
  --input outputs/demo-rgb.npz --check --output outputs/actions.npz
```

这组录制得到 3 条轨迹、96 次决策。复算时仅使用 `rgb` 和 `roll_pitch`，按 `decision=0` 重置记忆。`--check` 在推理完成后比对同类型录像的动作。此次 p、q、r 和推力的最大绝对差依次为 9.23×10⁻⁵、4.21×10⁻⁵、1.97×10⁻⁶ 和 8.58×10⁻⁶。换权重时应重新闭环评估，离线录像无法反映新动作改变后的视野。

## GUI

无需显示器即可生成 `outputs/gap.png`。交互窗口需要 X11 或 XWayland，`./gap` 转发当前显示会话。

```bash
./gap play --headless --seed 32 --min-roll 60 --max-roll 65
./gap play --seed 32 --min-roll 60 --max-roll 65
./gap play --checkpoint assets/comparison.npz --seed 33 --min-roll 60 --max-roll 65
./gap play --checkpoint assets/refined-attitude.npz --seed 33 --min-roll 60 --max-roll 65
./gap play --seed 32 --height 0.055 --roll 64 --offset 0.06 -0.04 --camera gate
```

| 操作 | 功能 |
|---|---|
| R、N | 切换到下一个随机种子、切换自动换场 |
| A / D、W / S | 门滚转减 / 加 5°，净高加 / 减 1 mm |
| I / K、J / L | 起点上 / 下、左 / 右移动 5 cm |
| 空格、← / →、G、退格 | 暂停、逐物理步、跳至穿越位置、重播 |
| C、F、T、B | 循环视角、跟随视角、切换轨迹、切换碰撞盒 |
| 左拖、右拖、滚轮、拖时间线 | 旋转、平移、缩放、定位回放 |
| − / =、Esc | 减速 / 加速、退出 |

改动场景会重新计算闭环轨迹。发生碰撞时回放停在首次接触处。录制同时写出 `demo.mp4`、`demo.gif`、`demo-rgb.mp4` 和 `demo-rgb.npz`。两个视频共享帧时钟与结束停留。NPZ 包含每次决策的无损 RGB、机体 roll/pitch、动作、种子、时间戳和视频帧映射，适合复查推理。MP4 有损编码会改变细小亮线，复算动作请用 NPZ。

## 训练

### 先做 100 轮短训

发布包包含四个分段 GRU。先拆出第 0 个单模型，确认梯度、日志和保存流程。短训只检查流程。

```bash
./gap python -m zuanfeng.bundle --extract assets/policy.npz --index 0 --output outputs/low.npz
GPU=0 ./gap train --init outputs/low.npz --stage speed5 --max-roll 35 \
  --batch 512 --lr .000012 --steps 100 --interval 25 --output outputs/short
./gap evaluate --checkpoint outputs/short/best.npz --episodes 32 --batch 16 --seed 123
```

### 复训两套完整策略

```bash
GPU=0 ./gap steep rate outputs/rate
GPU=0 ./gap steep attitude outputs/attitude
```

两条命令可以单独执行。每条使用一张 GPU。首次运行从祖先 `82a54e2` 提取原 ±30° 姿态模型到 `outputs/attitude.npz` 并校验 SHA-256。角速度路线先用旧姿态策略产生的内环角速度目标做监督转换。两条路线都经过五个基础阶段、分段补训和打包，输出分别为 `outputs/rate/policy.npz`、`outputs/attitude/policy.npz`。

| 流程 | 训练范围和输出 | 复现依据 |
|---|---|---|
| 五阶段基础训练 | 由 ±40° 逐段扩展到 ±50°，输出 `base/05/best.npz` | [基础脚本](scripts/curriculum.sh)、[参数](config/training.toml) |
| 分段补训 | 角速度和姿态分别训练，首帧按 35°、50°、59° 切分 | [专项脚本](scripts/steep.sh)、[实际训练参数和最佳轮次](docs/stages.csv) |
| 打包与验证 | 每段使用验证集选出的 `best.npz`，打包为一份模型 | [打包代码](zuanfeng/bundle.py)、[实验记录](docs/steep.md) |

已有对应基础模型时可直接指定第三个参数，例如 `GPU=0 ./gap steep rate outputs/rate-next outputs/rate/base/05/best.npz`。不同 GPU 型号和规约顺序会影响训练轨迹。核对下表请使用固定权重，自己训练的权重应单独验收。

```bash
# 直接使用复训输出，比较两种控制
for mode in rate attitude; do
  ./gap evaluate --camera mujoco --checkpoint "outputs/$mode/policy.npz" \
    --episodes 1024 --batch 32 --seed 9187301 --min-roll 60 --max-roll 65 \
    --output "outputs/eval-$mode"
done
./gap play --checkpoint outputs/rate/policy.npz --seed 32 --min-roll 60 --max-roll 65
```

### 训练曲线

```bash
./gap tensorboard
# 在另一终端查看自己的训练
TB_PORT=6007 ./gap tensorboard --logdir outputs/rate
```

![两种控制模式基础五阶段的验证曲线](assets/media/validation.png)

图中是前五阶段的验证结果。[TensorBoard 事件](assets/tensorboard/)还保留了专项训练的验证点。打开 `http://127.0.0.1:6006` 查看 `validation/success`（55 mm）、`validation/limit`（50 mm）、`validation/reference`（67.69 mm）、`validation/gust`（1.5 倍扰动）。每段目录有 `config.json`、`curve.jsonl`、`best.json`、`best.npz` 和 `last.npz`。分段日程与优化参数分别见[基础训练脚本](scripts/curriculum.sh)、[大角度脚本](scripts/steep.sh)和[训练配置](config/training.toml)。不同 GPU 和规约顺序可能导致训练轨迹分化，复核成功率请使用固定权重。

保留旧的九阶段训练入口 `GPU=0 ./gap train --recipe --output outputs/legacy`。它从 `dcaa066` 的宽缝 RGB 学生开始，依次训练 adapt、clearance、alignment、refine、speed1–5，生成旧式 ±30° 姿态策略。旧配方的结果和并行数消融可用 `git show 82a54e2:README.md` 查看。

### 复现 60–71° 补训

只更新两套策略中第 3 号 GRU，其他三个 GRU 和首帧分段条件完全一致。分别在腾讯 7 号卡和本地 RTX 4070 Ti SUPER 上训练角速度和姿态，每个进程只用单卡。两次实验都使用 512 个环境、4200 轮、种子 1207、相同损失和数据分布。每套新增 68,812,800 次仿真决策。验证集均选中第 4100 轮。使用 [refine.sh](scripts/refine.sh) 可从仓库基础发布权重独立复现。

```bash
GPU=0 scripts/refine.sh rate outputs/refit-rate
GPU=0 scripts/refine.sh attitude outputs/refit-attitude
./gap play --checkpoint outputs/refit-attitude/policy.npz --seed 33 --min-roll 60 --max-roll 65
```

无需重训即可加载下列完整策略包。用 `--checkpoint` 指定相应文件即可切换推理、GUI 或评测模型。

| 补训权重 | SHA-256 |
|---|---|
| [角速度](assets/refined-rate.npz) | `e5c6263dac1d5e894c52405050f3ccee79221a5c3ce0e69cc0443b00b8da1462` |
| [姿态](assets/refined-attitude.npz) | `4507212b58e86fc039dcd096c44c531d4817364804cce31f0b375402866ba501` |

## 评测

统一使用 55 mm 净高、默认扰动强度 1、机身水平且初始航向对准门面。开口绕前向轴旋转，`--min-roll` 和 `--max-roll` 指定门倾角绝对值，左右倾斜等概率。±65° 包含从水平到 65° 的样本，60–65° 只包含最小倾角为 60° 的样本。飞行时间 1.28 s，起点在门前 1.5 ± 0.15 m，已有 2 ± 0.2 m/s 前速。每个 150 Hz 子步检查完整旋转碰撞盒。必须穿过门、全程无碰撞或触地、状态有限且终点越过门面 0.25 m。所有失败都计入分母。详见[几何、动力学、域随机化与传感器](docs/task.md)。

### 单项检查和整组验收

```bash
# 对应下方单种子表中的角速度 60–65° 行
./gap evaluate --camera mujoco --actor jax --checkpoint assets/policy.npz \
  --episodes 1024 --batch 32 --seed 9187301 --min-roll 60 --max-roll 65 \
  --output outputs/check-60-65

# 基础发布权重的完整 32 项验收
GPU=0 scripts/accept.sh outputs/acceptance

# 基础发布权重的四种子配对复测
scripts/accept.sh outputs/repeats repeat

# 补训权重的四种子配对复测
RATE_CHECKPOINT=assets/refined-rate.npz ATTITUDE_CHECKPOINT=assets/refined-attitude.npz \
  scripts/accept.sh outputs/refined-repeats repeat

# 使用自己复训的两套模型，分别替换两个路径
RATE_CHECKPOINT=outputs/rate/policy.npz ATTITUDE_CHECKPOINT=outputs/attitude/policy.npz \
  scripts/accept.sh outputs/my-repeats repeat
```

[验收脚本](scripts/accept.sh)默认串行运行 CPU 相机。完整验收中的两项可微相机测试使用 `GPU` 指定的设备。`repeat` 只使用 CPU。大机器可设置 `EVAL_JOBS=2` 至 `32`，每个并发任务分配 8 个逻辑 CPU，要求从 0 起连续可用。腾讯 256 线程主机可运行 `EVAL_JOBS=24 scripts/accept.sh outputs/parallel repeat`。

每次评估保存 `metrics.json` 和 `episodes.npz`，前者含模型哈希和汇总，后者含逐场结果。检查 `control`、`sha256`、`episodes`、`success` 和 `rate`。同一组对照必须使用相同种子和 batch。可在已有复测结果上单独运行 `./gap python -m zuanfeng.paired outputs/repeats`，校验分组、权重哈希和逐场倾角，并重新生成 `paired.csv`。

## 控制方式对比

在四个新的场景种子（30117、30119、30121、30123）上复测，每个区间、每种策略各 4096 场，每个种子 1024 场。两个版本共享每一场的门、起点、速度和扰动。基础版就是上方快速检查的两套权重。

| 门倾角绝对值 | 角速度基础版 | 姿态基础版 | 角速度补训后 | 姿态补训后 | 补训后角速度减姿态 | 补训后配对 p 值 |
|---|---:|---:|---:|---:|---:|---:|
| 0–60° | 90.92% | 92.04% | 90.82% | 91.97% | -1.15 个百分点 | 0.002966 |
| 0–65° | 89.79% | 90.82% | 89.97% | 90.53% | -0.56 个百分点 | 0.1698 |
| 60–65° | 73.56% | 75.68% | 73.22% | 75.73% | -2.51 个百分点 | 3.235e-05 |
| 65–70° | 57.37% | 56.91% | 62.18% | 63.06% | -0.88 个百分点 | 0.1717 |

[基础版逐种子结果](docs/paired.csv)和[补训后逐种子结果](docs/paired-refined.csv)给出各模型的通过次数、两种控制各自独有的成功次数、模型哈希和 95% Wilson 区间。[补训前后对比](docs/refit-gains.csv)在同一动作空间中逐场比较两版策略。

只比较两套最终闭环策略。两条路线的历史训练预算和初值有差异，新增补训才使用相同预算。四个种子改变评测场景，没有重新随机初始化并训练四次。多个区间共用初始状态和扰动，统计时只在同一区间内合并。表中为双侧精确 McNemar 检验的原始 p 值，未校正多重比较。结论限于本任务及这些权重，不能推断一个动作空间普遍更优。

60–65° 补训后，354 场仅姿态通过，251 场仅角速度通过，差 2.51 个百分点。65–70° 的补训收益更大，但两种补训模型之间只差 0.88 个百分点，证据不足以认定谁更好。若主要飞行范围是 ±65°，基础姿态模型的点估计略高于补训版。补训的主要收益在 65–70°，没有全面替代基础模型。

### 基础发布权重的单组结果

以下两表对应 `scripts/accept.sh outputs/acceptance` 的种子 9187301。原生相机使用 batch 32，快速 JAX 相机使用 batch 512。该组没有并入四种子表。

![两套控制在完整角度范围及分段上的成功率和 95% Wilson 区间](assets/media/acceptance.png)

| 门倾角绝对值 | 角速度 + 推力 | 姿态 + 推力 | 仅角速度通过 | 仅姿态通过 |
|---|---:|---:|---:|---:|
| 0–30° | 983/1024（96.00%） | 996/1024（97.27%） | 4 | 17 |
| 0–50° | 955/1024（93.26%） | 954/1024（93.16%） | 28 | 27 |
| 0–60° | 943/1024（92.09%） | 934/1024（91.21%） | 33 | 24 |
| 0–65° | 923/1024（90.14%） | 927/1024（90.53%） | 31 | 35 |
| 0–70° | 904/1024（88.28%） | 902/1024（88.09%） | 35 | 33 |
| 30–40° | 924/1024（90.23%） | 946/1024（92.38%） | 22 | 44 |
| 40–50° | 896/1024（87.50%） | 890/1024（86.91%） | 46 | 40 |
| 50–60° | 837/1024（81.74%） | 824/1024（80.47%） | 65 | 52 |
| 60–65° | 772/1024（75.39%） | 767/1024（74.90%） | 73 | 68 |
| 65–70° | 609/1024（59.47%） | 594/1024（58.01%） | 105 | 90 |

同一行两份固定权重使用完全相同的场景。最后两列是只有其中一份权重通过的回合数。下表使用相同的 ±60° 抽样范围。

| 评测 | 追加参数 | 角速度 + 推力 | 姿态 + 推力 |
|---|---|---:|---:|
| MuJoCo，独立 NumPy 策略 | `--actor numpy` | 942/1024（91.99%） | 934/1024（91.21%） |
| 全程遮挡 RGB | `--blind` | 0/512（0.00%） | 0/512（0.00%） |
| 门高 50 mm | `--height .05` | 361/512（70.51%） | 365/512（71.29%） |
| 扰动提高 50% | `--domain 1.5` | 326/512（63.67%） | 318/512（62.11%） |
| 初始朝向误差 ±5° | `--heading-jitter 5` | 340/512（66.41%） | 352/512（68.75%） |
| 可微相机，JAX 策略 | `--camera jax` | 15011/16384（91.62%） | 15099/16384（92.16%） |

[完整验收汇总](docs/acceptance.csv)包含两份权重的哈希、碰撞、净空和过门误差。独立 NumPy 推理和 JAX 推理的运算顺序不同，闭环结果会有小幅差别。应把可微相机结果与全分辨率验收分开看。

60–65° 的角速度验收中有 223 场短轴出界。105 场的机心偏移和姿态误差单独看都在容许范围内，叠加后发生碰撞。更多分析见[长短轴碰撞分类](docs/steep.md#失败时碰到哪条边)。

指令范围会影响穿越。冻结早期的大倾角策略，将 p、q 目标从 ±10 rad/s 截回 ±6 rad/s，60–65° 从 352/512 降至 214/512。姿态目标从 ±80° 截回 ±50°，同一段从 340/512 降至 14/512。两个模型都利用了扩大的指令范围，截断试验不能预测小限幅从头训练的上限。详见[成对限幅实验](docs/steep.md)。

这些是静止门暗室仿真结果。尚未验证自然光、多目标、镜头畸变、实机噪声或实飞。任务不含起飞、主动找门和刹停。

## 为什么使用 BPTT

用相同的约 5243 万次仿真决策从头训练角速度 RGB 策略，±40° 范围内 BPTT 通过 86/512，PPO 教师蒸馏通过 25/512，SuperTrack 通过 16/512，非对称 PPO 通过 1/512，SuperMimic 通过 0/512。换用同一份历史策略转换初值，初值通过 241/512，等预算微调后的 BPTT、PPO、SuperMimic、SuperTrack 分别通过 442、220、150、46 次。主权重从旧姿态模型继续训练，额外利用历史训练预算。

[方法对照](docs/experiments.md)提供非对称 PPO、两阶段 PPO 与蒸馏、SuperMimic、SuperTrack 及 BPTT 的运行命令和结果。腾讯 7 号卡上，相同 85,196,800 次决策下，4096 个环境用时 134.5 s，1024 个环境用时 180.1 s。增加环境数缩短了总时间，但在相同采样预算下减少了优化次数，未提升本次大倾角成绩。完整流程主要用 512 或 1024 个环境。[方法依据](docs/task.md)说明高飞团队、UZH、Crazyflow research 分支和轨迹合成工作的作用。

## 参数辨识

```bash
./gap identify check
./gap identify init
```

在本地完整克隆中执行。前者运行回归测试和合成日志的拟合与验证，后者在 `outputs/measurements/` 生成测量模板，保留已有数据。[辨识教程](docs/identification.md)给出质量和惯量、质心 IMU、机械 RPM、旋翼升降速、推力及反扭矩曲线的测量和检查方法，以及如何只在容器中临时换表。本次没有新的实机数据，沿用原机体和动力参数。

## 云端同步

下文的 `scripts/cloud.sh push` 用 rsync 传输工作文件，不执行 Git 推送。云端同步使用已配置的 SSH 别名、两端的 rsync 和 Docker。默认目录是远端 `~/projects/dani-zuanfeng-rate`，可用 `GAP_SERVER`、`GAP_DIR` 修改。脚本同步代码、配置、模型、演示、测试与初始化权重，不传 Git 凭据或本地实验目录。拉取结果保存到本地 `outputs/zuanfeng/`。

```bash
scripts/cloud.sh push
ssh tencent-231 'cd projects/dani-zuanfeng-rate && ./gap build'
ssh tencent-231 'cd projects/dani-zuanfeng-rate && GPU=7 ./gap steep rate outputs/myrun'
ssh tencent-231 'cd projects/dani-zuanfeng-rate && ./gap evaluate --checkpoint outputs/myrun/policy.npz --camera mujoco --episodes 1024 --batch 32 --seed 9187301 --min-roll 60 --max-roll 65 --output outputs/test-myrun'
scripts/cloud.sh pull
./gap play --checkpoint outputs/zuanfeng/myrun/policy.npz --seed 32 --min-roll 60 --max-roll 65
```

若云端不能访问镜像源，且已有带相同 JAX、MuJoCo 和其他锁定依赖的运行镜像，可在云端目录内执行 `GAP_BASE=crazyflow:dani-zuanfeng scripts/offline.sh` 离线重建。全新服务器可在本地构建后用以下命令同步镜像。

```bash
docker save crazyflow:dani-zuanfeng | ssh tencent-231 docker load
```

## 测试

在容器内运行单元测试和带虚拟显示器的完整测试。后者包含真实 MuJoCo 相机、窗口交互、双路录像和独立 NumPy 控制器。

```bash
./gap test -q
./gap env MUJOCO_GL=glfw xvfb-run -a python -m pytest -p no:cacheprovider -q -m 'render or not render'
```

Crazyflow 核心沿用 [MIT 许可证](LICENSE)。
