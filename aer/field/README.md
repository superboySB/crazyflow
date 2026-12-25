# 从示教训练到闭环复飞

[实验结果与视频](../../README.md) · [Docker、数据下载及特征准备](SETUP.md) · [发布文件](release/) · [旧版颜色门](../DOORS.md)

本手册使用 [固定版 scale-nav](https://github.com/superboySB/crazyflow/tree/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886) 的数据与仿真代码。它提供课程筛选、冻结视觉塔、航点学习、四向 ToF 控制器和 Crazyflow 相机。当前分支提供 Tiny 模型、受阻任务、配对飞行、校准、选模、复盘和统计。下文命令从本仓库根目录执行。

| 目标 | 执行步骤 |
|---|---|
| 只看结果、视频、交互轨迹 | 直接打开 [离线页面](release/explorer.html)，无需外部依赖 |
| 使用已发布的 12 份权重复飞 | 完成安装手册第 1–4、6 节，执行下面的环境块，跳到第 3 节 |
| 用原始示教重新训练 | 完成安装手册全部数据处理步骤，执行第 1–4 节 |
| 检验停车阈值、重新生成四部影片 | 完成复飞后执行第 5、6 节 |

每个终端都要先导出安装时使用的 `NAV_ROOT`、`NAV_COMPANION`，自定义的镜像名或 `NAV_RUNS` 也要保持相同。以下为默认位置。所有 Docker 程序通过 [run.sh](run.sh) 启动，设备参数只接受 `cpu`、`6`、`7`。变量 `OUT`、`RELEASE`、`CODE` 是容器内路径。

```bash
export LAB=/diff/dzp_is_sb/aer-field-lab
export NAV_ROOT="$LAB/nav" NAV_COMPANION="$LAB/scale-nav-39ca5980"
cd "$LAB/aer-jepa"
field=(bash aer/field/run.sh)
CODE=/nav/aer-src/aer/field
OUT=/nav/runs/field
RELEASE="$CODE/release"
WEIGHTS="$RELEASE"
CASES="$RELEASE/cases.json"
GEOMETRY="$RELEASE/difficulty.json"
CALIBRATION="$RELEASE/calibration.json"
```

## 1. 重建任务并排查泄漏

```bash
"${field[@]}" sim cpu python -m aer.field.cases
"${field[@]}" sim cpu python -m aer.field.difficulty
"${field[@]}" sim cpu python -m pytest -q -o addopts='' -p no:cacheprovider "$CODE/test_scores.py" "$CODE/test_telemetry.py"
for item in cases membership difficulty
do
  "${field[@]}" sim cpu cmp "$RELEASE/$item.json" "$OUT/$item.json"
done
```

[生成器](cases.py)逐条核对示教 ID、房间、分割和打包顺序。训练集有 2,460 条，验证集有 140 条，占原始模拟示教的 94.62% 和 5.38%。不使用互联网视频、ScaleNav 5B 伪标签或评测轨迹做导航监督。验证集完整保留 5,614 帧。仅训练侧执行以下筛选。

- 起终点直线距离 ≤ 4.5 m，路径 ≤ 5 m，累计绝对偏航 ≤ 120°。
- 示教终点初始位于水平视场。离终点超过 0.75 m 时，终点连续在水平视场外最多 4 帧。此条件仅检查投影角度。
- 留下 1,164 条，约占训练候选 47.32%，其中 399 条的最大侧向偏移至少 25 cm。共 41,665 帧，按连续四帧滑动得到 38,173 个窗口。按窗口抽样，长一些的轨迹提供更多样本。每个窗口随机选择 `goto` 或 `diverse` 写法，并以 50% 概率水平翻转，同步调整图像、方向词和运动标签。

[重采样清单](release/cases.json)使用场景和原始任务 ID 确定随机序列，每个合格任务最多保留一个起点。先剔除门类，再从标注点 2.7–5.2 m 范围内找候选。新起点离边界超过 0.42 m，与同房间原起点、既有绕障测试及先前已选起点至少相隔 0.40 m。要求直线有 0.65–2.50 m 落在自由空间外，最短可行路径不超过 5.6 m，最大侧向偏移在 0.35–1.35 m。实际中位数分别为 1.47、4.80、0.66 m。场景按 ID 去重，排除训练和验证房间。未按飞行输赢筛选。

[严格条件](difficulty.py)取起点至首次撞上导航网格边界的线段，算它到目标轮廓的最小距离。减去机器人包围圆半径（0.25 + 0.18 m）和 1.25 m 计分阈值。结果大于 1 mm 就能排除原直线上所有提前停车姿态。[63 条通过](release/difficulty.json)，另 3 条保留在 66 条总表内。

## 2. 重训并只看验证集选型

使用空的训练输出目录。已生成的 `camera.npy` 位于 `$OUT` 下。以下两轮循环串行即可，保持方法、种子、检查点目录和调度不变。若分两个终端并行，等两侧训练都结束再打包。

```bash
set -e
for spec in "reference 8 0.00035" "longer 12 0.00024"
do
  read -r name epochs rate <<< "$spec"
  "${field[@]}" torch 6 python scripts/train_consistent.py \
      --methods jepa --seeds 0 1 2 --output "/nav/runs/$name" --epochs "$epochs" --lr "$rate"
  "${field[@]}" torch 7 python scripts/train_consistent.py \
      --methods bc --seeds 0 1 2 --output "/nav/runs/$name" --epochs "$epochs" --lr "$rate"
done
"${field[@]}" torch cpu python -m aer.field.package waypoint
for method in tinyj tinyb
do
  "${field[@]}" torch 7 python -m aer.field.tiny train --method "$method"
done
"${field[@]}" torch cpu python -m aer.field.package tiny
"${field[@]}" torch 6 python -m aer.field.calibrate
```

每次训练用 192 个窗口一批，每轮 199 步。先给每份网络选出验证分最低的轮次，再对同一路线的两种方法、三个种子等权取均值，选一套共同训练配置。两条路线的评分单位不同。每个清单都列出候选分、选中轮次、参数量和 SHA-256。

| 共同配置 | 最大学习率 | Tiny 上一拍动作丢弃率 | [航点验证分，m](release/waypoint.json) | [Tiny 验证分](release/tiny.json) |
|---|---:|---:|---:|---:|
| reference · 8 轮 | 0.00035 | 10% | **0.83631** | **0.06937** |
| longer · 12 轮 | 0.00024 | 55% | 0.83989 | 0.11474 |

两条路线均选中 reference。候选同时改变了多个超参数，无法用这两行分离每个因素的贡献。

**航点模型**按全帧、首帧、近目标帧的位置误差分别加权 0.5、0.3、0.2。两种方法共享 [监督和跨视角几何项](https://github.com/superboySB/crazyflow/blob/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886/scripts/train_consistent.py)。JEPA 还有动作条件转移、切向对齐、逆向动作、时序一致性、进度与三步递推损失。BC 也会记录部分辅助诊断量，优化时只用监督和几何项。这个对比检验整套附加训练目标，不能从中估出单独一个损失的因果作用。

**[Tiny](tiny.py)** 按归一化三轴运动 MAE 加 0.15 倍平衡停车交叉熵评分。网络复用 [Aer Tiny](../model.py)，将遥测输入清零，上一拍动作留给读出头。原四维输出只使用前三维，训练动作的第四维补零。最后三帧给 STOP 正标签，正例权重 22。JEPA 使用 `delta` 模式，将同批错配动作作为对照，每个相邻帧对单独预测，不滚动生成未来图像。BC 仅训练动作与停车项。

查看随仓库提供的曲线，在宿主机打开 `http://127.0.0.1:6006`。检查 `train/loss` 和 `val/selection`，曲线横轴为更新步。重训后把 `$RELEASE` 改成 `$OUT/release`。

```bash
"${field[@]}" torch cpu tensorboard --logdir "$RELEASE/tensorboard" --host 127.0.0.1 --port 6006
```

## 3. 启动推理服务

使用发布权重时沿用环境块的默认变量。若要评测刚训练的模型，**在各终端**额外执行下面四行。不同实验使用独立的 `NAV_RUNS`，防止旧飞行记录被混入。

```bash
WEIGHTS="$OUT/release"
CASES="$OUT/cases.json"
GEOMETRY="$OUT/difficulty.json"
CALIBRATION="$OUT/calibration.json"
```

开三个终端，各运行下列一条命令并保持服务运行。等待 28610–28612、28620–28622 和 28630–28635 全部 ready。服务只监听回环地址。命令中的 `wp-0` 至 `wp-2` 由脚本自动寻找。

```bash
"${field[@]}" torch 6 python scripts/refocus_suite.py serve \
    --checkpoints "$WEIGHTS/jepa" --trials jepa=bearingfree --port 28610
```

```bash
"${field[@]}" torch 6 python scripts/refocus_suite.py serve \
    --checkpoints "$WEIGHTS/bc" --trials bc=bearingfree --port 28620
```

```bash
"${field[@]}" torch 7 python -m aer.field.tiny serve --root "$WEIGHTS/tiny" --port 28630
```

每 250 ms 从无人机当前位姿渲染 512 × 288 稳定 RGB。两条路线都做原图与镜像推理，恢复右向、顺时针符号后平均。策略读不到目标坐标、场景 ID、绝对位姿或导航网格。Tiny 服务用当前 RGB、已缓存文本和上次限幅后的命令。启动后每个 Tiny 端点的前三次推理还会比对普通前向和 CUDA 图，防止图捕获的权重存储失效。

航点组在起飞坐标系维护目标估计，采用模拟里程计、相邻两拍视觉和 [bearingfree 更新](https://github.com/superboySB/crazyflow/blob/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886/scale_nav/reacquire.py)。避让期间降低重定位增益，恢复朝向且连续两拍无修正后，方向快速修正，距离缓慢调整。受阻无进展时可转向更宽的一侧。两组航点策略都用同一份 [ToF 权重及训练方案](https://github.com/superboySB/crazyflow/blob/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886/docs/tof_forks.md)。该底座已有转移训练，表里的“航点 BC”只替换上层训练目标。

四个 8 × 8 传感器从与碰撞检测相同的平面自由空间投射，量的是中心运动净空。网格已经扣除了机器人半径。这种近似没有真实硬件的玻璃、反射、飞行高度和多路径误差。控制器将前移、右移和顺时针偏航增量分别裁剪到 ±0.18 m、±0.065 m、±0.26 rad。Crazyflow 以 100 Hz 更新状态控制，500 Hz 推演动力学并检查扫掠碰撞。

## 4. 复飞与计分

第四个终端先执行环境块。以下 Bash 函数会依次复飞两份清单。这里让单个仿真容器依次执行每个任务上的各个策略，以降低显存需求。若需并行，可对同一个面板添加 `--shards N --shard i`，分片按房间划分，等全部分片完成后汇总。本次航点使用原版 8 片、受阻 6 片，Tiny 用 8 和 5 片。各方法可分开跑入同一目录。程序检查服务绑定、模型摘要和清单，兼容的已完成记录可以续跑。

```bash
wp=(jepa0=28610 jepa1=28611 jepa2=28612 bc0=28620 bc1=28621 bc2=28622)
tiny=(tinyj0=28630 tinyj1=28631 tinyj2=28632 tinyb0=28633 tinyb1=28634 tinyb2=28635)
run_field_panel() {
  local suite=$1
  local target=$2
  shift 2
  local -a panel=(--standard)
  if [[ $suite == blocked ]]; then
    panel=(--cases "$CASES")
  fi
  "${field[@]}" sim 7 python -m aer.field.flights "${panel[@]}" --output "$target/$suite" "$@"
}
for suite in standard blocked
do
  run_field_panel "$suite" "$OUT" --policy "${wp[@]}" --direct "${tiny[@]}"
  "${field[@]}" sim cpu python -m aer.field.scores --root "$OUT/$suite" --out "$OUT/release/$suite.json"
done
"${field[@]}" sim cpu python -m aer.field.scores --root "$OUT/blocked" \
    --strict "$GEOMETRY" --out "$OUT/release/strict.json"
"${field[@]}" sim cpu python -m aer.field.matched
if [[ $GEOMETRY != "$OUT/difficulty.json" ]]; then
  "${field[@]}" sim cpu cp "$GEOMETRY" "$OUT/difficulty.json"
fi
"${field[@]}" sim 7 python -m aer.field.telemetry --root "$OUT"
"${field[@]}" sim cpu python -m aer.field.explorer --root "$OUT" --out "$OUT/release/explorer.html"
```

两次连续 STOP ≥ 0.5 才算主动停车，最多 100 拍、25 秒，首次碰撞立即终止。物体和附近任务以停车时机器人足迹与目标轮廓的最短距离 ≤ 1.25 m 判定，门口任务使用到标注点的网格距离 < 1.25 m，不要求面向目标。SPL 用成功标志乘以起点至标注点的最短路径长度，再除以该长度与实际飞行路径长度的较大值。语义距离和标注点距离有不同用途。

[评分器](scores.py)检查每条日志的起点、目标、模型、首帧摘要、终止时刻与成功条件。两套主实验同一起点的首帧哈希差异均为零。完整运行应分别有 1,884、792 份飞行记录。查看宿主机 `${NAV_RUNS:-$NAV_ROOT/runs}/field/release/explorer.html`。复跑的墙钟时间和图像数值可能因驱动、库版本和并发度不同而变化。

## 5. 额外检查 Tiny 停车阈值

沿用第 4 节函数和 Tiny 服务。使用发布权重时，`$CALIBRATION` 已给出与这六份模型绑定的阈值。重训时使用第 2 节 [calibrate.py](calibrate.py) 在验证示教画面上选出的结果。这个代理指标允许自身动作影响历史输入，下一帧仍取示教画面。它无法测出真实偏航或碰撞，因此单独重新飞两套任务。

```bash
for suite in standard blocked
do
  run_field_panel "$suite" "$OUT/calibrated" --direct "${tiny[@]}" --calibration "$CALIBRATION"
  "${field[@]}" sim cpu python -m aer.field.scores --root "$OUT/calibrated/$suite" \
      --calibration "$CALIBRATION" --out "$OUT/release/calibrated/$suite.json"
done
```

完成后可在三个推理终端按 Ctrl+C 关闭服务。下面生成录像只用第 4 节的主实验日志。

## 6. 重新生成录像

先运行第 4 节，得到原始飞行日志。只有制作离线 GUI 才需要提前运行 [telemetry.py](telemetry.py) 汇总所有飞行的仪表。视频只复算清单中的飞行。四份清单依次为[室内导航](interiors.json)、[绕障](detours.json)、[受阻起点](occlusions.json)和 [Tiny](direct.json)。

```bash
for film in interiors detours occlusions direct
do
  suite=blocked
  selection=(--cases "$CASES")
  model=()
  preview=()
  if [[ $film == interiors || $film == direct ]]; then
    suite=standard
    selection=(--standard)
  fi
  if [[ $film == direct ]]; then model=(--tiny); fi
  if [[ $film == interiors || $film == detours ]]; then
    preview=(--gif "$OUT/release/$film.gif")
  fi
  pair=(--playlist "$CODE/$film.json" --flights "$OUT/$suite" --work "$OUT/frames/$film")
  "${field[@]}" sim 6 python -m aer.field.movie render "${pair[@]}" "${selection[@]}" "${model[@]}"
  "${field[@]}" torch cpu python -m aer.field.movie encode "${pair[@]}" "${model[@]}" \
      --output "$OUT/release/$film.mp4" "${preview[@]}"
done
```

### 画面与时间

[回放程序](movie.py)用原始日志的每条 `issued_action3` 在 Crazyflow 复飞。它核对各次决策时的位姿、首次碰撞、行程、结束时间、目标距离和评分，编码时再校验两侧日志的 SHA-256。写完后重新解码，逐帧检查显示时间戳，并核对总时长。每侧从 928 × 522 的 3DGS 画面生成，合成 H.264、1920 × 1080、48 fps。视频保存在宿主机 `${NAV_RUNS:-$NAV_ROOT/runs}/field/release`。

- **1× 原速**。1 秒仿真对应 48 帧，常规帧选最近的 500 Hz 物理子步，采样误差最多 1 ms。接触前只选已完成的子步。碰撞终帧保留首次接触时刻，姿态在相邻四元数间球面插值。较早结束的一侧冻结，另一侧持续到自身结束。每组最后静止 1 秒，便于读数。两个 GIF 以原速每秒取 6 帧，预览各自第一组的开头，最长 8 秒。
- **相机**。默认 `--camera body`，初始光心和光轴由基准相机标定，随后随机体平移、横滚、俯仰和偏航。要查看评测所用的稳定相机方向，在 `render` 命令后加 `--camera stabilized`。两种模式只影响回放。策略决策时使用 512 × 288 稳定 RGB，无法读取下方地图或目标距离。
- **离线 GUI**。第 4 节的 [explorer.py](explorer.py) 把 2,676 次飞行的轨迹和仪表打包为单个 HTML。用支持 `DecompressionStream` 的浏览器打开，拖动时间轴、选中时间轴后按 ← / → 逐拍查看，或调至 ¼×，展开「指令、机体状态与电机明细」。页面对齐 4 Hz 决策时刻和终止时刻。观察两个决策之间的快速姿态变化请看 48 fps 影片。

### 怎么读双摇杆与状态

固定高度任务的模型每 250 ms 下发一次前移、右移和顺时针转角。Crazyflow 的 100 Hz 状态环生成姿态与总推力设定，500 Hz 动力学积分得到机体响应。[仪表](hud.py)用仿真重新计算的控制量和状态绘制，摇杆是对控制量的映射。读数以标注单位为准，超出量程只限制摇杆图形。

| 显示 | 物理含义 |
|---|---|
| 左杆横向 | 顺时针转角除以 0.25 s，向右为正，满量程 ±59.6°/s。机身实际角速度另见 p、q、r |
| 左杆纵向 | 总推力设定相对悬停值 0.425754 N 的偏差，向上增加，满量程 ±25%。定高控制自动补偿，策略没有升降动作 |
| 右杆 | Mellinger 控制器的横滚和俯仰设定，向右为右倾、向上为前倾，满量程 ±30° |
| 地平仪与姿态表 | 地平仪按 5 像素/度示意机身姿态，正俯仰为低头。表格逐项比较横滚、俯仰、绝对偏航角和总推力的设定与实际值。绝对偏航逆时针为正。实际推力由四桨转速和 CF21B 的推力曲线求和 |
| 运动状态 | XYZ 是 Crazyflow 世界系位置和速度，Z 相对场景地面。p、q、r 为机体系角速度，M1–M4 为各桨 RPM |
| 导航 | 速度为三维速率，已飞为水平路程，距目标采用任务评分口径。航点为机体前方、右方的米数，ToF 是前、右、后、左四个方向各自的最小距离。Tiny 直接输出动作，无航点和 ToF |
| STOP 与耗时 | 控制切换帧显示新指令与该时刻机体状态。终帧显示末次执行的指令和最终 STOP 决策。策略调用耗时来自原飞行日志，包含本地服务开销，受并发影响，不决定影片速度 |

**看清两个时钟。** 仿真器在策略计算期间等候结果，然后推进 0.25 秒的物理过程。绕床第 5.52 秒，左侧策略调用耗时 1,374.6 ms，超过一拍的 250 ms。录像保留物理时间，未将等待时间计入飞行，也未模拟推理期间继续飞行的延迟风险。验证实机 4 Hz 还需在目标设备上测时，并用带延迟的闭环实验检查安全性。

### 如何核对底层动力学

本次固定的 [scale-nav 39ca5980](https://github.com/superboySB/crazyflow/tree/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886) 和 [dani 7285978](https://github.com/superboySB/crazyflow/tree/7285978c51ff9bb16c3796e8ea6fb4beef07c5ea) 使用相同 CF21B 参数、第一性原理动力学、Euler 积分和 Mellinger 控制器。将两版 Crazyflow 分别放到相同的 ScaleNav 飞行接口下，CPU 上用 5 组初始条件、240 条指令对照。30,000 个子步的位置和偏航，以及 240 个动作结束时的四元数、速度、角速度与转速逐项一致。此对照只检验同输入下的飞行器响应。原 dani 任务直接用 50 Hz 姿态控制，本任务用 4 Hz 位移指令。第 1 节的[回归测试](test_telemetry.py)另行检查复算与原始 Flight 的一致性、子步碰撞、原速时间轴和相机安装位置。

可选的[跨版本检查](check_dynamics.py)使用相同的 ScaleNav 飞行接口，在两个独立的 CPU 进程里分别加载对应版本的 Crazyflow。下面命令从仓库根目录运行，无需切换分支或下载场景。成功时两行最大绝对差均为 0。

```bash
dani=7285978c51ff9bb16c3796e8ea6fb4beef07c5ea
if ! git cat-file -e "$dani^{commit}" 2>/dev/null; then
  git fetch --no-tags --depth=1 origin "$dani"
fi
git archive "$dani" crazyflow config assets pyproject.toml |
  "${field[@]}" sim cpu bash -ec '
    ref=$(mktemp -d)
    trap "rm -rf -- $ref" EXIT
    tar -xf - -C "$ref"
    python -m aer.field.check_dynamics "$ref"
  '
```

视频生成完成后，`$OUT/frames` 下的中间帧可按需清理。原始 RGB、缓存、逐步日志和仪表中间数据均留在数据盘，仓库只保留发布文件。
