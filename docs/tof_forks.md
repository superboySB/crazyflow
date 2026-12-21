# 用同一飞行状态的 11 条候选轨迹训练四向 ToF 避障

[双种子闭环结果](../reports/tof_forks.md) · [开发与独立场景逐条记录](../reports/tof_forks.json) · [训练脚本](../scripts/fit_tof_forks.py)

## 使用

```python
from scale_nav.tof_transition import TransitionPlanner

planner = TransitionPlanner("assets/tof/transition-paired.pt")
command = planner(ranges, waypoint, base, previous)
```

BC 使用 `assets/tof/supervised-paired.pt`，接口相同。输入均为 NumPy 数组。`ranges` 为前、右、后、左四张 8×8 欧氏距离图，单位米，未命中为 4。`waypoint` 给出机体坐标系下的前向和右向目标位移。`base` 是上层的跟踪命令，`previous` 是上一拍下发的命令，初始为全零。命令三维依次为前移米数、右移米数和顺时针转角弧度。每秒更新 4 次，不维护额外历史。开阔区测距最小值达到 1.6 m 或建议平移不超过 2 cm 时透传限幅后的建议，停车由上层处理。

这里所有低层训练和独立闭环均使用 3DGS 体素射线。导航网格仅用于训练监督和判定几何碰撞。若在 VLN 中改为从碰撞网格发射测距射线，输入格式相同，传感器分布发生改变，需单列结果。

## 等预算训练

1. 27 个训练场景、10 个独立开发场景按房间隔离。先用 4,194,304 对实景近似转移和在线合成样本训练 6,000 步，教师余量 12 cm，每步各取 2,048 条。两组同一随机初始化、同批次和固定末步。均有 261,318 个参数，训练相同的候选动作交叉熵、期望相对代价和高代价分类。BC 保留相同网络结构，关闭全部转移损失及前向预测。
2. 另用两份既有 `flight-bypass` 控制器在训练房间采 3,888 个回合，混入直接跟踪和探索。对每个尚未结束的状态，[复制完整 Crazyflow 状态](../scripts/tof_fork_flight.py)分成 12 路。11 条候选分别保持机体系平移命令 5 拍，偏航命令依次乘 1、1、0.8、0.6、0。每拍执行 125 个 500 Hz 物理步，取第 25、50、75、100、125 步在 2.5 cm 净空栅格查询训练代价。各候选第一拍末再独立投射 256 条 3DGS 射线。第 12 路执行采样策略的动作，仅保留这一拍末的飞行状态用于继续采样。这里各分支开环推演，闭环评估每拍都会重新决策。
3. [采集程序](../scripts/collect_tof_forks.py)记录 104,318 个状态、1,147,498 个候选，首拍触界的 9,525 个候选不用于转移监督，仍参与风险打分。两组共享 10 cm 余量教师、同一代价矩阵和 3,000 步微调。每批 512 个均匀飞行状态、512 个直行候选五拍最小净空不足 0.12 m 的状态、512 个原近似转移及 512 个合成样本。两阶段均使用 AdamW 与余弦退火，第二阶段从 0.00024 退火至 0.000024。
4. JEPA 在两阶段加入 0.35 倍动作条件增量均方误差、0.20 倍逆动作分类和 0.10 倍 [Open Solved JEPA](https://github.com/vanwayplus/open_solved_jepa) 的 `tangent_hybrid_loss`。增量为下一拍和当前 96 维编码之差，目标停止梯度。意图只与选中教师动作的有效转移对齐。飞行数据一半按教师、一半均匀随机选候选作为单步样本。
5. JEPA 在微调时另外读取同状态下的所有有效候选。对每个候选先算增量预测误差，再按状态减去有效候选的平均误差。损失增加 `0.8 × (去均值误差的均方 + 0.2 × 原误差的均方)`，另加 0.6 倍预测下一状态与实测下一状态的高代价分数均方差，实测端停止梯度。目标是区分改变命令带来的不同后果。额外前向和反向计算会增加 JEPA 的训练成本。
6. 开发集 1,280 条真实动力学闭环只作推理校准。两组各试 16 个组合，镜像权重取 0 或 0.5、当前高代价分数权重取 24 或 48、最高前向减速取 0 或 20%、低进展侧移时风险最低比例取 20% 或 65%。固定反向侧移代价 5 和倒车代价 1.5。JEPA 额外计入下一拍直接跟踪动作的高代价分数，权重预设为 12。高代价标签包含任务进度及控制代价，不能当成碰撞概率。主配对最大化两组 `到达数 − 0.6 × 碰撞数` 的和，另保留各自最优。第二个种子复用主配对校准参数，不再选模。
7. [冻结评估](../scripts/evaluate_tof_forks.py)在与训练和开发隔离的 45 个房间重新采 4,320 条路线，复用此前评测场景。每场 48 个直线通畅、48 个直线受阻起终点，距离 1.6–5 m，高度 0.35 m。所有组从相同初态出发，终点始终已知，每拍用含起点与全部 125 个物理步的折线检查导航网格覆盖。0.75 m 内到达，100 拍超时。这项测的是给定目标时的低层避障能力，不涉及 RGB、语言、示教轨迹或上层航点误差。

## 复现

工作目录为 `/nav/src`，两个 Docker 容器共用数据盘 `/nav`、Unix 套接字和下列变量。使用 Bash，复现实验时为 `out` 指定一个新目录。Torch 环境需要 PyTorch、Triton、SciPy、Shapely 2、plyfile、einops 及下述两个项目的源码路径。物理服务在独立的 Crazyflow/JAX 容器中启动。

```bash
base=/nav/runs/dec20/tof
out=/nav/runs/dec21/tof
m=/nav/data/navmeshes
h=/nav/data/interior/navmeshes
s=/nav/data/interior/scenes
mkdir -p "$out"
```

Torch 容器先设置训练依赖。已有同一批数据缓存时，后三条缓存命令可跳过。

```bash
export PYTHONPATH="/nav/src:/nav/refs/open_solved_jepa/src:/nav/refs/SADL/src/model:${PYTHONPATH:-}"
python scripts/cache_tof_rooms.py --source /nav/refs/ScaleNav --meshes "$m" --scenes "$s" --output "$base/rooms"
python scripts/tof_pairs.py --rooms "$base/rooms" --output "$base/pairs"
python scripts/tof_holdout.py --rooms "$base/rooms" --meshes "$h" --scenes "$s" --output "$base/holdout"
```

每次采样或闭环都要独立启动服务，在输出 `Ready` 后执行对应的 Torch 客户端。物理服务在客户端完成后退出。按以下表格为物理容器命令设置 `job`。

| Torch 客户端 | job | 作用 |
| --- | --- | --- |
| 训练采样 | fork | 27 个训练房间，11 个动作分支 |
| 动作探针采样 | probe | 10 个开发房间，11 个动作分支 |
| develop | dev | 初始种子选校准参数并冻结 |
| evaluate | test | 初始种子独立闭环 |
| replicate | repeat | 第二个种子独立闭环 |

```bash
job=fork
case "$job" in
  fork|probe) python scripts/tof_fork_flight.py --socket "$out/$job.sock" ;;
  dev|test|repeat) python scripts/tof_batch_dynamics.py --socket "$out/$job.sock" ;;
esac
```

Torch 容器采集训练分支，等 `fork` 服务就绪。

```bash
behavior=(assets/tof/{transition,supervised}-flight-bypass.pt)
python scripts/collect_tof_forks.py --rooms "$base/rooms" --meshes "$m" --socket "$out/fork.sock" \
  --checkpoints "${behavior[@]}" --output "$out/forks"
```

两组训练均用末步。第二个种子复用采集好的训练分支。

```bash
for seed in 1592 2617
do
  run=$out
  if [[ "$seed" == 2617 ]]; then run=$out/repeat; fi
  for k in jepa bc
  do
    extra=()
    if [[ "$k" == bc ]]; then extra=(--supervised); fi
    python scripts/train_tof_transition.py --pairs "$base/pairs" --steps 6000 --interval 6000 \
      --margin .12 --seed "$seed" --output "$run/base-$k" "${extra[@]}"
    python scripts/fit_tof_forks.py --checkpoint "$run/base-$k/best.pt" --pairs "$base/pairs" \
      --forks "$out/forks" --output "$run/fit-$k"
  done
done
```

以下 3 条评估命令分别等待 `dev`、`test`、`repeat` 服务。选模在 `develop` 内完成，后两条命令不改设置。探针另等 `probe` 服务。

```bash
python scripts/evaluate_tof_forks.py develop --rooms "$base/rooms" --meshes "$m" --socket "$out/dev.sock" --root "$out"
python scripts/evaluate_tof_forks.py evaluate --rooms "$base/holdout" --meshes "$h" --socket "$out/test.sock" --root "$out"
python scripts/evaluate_tof_forks.py replicate --rooms "$base/holdout" --meshes "$h" --socket "$out/repeat.sock" --root "$out"
python scripts/collect_tof_forks.py --rooms "$base/rooms" --meshes "$m" --socket "$out/probe.sock" \
  --checkpoints "${behavior[@]}" --dev-probe --steps 48 --pairs 48 --output "$out/probe-data"
python scripts/probe_tof_forks.py --root "$out"
mkdir -p "$out/assets"
cp "$out/frozen/jepa.pt" "$out/assets/transition-paired.pt"
cp "$out/frozen/bc.pt" "$out/assets/supervised-paired.pt"
python scripts/summarize_tof_forks.py --root "$out" --assets "$out/assets" --output "$out/report.json"
```

直接核对发布权重的 SHA-256、划分、校准排序、每条结局和配对区间，可运行 `python scripts/summarize_tof_forks.py --verify`。动作探针的数值需要保留分支缓存重新计算。不同机器重训未必产生同一字节序列。
