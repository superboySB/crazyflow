# 短程航点、近端停车与四向 ToF

[结果与局限](../reports/updates.md) · [原始训练流程](metric.md) · [避障训练](tof_guard.md) · [相同预算的避障测试](../reports/tof_matched.md)

## 接口

上层仍采用 [Open Solved JEPA 的中心化对齐头](https://github.com/vanwayplus/open_solved_jepa/blob/83d3af6bd679f65f5573591074dbd1e550533523/src/models.py)，学习动作条件状态变化和条件目标增量。航点头输出从机体指向终点的前、右距离（米），另有停车概率。单帧上层只输入当前 RGB、文字和相对起飞朝向。镜像推理使用同一帧。上层看不到地图、绝对坐标或 ToF 测距。单帧模型导出时移除训练用的前向预测器、动作编码器与逆动力学头。额外的 `forecast` 试验加载完整训练模型，用上一拍的视觉向量做一次动作条件预测。下层用四向 8×8 测距、相对航点、基础命令和上一条下发命令给 11 个候选动作打分。`transition-progress-static.pt` 只按当前风险排序，`transition-progress.pt` 与 `transition-guard.pt` 还会预测候选动作执行后下一步的风险。

上层训练网络有 13,733,510 个可训练参数，导出每份保留 5,305,204 个参数。冻结的两座视觉塔和离线文本模型另计。`assets/metric` 使用 Wan UMT5 文本向量和训练侧的降维矩阵。`assets/metric-siglip` 用 Google SigLIP base patch16 224 的冻结文本塔，取末位置池化向量、归一化，不需要 UMT5。两版均使用 SigLIP 与 DINOv2 的全局和 4×4 图像特征。`scripts/cache_language.py` 校验 SigLIP 模型文件，文本长度固定为 64。编码前仅移除说明起始可见的固定短语。中心化均值只用训练集指令及其镜像。

## 直接运行仓库权重

沿用[容器和缓存设置](metric.md)。以下命令均在容器内的 `/nav/src` 运行，数据盘挂到 `/nav`。PyTorch 服务容器与 Crazyflow 仿真容器共用回环网络，指定同一个端口和实验名。仿真前须准备完整 45 个场景以及标注和导航网格。推理只需要冻结视觉塔、相应文字缓存、推理权重与所选 ToF 权重。

### 最简单的单帧演示

从 `sig-static-export` 开始。上层使用当前图像和 SigLIP 文字，低层只评估当前风险。换成 `deploy-sig-progress` 即可在相同上层和跟踪器下打开低层一步风险预测。若要试相邻两拍的上层，可以改用同一套 SigLIP 缓存的 `copy-static-sig-export`。要使用 `copy-export`，请先按[原部署说明](metric.md#直接跑已发布权重)准备 UMT5 的原始与镜像评测缓存。

| 试验名 | 上层文字和视觉输入 | ToF 权重 | 上层策略编号 |
|---|---|---|---|
| `sig-static-export` | SigLIP，单帧 | `transition-progress-static.pt` | 1、3 |
| `deploy-sig-progress` | SigLIP，单帧 | `transition-progress.pt` | 1、3 |
| `copy-static-sig-export` | SigLIP，相邻两拍 | `transition-progress-static.pt` | 1、3 |
| `copy-static-export` | UMT5，相邻两拍 | `transition-progress-static.pt` | 0、3 |
| `copy-export` | UMT5，相邻两拍 | `transition-progress.pt` | 0、3 |
| `static-export` | UMT5，单帧 | `transition-progress-static.pt` | 0、3 |
| `deploy-progress` | UMT5，单帧 | `transition-progress.pt` | 0、3 |
| `local-export` | UMT5，单帧 | `supervised-guard.pt` | 0、3 |
| `sig-local-export` | SigLIP，单帧 | `supervised-guard.pt` | 1、3 |
| `sector-export` | UMT5，单帧 | `transition-guard.pt` | 0、3 |
| `sig-export` | SigLIP，单帧 | `transition-guard.pt` | 1、3 |

每个发布组都运行两种策略，各评估 157 个任务。编号 0 或 1 为各自按示教验证误差选择的单模型，编号 3 使用三个模型的平均航点和停车 logit，共享图像特征。两者分别计分。所有这些组都使用 `sector` 的几何限制，**仅适用于目标起点可见且位于示教距离和方位范围内的短程任务**。三种以 `copy-` 开头的发布组在进入航点头前平均当前和上一拍原始视觉编码，首帧只使用当前图像。

```bash
# PyTorch 容器，SigLIP 文字缓存只需生成一次
python scripts/cache_recovery.py --text
trial=sig-static-export
python scripts/metric_suite.py serve "$trial" --port 20120
```

```bash
# Crazyflow 容器，等待两个策略服务均就绪
trial=sig-static-export
python scripts/metric_suite.py eval "$trial" --port 20120
python scripts/metric_suite.py merge "$trial"
```

服务从指定端口开始顺序监听，例如单模型占用 20120，集成占用 20121。`eval` 默认依次运行 8 个场景分片，也可用 `--shard N` 分别运行编号 0 至 7，全部完成后执行一次 `merge`。合并结果在 `/nav/runs/dec20/<试验名>/eval`。切换实验时先停止旧服务，再在两个容器中同步修改 `trial`，依次重新执行 `serve`、`eval` 和 `merge`。

### 指令错排和传感器扰动

以下各行使用同一组上层、ToF 权重、跟踪与停车规则。按上面的流程逐个用表中试验名替换 `trial`，并分别比较单模型和集成的结果。`progress-shuffle` 和 `noise-progress` 的参照组使用 UMT5，需准备相应缓存。

| 原始输入 | 固定错排指令 | 合成传感器扰动 |
|---|---|---|
| `sig-static-export` | `sig-static-shuffle` | `noise-sig-static` |
| `deploy-progress` | `progress-shuffle` | `noise-progress` |
| `copy-static-sig-export` | `copy-static-sig-shuffle` | `noise-copy-static-sig` |
| `copy-static-export` | `copy-static-shuffle` | `noise-copy-static` |
| `copy-export` | `copy-shuffle` | `noise-copy` |
| `sector-export` | `sector-shuffle` | — |
| `sig-export` | `sig-shuffle` | — |

`-shuffle` 组在服务端固定错排缓存内的指令，保留原始任务和计分目标，用于检查模型对语言的依赖。`noise-` 组保留原始指令，在评测端给四向 ToF 和里程计加入可重复的合成扰动，动力学和碰撞判定仍用仿真真值。具体的测距噪声、丢失率、里程计偏差及其适用范围见[扰动试验](metric.md#扰动试验)。实验名自动选择相应选项，无需手动添加 `--shuffle` 或 `--sensor-noise`。

### 自定义英语指令

以下命令使用与 `sig-static-export` 相同的 SigLIP 单模型、`transition-progress-static.pt` 和 `sector`，只启动编号 1 的服务。**仅限起点可见的目标**，目标与起点的水平距离至少 1.75 m，方位在起飞朝向的 ±0.65 rad 内，并需可靠的相对里程计。服务不检查真实目标是否满足这些假设。先停止占用同一端口的服务，再在 `/nav/commands.txt` 中每行写一句英语指令。更换指令后要重新生成缓存并重启服务。

```bash
python scripts/cache_recovery.py --root /nav/runs/custom --instructions /nav/commands.txt
python scripts/serve_metric.py --models /nav/models --checkpoints assets/metric-siglip \
    --seeds 1 --controller transition --tof-checkpoint assets/tof/transition-progress-static.pt \
    --text /nav/runs/custom/custom-siglip.pt --mirrored /nav/runs/custom/custom-siglip.pt \
    --custom --tracker sector --cuda-graph --port 20120
```

### 跟踪与停车

`carry` 是默认方式，按上一次实际位移传播一个二维点，加上当前观测的 8% 修正。其余方式在局部跟踪器中保存从起飞点开始的二维累计位移和一个二维终点，使用相对偏航角做坐标变换。内存与飞行时长无关。各选项见 [waypoint_tracking.py](../scale_nav/waypoint_tracking.py)。

| 选项 | 更新规则 |
|---|---|
| `gate` | 只在累计净位移至少 1.0 m 后允许停车 |
| `range` | 在 `gate` 上额外要求终点离起飞点至少 1.75 m |
| `sector` | 再把初始坐标系的方位限制在 ±0.65 rad |
| `start` | 仅在第一帧投影至该扇区，后续只保留停车条件 |
| `slow` | 每次投影，观测占比降至 4% |
| `close` | 每次投影，远处观测占 5%，剩余距离 1.5 至 0.5 m 之间线性加至 25% |
| `lead` | 保持 `sector` 航点，另按上一步实际平移匀速外推一拍，位移限幅 0.18 m。如果外推到距离预测终点 0.75 m 内，也请求停车 |

除明确列出的补充条件外，跟踪距离 ≤0.65 m 或停车概率 ≥0.5 时请求停车，连续两拍才执行。训练示教首帧最短水平距离约 1.78 m，最大绝对方位角约 0.63 rad。以上限制使用这一数据分布，**不能用于任意近距离、侧后方目标或缺少可靠里程计的飞行**。可靠里程计可用但目标不满足距离或方位条件时，可改用无扇区约束的 `carry`。本项目没有实机安全验证。

### 一拍状态预测对照

这两项试验固定 UMT5 上层、`horizon-base` 下层和 `sector` 几何跟踪。`forecast` 为每个会话保留上一张观测的 256 维状态，镜像视角另有一个 256 维状态。把实测运动转入上一帧机体系，镜像侧按轴变号，用各模型训练均值和标准差归一化。用它推演一步，再将预测状态和当前图像编码等权相加。`copy` 在同一位置直接与上一拍视觉向量平均。首帧只用当前图像，后续只记住原始编码，不把融合结果递归传给下一帧。上层不接收跟踪器终点或目标位置。`forecast` 需要完整训练权重，不支持直接在已裁剪的导出文件上打开前向头。`copy` 可使用 `copy-export` 在仓库权重上复现，集成时三个模型分别保留自己的上一拍状态。`copy-sig` 和 `copy-bc` 分别检验文字塔和训练目标的影响。

[多步校验程序](../scripts/probe_metric_rollout.py) 使用未反射的验证集 `diverse` 文字。从每个合法首帧独立出发预测后续一步或三步，用连续的实际动作、错置的整段动作和保持视觉状态不变作对照。解码时固定使用目标时刻的实测相对偏航。未来图像用于计算潜状态误差和重新观察的参照值，不送入预测器。脚本检查每个序列不跨回合，一步误差应和原训练快照的检查值一致。

## 再训练与核验

基础数据、上游依赖和两塔缓存见[原训练流程](metric.md)。SigLIP 版只使用两塔图像特征、镜像特征、模拟标签与指令。为兼容原始试验目录，首轮日志中仍有已覆盖的 UMT5 缓存哈希。现在直接调用 `train_metric.py` 时可仅提供 `--siglip-text`，无需传入 `--text`、`--pretrained` 或 `--reflected`。训练仍采用四帧窗口和当前帧读出。监督对照的采样、结构、步数、学习率、跟踪和评测均与各自转移组一致。

```bash
# PyTorch 容器
python scripts/cache_recovery.py --text
for name in sig-center sig-bc; do
    python scripts/metric_suite.py train "$name"
done
for name in column column-bc; do
    python scripts/metric_suite.py train "$name" --seeds 0
done
python scripts/export_metric.py --checkpoints /nav/runs/dec20/upper/sig-center \
    --output /nav/runs/dec20/export-siglip --all
python scripts/cache_reflected_text.py --source /nav/refs/ScaleNav --validation \
    --wan /nav/models/Wan2.2-TI2V-5B --output /nav/runs/dec20/poses/validation.pt
python scripts/validate_tracking.py
```

`validate_tracking.py` 只沿验证示教的真实运动重放图像与跟踪器。对每个种子先计算 0.5 全帧、0.3 首帧、0.2 近端的位置误差加权和，再跨种子平均。`lead` 仅修改停车判定，无需重复计算轨迹误差。需要实测自主飞行才能判断停车收益。

### 3DGS 视角恢复

在全部 650 个示教场景各按原始拆分渲染，训练 39,360 张、验证 2,240 张。每条示教取进度约 0%、40%、75%、92% 的四个相机对齐视角，其余 12 个视角包含随机偏移，其中四个来自终点附近。前后偏移 ±0.12 m，横向 ±0.18 m，偏航 ±0.36 rad。按机体系重新计算真实相对航点和偏航，逐帧对照里程计变换。未对平移后的相机位置做导航网格可行性筛选，因此只用它们训练视角变化和定位。**动作条件预测仍只使用原示教中的连续实际动作**。

```bash
# Crazyflow 容器，或并行运行 --shards 12 --shard 0 至 11
python scripts/render_recovery.py
# PyTorch 容器
python scripts/cache_recovery.py
for family in jepa bc views; do
    python scripts/train_recovery.py --family "$family"
done
```

从各自 UMT5 已选上层恢复，额外训练四轮。每步保留原损失，加上 0.85 倍新视角航点和停车监督。`jepa` 再加入 1.5 倍两视角相对位移一致性，`views` 去掉这一项。`bc` 仅使用监督损失。选模标准为原验证分数的 50%、重新对齐首帧误差的 20%、偏移视角误差的 30%。允许零轮原始权重获选。

### 单步和连续三步的预测器再训练

[scripts/refine_dynamics.py](../scripts/refine_dynamics.py) 读取已选的 `centered` 完整训练快照。只更新动作编码器、前向预测器和预测投影，共 5,267,212 个参数。图像编码和投影、中心化语言、航点读出、停车和逆动力学参数全部锁定，训练结束逐张量检查。两个实验各跑 5 轮，批量 512，学习率峰值 0.00008，使用相同的 90,507 个四帧窗口、镜像抽样与优化日程。用最后一步模型，不按验证结果调整轮数。

`one` 对三条相邻转移分别用真实视觉编码作为起点。`recursive` 只给首帧编码，后两次用上一步预测作为输入，三步都有均方误差监督。两组都用实际动作，损失不需要语言或停车标注。用原始示教的验证拆分复核三步时，报告真实动作、错置动作和不更新状态的误差。

```bash
# PyTorch 容器，先准备完整 centered 训练结果
for mode in one recursive; do
    for seed in 0 1 2; do
        python scripts/refine_dynamics.py "$mode" --seed "$seed"
    done
done
```

两组训练结果保存在 `/nav/runs/dec20/refit/{one,recursive}/wp-{0,1,2}`。使用 `metric_suite.py` 分别对 `refit-one`、`refit-recursive` 运行服务、评测与合并。在线只执行一步预测，与 `forecast` 共用跟踪器和控制器。`forecast-zero`、`one-zero` 和 `recursive-zero` 将输入前向头的机体运动置为物理零值，实测里程计仍用于计算相对朝向和更新跟踪航点。`copy-static` 在 `copy` 上关闭下层下一步风险项。`copy-static-bc` 使用监督上层，`copy-static-sig` 换成 SigLIP 文字。`sig-static-bc` 和 `copy-static-sig-bc` 分别匹配单帧和两拍 SigLIP 的监督上层。`sig-forecast` 和 `sig-forecast-zero` 使用 SigLIP 上层与带下一步风险的进度版下层，对比实测和置零的动作条件。上述三种子比较均用完整训练权重。仓库的 `copy-static-export` 可单独复现验证选定的单模型和集成，裁剪权重不包含上层前向头。

### 全量审计

[scripts/metric_suite.py](../scripts/metric_suite.py) 的 `UPDATES` 给出各训练组的上层目录、控制器和跟踪器，`UPDATED_REPLAY` 将发布组映射到对应配置。复现三种子合计 471 次飞行时，用训练组名运行 `serve`、`eval`、`merge`，例如 `sig-static`、`sig-progress`、`copy`、`progress`。它们分别对应发布组 `sig-static-export`、`deploy-sig-progress`、`copy-export`、`deploy-progress`，训练组对编号 0、1、2 分别评测，须有完整上层训练检查点和 `/nav/runs/dec20/tof2/<控制器>/best.pt`。

按[避障训练](tof_guard.md)准备 ToF 候选。`flight` 和 `flight-bc` 共用 UMT5 上层与 `sector` 跟踪器，低层分别使用 `bypass-fit` 和 `bypass-fit-bc`。后者还需要按[同预算飞行对照](../reports/tof_matched.md#复现)从 `guard-fit-bc` 校准，不能用 `bypass-bc` 代替。基线 `recovery` 的复现见[原训练流程](metric.md)。从原始日志生成汇总前，所有训练组与发布组（包括指令错排、传感器扰动组）都须分别完成合并。

```bash
# 在 PyTorch 容器准备多步诊断
python scripts/probe_metric_rollout.py
# 以下汇总在有原始日志的容器执行
python scripts/summarize_updates.py
python scripts/view_updates.py
# 仅使用仓库中的报告、权重和 NumPy 做离线计数、配对区间及文件核验
python scripts/summarize_updates.py --verify
python scripts/summarize_tof_guard.py --verify
python scripts/summarize_tof_matched.py --verify
```

### 统计复核

汇总按场景保留同一任务的三个种子。`outcomes.scene_ids`、`scene_sizes` 与 `target_modes` 记录顺序。`S` 为成功，`F` 为错误停车，`C` 为碰撞，`T` 为超时。`leave_one_scene_out` 每轮只在另外 44 个场景上按成功次数、碰撞次数、名称次序选配置，再单独汇总留出场景。

`pairs` 是逐项对照，`simultaneous_sr` 给出两套同时区间，一套覆盖所有方案相对 `recovery` 的比较，另一套覆盖 `UPPER_CONTROLS` 列出的九组匹配上层对照。每轮抽取 45 个场景，允许重复，在同一批抽样上计算全部成功率差。取本轮内各差值偏离原始差值的最大绝对值，重复 10,000 次，以第 95 百分位作共同半宽。两个比较集合分开计算。这里评估的是给定模型下场景抽样与多项比较的影响，不能消除在既有场景上反复开发带来的偏差。

### 碰撞前的几何重放

在 Crazyflow 容器运行 `python scripts/audit_contact.py`，用 CPU 加载原场景的 3DGS，相机不出图。对 `copy-static-sig`、`copy-static` 和 `sig-static` 每次碰撞前最多四拍，在日志的实际位置和相对地面高度加楼层高度处重新计算四向 ToF。逐方向最小测距必须与原日志一致。再对同一 4 cm 体素网格做全方向检查，计算传感器中心到附近占用体素盒表面的最短欧氏距离，超过 0.5 m 或邻域空缺都记为 `null`。碰撞位置取最后一个物理采样点，只有离线诊断读取。输出见 [contacts.json](../reports/contacts.json)。运行 `python scripts/audit_contact.py --verify` 可在无场景时对照发布的测距汇总、范围和碰撞数。
