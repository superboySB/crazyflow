# 在 Docker 内复测和从头训练

[返回对照结果](README.md) · [方法与预算](method.md) · [脚本参数](../../swarm)

## 1. 从空目录拉取

在已有 Docker 与 Bash 的 Linux x86-64 机器中运行下列命令。宿主机无需安装 Git、Python、JAX、MuJoCo、Isaac Lab、视频编码器或桌面。初次拉取和镜像构建需要联网。已克隆本分支时直接进入仓库根目录。

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" -w /work alpine/git@sha256:9715cfe170c5ace9f686bf65e325bca30296b8ad7ba20a910e4db2df17a224d5 \
  clone --depth 1 --single-branch --branch swarm-diagonal-swap https://github.com/superboySB/crazyflow.git swarm-diagonal-swap
cd swarm-diagonal-swap
./swarm setup
./swarm test
```

默认使用 CPU。GPU 训练要求主机已有驱动和 Docker GPU 支持。指定设备后用以下命令检查是否输出 `CudaDevice`。不设置这两个环境变量也可在 CPU 上执行训练，耗时会很长。

```bash
export CF_DEVICE=gpu CF_GPUS=device=0
./swarm setup
```

[依赖锁和镜像](../../ma_swarm/docker) 将运行环境与代码分开。启动时将本分支只读挂载到容器，仅给 `outputs/` 写权限。训练与评测容器禁用网络。默认关闭 JAX 大块显存预分配。物理 BPTT 对显存需求最大，使用原生反传时应给 GPU 留出约 20 GiB 可用显存。显存较小时用下文的重计算方案。初次构建后可直接复用镜像。

## 2. 使用发布权重

```bash
./swarm trials audit
CF_DEVICE=cpu ./swarm trials individual
./swarm trials test
./swarm gradients
./swarm sensitivity
./swarm robustness
./swarm charts --results outputs/super
./swarm pairview --release outputs/super
./swarm tensorboard docs/super/release
```

- `trials audit` 单独及批量复飞入选的策略，与选模日志对照。相对误差和硬阈值附近的浮点舍入会受硬件影响。核对明细在 `outputs/super/audit.json`。
- `trials individual` 按第一个种子在 CPU 上逐个复飞完整日程的所有策略，检查与已发布并行评测的 5 类标志和回报之差，结果为 [individual.json](release/individual.json)。
- `trials test` 直接用 [发布权重](release) 计算各场景和预算的成绩，输出 `scores.json`、`outcomes.npz`、`traces.npz` 及 `extended.npz`。它按训练记录重算每个预算下的选模轮次，测试时不需要所有中间权重。
- `gradients` 计算动作导数、中心差分和梯度夹角，写入 `gradients.json`。`sensitivity` 读取这套检查的种子与样本数，分别用前向、反向自动微分和多种步长的有限差分重复计算，保存为 `sensitivity.json`。
- `robustness` 读取同目录中的 `scores.json`，用相同的权重和风速档位重新仿真，按违规和未到达分类。只想复绘发布图，可直接运行 `./swarm charts`。出图目录为 `outputs/super/charts/`。
- `pairview` 用独立测试输出的 `scores.json` 和 `outcomes.npz` 生成离线页面 `outputs/super/paired.html`。直接运行 `./swarm pairview` 会使用发布的数据。
- [TensorBoard](http://127.0.0.1:6006) 中按方法和种子展开，查看 `success`、`reward`、`train_return`、`total_s` 和各自的梯度或模型指标。它在前台运行，按 Ctrl+C 停止。端口冲突时用 `TB_PORT=16088 ./swarm tensorboard docs/super/release`。不指定目录会打开早期 800 轮实验的日志。

### 只重放，不做全量评测

```bash
./swarm trials films
./swarm duel
./swarm viewer
./swarm duel --input outputs/super/extended.npz --out outputs/super/long-movies --suite stress
./swarm viewer --input outputs/super/extended.npz --out outputs/super/extended.html
```

`films` 直接用发布策略生成两组回放数据，完成 `trials test` 后可以跳过。主实验回放写到 `outputs/super/movies/`，预览图为 `nominal.gif`。只生成一段可用 `./swarm duel --suite wind`。打开 `outputs/super/viewer.html` 或 `outputs/super/extended.html` 即可在浏览器离线切换方法、定位首次违规和查看四机的安全余量。视频和交互页只读回放数据，无需安装浏览器插件。

## 3. 从头训练

```bash
export CF_DEVICE=gpu CF_GPUS=device=0
./swarm setup
./swarm arena all --out outputs/new
./swarm arena extended --out outputs/new
./swarm arena phases --out outputs/new
./swarm arena long_phases --out outputs/new
./swarm trials audit --release outputs/new --out outputs/check
./swarm trials test --release outputs/new --out outputs/check
./swarm gradients --release outputs/new --out outputs/check
./swarm sensitivity --release outputs/new --out outputs/check
./swarm robustness --release outputs/new --out outputs/check
./swarm charts --release outputs/new --results outputs/check --out outputs/check/charts
./swarm pairview --release outputs/check --out outputs/check/paired.html
./swarm viewer --input outputs/check/traces.npz --out outputs/check/replay.html
./swarm duel --input outputs/check/traces.npz --out outputs/check/movies
./swarm tensorboard outputs/new
```

`arena all` 依次拟合 5 个单机模型并跑全套 1,200 轮实验。运行 `./swarm arena all --remat --out outputs/new` 可改用物理反传重计算。只需要主实验时跳过 `arena extended`、`arena phases` 和 `arena long_phases`。后两条分别训练两组随机切窗的 1,200 轮和 32,000 轮对照。长训沿用各自的冻结模型和对应的初始 actor，独立完成 32,000 轮。

训练子目录已存在时程序会拒绝覆盖。可以按下面的顺序拆开执行，选一个新的输出根目录。相同方法只能启动一次，冻结模型方法需要先等 `models` 成功完成。并行训练时不要让两次训练共享一块 GPU 来比较耗时。

```bash
./swarm arena models --out outputs/split
./swarm arena mappo --out outputs/split
./swarm arena physical --out outputs/split
./swarm arena supermimic --out outputs/split
./swarm arena mabptt --out outputs/split
./swarm arena sm_frozen --out outputs/split
./swarm arena truncated --out outputs/split
./swarm arena extended --out outputs/split
./swarm arena phases --out outputs/split
./swarm arena long_phases --out outputs/split
```

正式实验用现有 GPU 容器运行，关键版本为 JAX 0.12.0.1、Optax 0.2.9 和 TensorBoard 2.21.0。四机任务的物理反传独占一张 RTX PRO 5000 72GB Blackwell，主表其他方法及固定窗口长训在另一张同型号卡上顺序执行。追加的两组随机切窗长训并行使用同型号的两张卡，每卡一个任务。计时会受首轮编译、缓存及硬件影响。相同代码使用不同设备时可能产生轨迹和最优轮次的细微差异。

### 快速检查整个流程

以下命令只用两个种子、小批次和极少轮数，目的是核对各个环节能否连接。它们产生的成功率不具备实验意义。

```bash
./swarm arena all --smoke --remat --out outputs/quick
./swarm arena extended --smoke --out outputs/quick
./swarm arena phases --smoke --out outputs/quick
./swarm arena long_phases --smoke --out outputs/quick
./swarm trials audit --release outputs/quick --out outputs/quick-test
./swarm trials test --smoke --release outputs/quick --out outputs/quick-test
./swarm gradients --smoke --release outputs/quick --out outputs/quick-test
./swarm sensitivity --release outputs/quick --out outputs/quick-test
./swarm robustness --release outputs/quick --out outputs/quick-test
./swarm charts --release outputs/quick --results outputs/quick-test --out outputs/quick-test/charts
./swarm pairview --release outputs/quick-test --out outputs/quick-test/paired.html
./swarm viewer --input outputs/quick-test/traces.npz --out outputs/quick-test/viewer.html
```

## 4. 查阅数据

| 文件 | 用途 |
|---|---|
| [scores.json](release/scores.json) | `groups` 给出截止轮次、训练种子、实际采样成本及权重摘要。`results` 给出各预算对应的实测成绩。`comparisons` 为逐种子配对差。`sweep_counts` 为同场地改变风强的通过次数。 |
| [outcomes.npz](release/outcomes.npz) | 用 `groups` 中的 `id` 加 `__success`、`__pair`、`__bounds`、`__obstacle`、`__distance` 或 `__reward` 等字段读取数组。三轴依次为训练种子、测试组、局号。相同权重在多个预算下只评一次。 |
| [audit.json](release/audit.json) | 验证时单独复飞对批量复飞和选模历史的逐项差值。 |
| [gradients.json](release/gradients.json) | 各动作梯度方向的一致性、导数数值复核和逐局余弦。 |
| [sensitivity.json](release/sensitivity.json) | 首步和全时域动作扰动下的反向梯度投影、前向方向导数与六种中心差分。 |
| [robustness.json](release/robustness.json) | 风强扫描中每个种子的失败分类，`delta` 是复测与原扫描成功局数之差。 |
| [models](release/models) | 每个种子冻结的单机模型、采集与拟合耗时、选模误差及事件文件。 |
| [budget](release/budget) | 仅用于指定预算复评的入选策略，完整训练的最优策略另随各自训练日志保存。 |

记录中 `full` 表示各自完整日程，`samples` 表示总采样上限，`wall` 表示 MAPPO 总耗时上限，`short` 为最快主方法的总耗时，`data` 只限制实仿训练样本。自行重训时的 `_candidates` 在复评前需要保留。发布版仅收录各项结果用到的权重。

## 5. 参数辨识

正式对照锁定 [CF21B 物理配置](../../ma_swarm/plant.py)，没有用测试结果重新拟合机体参数。原有的 [Crazyflow 参数辨识教程](../user-guide/dynamics/system-identification.md) 说明如何从带时间戳的位置、姿态、指令和推力记录拟合平移及转动模型。用同一镜像可先运行合成数据管线检查。

```bash
CF_DEVICE=cpu ./swarm python -m pytest -q -p no:cacheprovider tests/integration/dynamics/test_identification_pipeline.py
```

四项分别覆盖转动和三种平移模型。若用自己的日志，将代码和数据放入 `outputs/`，训练镜像内的当前目录是仓库根目录。按教程填写实测质量、读取数据并保存拟合结果，用 `./swarm python outputs/identify.py` 运行自己的脚本。辨识输出不会自动替换本研究的刚体及电机参数。
