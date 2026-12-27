# Crazyflow · 多机编队穿越柱阵与抛射球

三架 Crazyflie 从三角队形出发，18 秒内保持队形穿过十根立柱、躲避两次按当前机群运动瞄准的抛球，并让最后一架越过 40 m。这里把 [THU-UAV 的编队任务](https://github.com/thu-uav/multi-UAV-formation) 放进 Crazyflow 原生 `cf21B_500`，用 JAX 并行训练。姿态与旋翼按 500 Hz 积分，MuJoCo 只负责回放。

**主配置 MAPPO 的三组独立训练在同一批 1,024 个混合场景中分别成功 1,017、1,017、1,016 次，平均 99.28%。** 保持权重不变，改成有风和机体扰动的七机六边形编队，平均成功 98.31%。这些都是仿真结果。主配置使用上游可选的相对障碍信息，默认九点测距在混合场景平均为 68.46%，详见[观测分析](docs/experiments.md#九点测距的瓶颈)。

[混合场景原速视频](docs/media/mixed.mp4) · [七机原速视频](docs/media/hexagon.mp4) · [失败回放](docs/media/failure.mp4) · [实验报告](docs/experiments.md) · [任务核对与算法](docs/method.md) · [参数辨识](docs/identification.md)

[![三机穿越交错柱阵，红色为球，右侧显示实时距离与队形误差](docs/media/mixed.gif)](docs/media/mixed.mp4)

## 先用发布权重复飞

宿主机需要能使用 Docker Engine 的 Linux 和 Bash。已有本分支可从 `setup` 开始。没有 Git 时可下载[分支 ZIP](https://github.com/superboySB/crazyflow/archive/refs/heads/thu-formation.zip)，解压进入目录并执行 `chmod +x dani scripts/identify.sh`，跳过前两行。容器包含 JAX、Crazyflow 依赖、TensorBoard、MuJoCo、离屏渲染和视频编码工具，无需在宿主机安装 Python、Isaac Sim、Isaac Lab 或图形桌面。

```bash
git clone --single-branch --branch thu-formation https://github.com/superboySB/crazyflow.git
cd crazyflow
CF_DEVICE=cpu ./dani setup
./dani test
CF_DEVICE=cpu ./dani evaluate --groups full --seeds 31
CF_DEVICE=cpu ./dani video --cases mixed hexagon failure --output outputs/movies
```

`setup` 构建锁定依赖的镜像并检查 JAX 设备和 43.4 g 机体。复飞读取 [第 31 号种子的策略](release/full/31/best.npz) 及其中的机体与控制器参数，逐回合重新执行动力学。对照终端里 `mixed` 的 1017/1024 和 `hexagon` 的 1003/1024。桌面 CPU 运行完整测试与离屏编码可能需要数分钟。想先检查命令能否跑通，可加 `--count 16`，随机阵列大小改变后不应同 1,024 回合的结果比较。

- 仓库在容器内只读，`outputs/` 是可写目录。以上命令生成 `outputs/report/full.{json,npz}` 和 `outputs/movies/` 下的 MP4、GIF 与 `videos.json`，不会改动 [release](release)。完整评测会替换 `outputs/report/` 中同名报告，可用 `--output outputs/check` 隔离。
- 运行 `./dani tensorboard` 后打开 [本地 TensorBoard](http://127.0.0.1:6006)，查看 `val/success`、`val/score`、`val/slot_error`、`train/reward` 和 `train/gradient`。默认读取发布日志。用 `./dani tensorboard outputs` 查看自己的训练。可通过 `TB_PORT=6007` 改端口。
- `./dani reference` 可选。它单独构建 CPU PyTorch 镜像，下载固定哈希的上游代码做差分核对。512 组输入分别测训练、评测模式，碰撞与成功标记逐项一致，加权奖励最大绝对差小于 0.000004。常规测试用仓库中的固定对照数组。范围见 [公式核对](docs/method.md#和上游做过哪些核对)。

## 录像和交互回放

原速 MP4 均为 1280 × 720、25 fps、18 秒。上方 GIF 为加速预览。虚线连接机队，圆环帮助识别小尺寸机身。右侧为最近中心距、末机进度与队形误差，底部为整段轨迹。所有录像均来自首个训练种子 31 在第 200 轮被验证集选中的权重。场景从固定测试批次中选取，用于展示过程。统计覆盖全部测试场景。

| 三机仿真案例 | 测试编号 | 跨规模与失败案例 | 测试编号 |
|---|---:|---|---:|
| [十柱与两球](docs/media/mixed.mp4) | mixed 101 | [四机方阵](docs/media/square.mp4) | square 7 |
| [十六柱与高速球](docs/media/dense.mp4) | dense 558 | [五机方阵加中心机](docs/media/tetragon.mp4) | tetragon 6 |
| [仅立柱](docs/media/columns.mp4) | columns 340 | [七机六边形加中心机](docs/media/hexagon.mp4) | hexagon 54 |
| [有风和机体偏差](docs/media/wind.mp4) | wind 30 | [撞柱后继续记录](docs/media/failure.mp4) | mixed 46 |

每段录像从完整测试集抽取对应世界单独复飞。[记录指标](release/report/videos.json) 中的成败与批量评测一致，单例和批量的有限精度运算会带来细微差异。[自动检查](tests/test_release.py) 核对帧数、编码、案例编号和关键距离。

[![无需重新训练，换用七机编队飞行](docs/media/hexagon.gif)](docs/media/hexagon.mp4)

**[离线交互页](docs/media/explorer.html)** 可在本地用浏览器直接打开。任选两种策略，拖动时间轴、切换场景、逐帧查看最近接近时刻。页面嵌入记录，没有网络请求。位置按 2 mm 量化，碰撞标记来自原始仿真。若 GitHub 只显示源码，请在克隆后的 `docs/media/` 下打开文件。

## 哪些能力由训练得到

![训练流程和共享控制接口](docs/architecture.svg)

高层策略每秒决策五次，根据自身状态、同伴相对槽位和可见障碍，对 11 种横移、升降或回槽动作打分。纵向巡航、队员同步、候选动作的风险外推和 50 Hz 跟踪外环均固定。完整动力学决定位姿和转速。**沿编队直飞只通过 252/1024 个混合场景，用固定系数给同一组动作打分通过 995/1024 个。** 因而主配置从人工设计的控制与预测特征中已经得到很强的先验。策略学习的增益可结合间距和槽位误差一起看。

## 同样的决策预算，哪种方法更合适

以下是三个训练种子在 Crazyflow 独立场景中的平均成功率。每个种子使用 884,736,000 个环境任务帧，含首次碰撞后被屏蔽的部分。MAPPO 每一步都调用 Crazyflow，MA-BPTT 训练时使用由 Crazyflow 数据拟合后冻结的单机模型。两者均用实际 Crazyflow 验证择优。

| 方法 | 十柱双球 | 有风与机体扰动 | 密集柱阵与高速球 | 七机迁移 | 训练、验证和模型成本 |
|---|---:|---:|---:|---:|---:|
| [MAPPO](release/full) | 99.28% | 99.84% | 99.51% | 98.31% | 203.88 s |
| [MA-BPTT](release/mabptt) | 98.57% | 99.22% | 98.11% | 97.43% | 72.34 s |

这套策略接口上，**MAPPO 更常完成任务，MA-BPTT 训练更快**。后者在混合场景的平均槽位误差为 1.72 cm，略低于前者的 2.06 cm。表中是单 GPU 每个种子的平均计时，不含策略预编译和独立测试。MA-BPTT 另采集 2,073,600 个物理帧，每个种子都计入一次完整模型成本。把这些帧扣回总预算后，三个种子选中的权重保持不变。仅有三组种子，结论限于这里的任务与实现。

![同任务不同传感、训练和奖励配置的主判据及额外余量通过率](docs/media/outcomes.png)

左侧以 15 cm 接触判据为准，还要求末帧全队过线、队形达标和旋翼变化足够小。右侧另要求柱和球的最小中心距均不低于 22 cm、机间不低于 40 cm、平均槽位误差小于 20 cm 且不偏离走廊。仅采用原版四项奖励时，混合任务成功率仍有 99.32%，但满足额外要求的仅有 59.44%。保持四项奖励，搜索 20 组权重后重新长训，满足额外要求的比例提高到 94.24%。主配置加入提前避障等辅助代价后达到 98.99%。

[完整数据和配对差异](docs/experiments.md) · [时间上限与模型成本](docs/experiments.md#按样本和时间分别核算) · [并行规模对照](docs/experiments.md#并行环境数的取舍) · [延迟、风与快速抛球](docs/experiments.md#固定策略的压力实验) · [20 组奖励权重](docs/experiments.md#两阶段奖励权重搜索)

## 从零训练

GPU 机器需已能用 Docker 的 NVIDIA 运行时。默认关闭 JAX 显存预分配。以下显式请求单卡，按容器运行时的设备编号替换 0。只用 CPU 可把 `CF_DEVICE` 设为 `cpu`，正式大批量会耗时较长。所有训练输出目录必须是新的，已有实验可用 `--root` 换目录，避免混写事件文件。

```bash
export CF_DEVICE=gpu
export CF_GPUS=device=0
./dani setup
./dani train --root outputs/demo --batch 128 --updates 3 --curriculum 1 2 --seeds 31
```

上面最后一条是可选的三轮冒烟检查。正式运行不继承它的参数。以下从项目根目录执行，每种方法自动运行种子 31、73、211。先跑前两条即可获得 MAPPO 主配置与默认测距观测对照。

```bash
./dani train --root outputs/full
./dani train --sensor stencil --root outputs/stencil
./dani train --original --root outputs/original
./dani train --config config/wide.yaml --root outputs/wide
./dani train --config config/ultra.yaml --root outputs/ultra
./dani benchmark

./dani world
./dani mabptt --root outputs/mabptt

./dani search
./dani train --original --weights outputs/search/selection.json --root outputs/selected
```

- [默认 MAPPO](config/training.yaml) 用 4,096 环境、240 轮，分空场、仅柱、十柱双球三阶段。[8,192 环境](config/wide.yaml) 训练 120 轮，[16,384 环境](config/ultra.yaml) 训练 60 轮。主训练每种子 884,736,000 个环境任务帧。实测并行数从 4,096 增至 16,384，平均训练时间由 189.53 s 降到 91.42 s，混合场景成功率由 99.28% 变为 99.32%。吞吐测试默认测到 16,384 环境，显存较小可指定 `./dani benchmark --batches 128 512 1024 2048`。
- [MA-BPTT](config/mabptt.yaml) 先用 `world` 拟合一套单机闭环模型，再用 `mabptt` 读取 `outputs/world/best.npz`，冻结并复用于各机。在想象轨迹中对团队目标反传，每秒截断一次。两个命令可用相同的 `--world` 改模型目录。
- [搜索阶段](config/search.yaml) 用 20 组归一化权重分别短训。带 `--original` 的第二阶段只保留四项任务奖励。指定 `--weights` 才会替换原版默认权重。
- `--model-params` 和 `--controller-params` 分别覆盖物理表和控制器表。建议先读 [配置说明](config/README.md) 和 [参数辨识教程](docs/identification.md)。`./dani identify check` 与 `./dani identify drag-check` 可在容器里运行合成数据示例，均已实测。换机体后需要重新采集世界模型并重新训练。参数辨识与 MA-BPTT 的转移网络拟合是两件事。

## 重建完整报告

只查发布模型时可直接执行下列命令。每个验证冠军都回到 Crazyflow 做独立测试。完整 CPU 评测工作量大，可先用上方单种子命令。只想重画图表则直接运行 `CF_DEVICE=cpu ./dani curves`，默认使用归档数据。

```bash
export CF_DEVICE=cpu
./dani evaluate --output outputs/recheck
./dani diagnose --output outputs/recheck
./dani stress --output outputs/recheck
./dani visibility --output outputs/recheck
./dani resolution --output outputs/recheck
cp release/report/throughput.json outputs/recheck/
./dani curves --data outputs/recheck --output outputs/recheck
./dani explorer
./dani video --output outputs/movies
```

上述命令把物理复飞和诊断写入 `outputs/recheck/`，沿用发布时的 GPU 吞吐基准。以下完整命令适用于**已经跑完全部训练及 benchmark** 的本地结果，使用同一个 `outputs/` 根目录。

```bash
export CF_DEVICE=cpu
./dani evaluate --root outputs
./dani diagnose --root outputs
./dani stress --root outputs
./dani visibility --root outputs
./dani resolution --root outputs
./dani curves --root outputs --data outputs/report
./dani explorer --root outputs
./dani video --root outputs --output outputs/movies
```

图表、逐回合数组、统计和离线交互页写入 `outputs/report/`，训练工件在 `outputs/<方法>/<种子>/`。发布的 `best.npz` 包含推理参数、选模分数、轮次、机体和训练元数据，不包含恢复优化器所需的中间状态。默认三角形策略也可直接评测四、五、七机。自定义 `--shape` 训练会改变队形，默认报告仍以三机标准测试与指定转移场景为准。

来源与差异、奖励细节、选择准则及评测局限分别见 [任务实现说明](docs/method.md) 和 [实验报告](docs/experiments.md)。框架源自 [Crazyflow](https://github.com/learnsyslab/crazyflow) 与本仓库的 [多机追逃分支](https://github.com/superboySB/crazyflow/tree/dani-pursuit)。
