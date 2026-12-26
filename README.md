# Crazyflow · 单机连续颠球

[**看完整回合**](docs/media/nominal.mp4) · [变向风](docs/media/gust.mp4) · [速度延迟](docs/media/lag.mp4) · [最终权重](release/tune/best.npz) · [TensorBoard](release/tune/tensorboard) · [参数辨识](docs/identification.md)

Crazyflie 在空中用机背的圆拍接住下落的球，调整落点和反弹高度，持续颠球 10 秒。使用官方 **cf21B_500** 第一性原理动力学，4.72 g 轻球在标准组成功 **1,007/1,024**，有变向风时成功 **993/1,024**。

**沿用上游的 47.2 g 球时，连续颠球没有成功，0/1,024。** 机体与原球合计重约 0.889 N，超过默认四电机 0.800 N 的总推力上限。这里把主实验球重改成十分之一，保留球径、接球几何、回合规则、机体参数和碰撞反冲。原球仿真结果和[失败慢放](docs/media/original.mp4)单独保留。所有结果均为仿真。

[![机背圆拍颠球，左侧为全景，右侧为随动镜头和实时高度](docs/media/preview.gif)](docs/media/nominal.mp4)

## 测了哪些情况

下表和视频使用 RTX 4070 Ti SUPER 的 GPU 评测轨迹。每组均从相同测试种子 271828 采样 1,024 个回合。**成功**要求 10 秒内没有提前终止，至少 10 次有效击球，且每次均有对应的实际物理冲量。所有提前失败都进入分母。上游评测要求距前次检出击球严格大于 35 步，即至少 0.72 秒。10 次的汇总门槛由本分支设定。

| 点击看 MuJoCo 回放 | BPTT 成功数 | 整回合微调后 | 微调后飞满 10 s | 平均有效击球 | 录像中有效击球 |
|---|---:|---:|---:|---:|---:|
| [标准落球](docs/media/nominal.mp4) | 1,000 | **1,007 · 98.34%** | 1,007 | 12.28 | 13 |
| [恢复系数随机](docs/media/elastic.mp4) | 982 | **994 · 97.07%** | 1,010 | 12.21 | 12 |
| [变向风、抛球和机重扰动](docs/media/gust.mp4) | 975 | **993 · 96.97%** | 1,007 | 12.15 | 12 |
| [速度晚到 20 ms](docs/media/lag.mp4) | 878 | **983 · 96.00%** | 1,011 | 11.05 | 11 |
| [47.2 g 原球](docs/media/original.mp4) | 0 | **0 · 0%** | 0 | 1.00 | 1 |

表中记录的是生成录像的那次评测。同一 GPU、同一权重和种子下，重新编译后延迟组出现过 **983 和 987** 两种成功计数，另外四组成功数一致。三次 CPU 复测按表中顺序分别有 **1,006、991、995、987、0** 局成功。浮点运算的细微差异会在连续接触中累积，可能改变击球间隔是否达标。

[微调前数据](release/scores.json)和[微调后数据及质量扫描](release/tune/scores.json)保存了计数直方图、得分、提前失败情况和顶点达标次数。五组录像统一取各自的第 0 号回合。标准速度回放逐帧对应 50 Hz 策略轨迹。原球回合在约 0.6 秒后结束，按 0.2 倍速回放并停留 1 秒。左侧绿色高度带标出球心目标顶点区间 1.60–1.85 m，右侧橙线为球高，青线为机体高度，短竖线标记有效击球。

- 标准组球的恢复系数为 0.80。随机组按回合在 0.70–1.00 均匀采样，策略从观测估计恢复系数。
- 变向风组叠加随机恢复系数、机重 ±1%、球的两轴初速度各 ±0.08 m/s。机体受额外加速度，水平每轴 ±0.25 m/s²，竖直 ±0.12 m/s²，在第 160、325 步反向。延迟组使用标准球，机体与球速晚一帧到达。
- 名义场景下将球重依次改成 1、2.7、4.72、5、7、10、15、47.2 g，成功数依次为 1,024、1,024、1,007、1,004、988、0、0、0。10 g 组仍有 943 次飞满时限，但反弹过密，平均只计 1.05 次有效击球。质量扫描只改变已知球重和相应的质量比，网络保持冻结。

## 1 · 用 Docker 配置

在 Linux x86_64 主机上使用已有 Docker 和 Bash。自动模式优先尝试 NVIDIA GPU，需要宿主已有可供 Docker 访问的显卡。纯 CPU 可以运行全部流程，长训耗时更长。Python、CUDA 用户态库、JAX、MuJoCo、FFmpeg 与 TensorBoard 均在容器内。无需宿主 Python 环境、显示器、Isaac Sim、Isaac Lab 或外部训练账号。

以下命令从空目录开始，用 Docker 获取本分支。宿主无需安装 Git。已有代码时直接在仓库根目录执行 `./dani setup` 和 `./dani test`。

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" -w /work alpine/git@sha256:9715cfe170c5ace9f686bf65e325bca30296b8ad7ba20a910e4db2df17a224d5 \
  clone --depth 1 --single-branch --branch dani-juggle https://github.com/superboySB/crazyflow.git dani-juggle
cd dani-juggle
./dani setup
./dani test
```

如需只构建 CPU 镜像，在上述命令前和后续操作中使用 `export CF_DEVICE=cpu`。指定 GPU 可用 `export CF_DEVICE=gpu CF_GPUS=device=0`。容器只写项目里的 `outputs/`，代码、机体表、随附权重和日志都以只读方式挂载。首次下载依赖需要联网。

## 2 · 用随附权重评测和录制

```bash
./dani evaluate --sweep
./dani play --preview
```

第一条命令读取[微调权重](release/tune/best.npz)，重跑五组回合及质量扫描，写入 `outputs/evaluation/scores.json`，另存每组第 0 号轨迹。第二条在容器里用 MuJoCo 离屏重放轨迹，写入 `outputs/videos/*.mp4` 和 `preview.gif`。飞行和冲量由 Crazyflow 与 JAX 求解，MuJoCo 负责双机位显示，不做第二次物理积分。只需看一个小批量样例时可运行以下命令。

```bash
./dani evaluate --suite gust --episodes 32 --episode 3 --out outputs/my-eval
./dani play --suite gust --from-run outputs/my-eval --out outputs/my-video
```

要在 CPU 独立复核，可用以下命令对照上面的五组 CPU 计数。在本次 Linux x86-64 测试机上，两份干净的提交副本和一份 GitHub 下载副本生成的完整评分文件逐字节一致。其他硬件上优先对比每组计数和分布。

```bash
CF_DEVICE=cpu ./dani evaluate --sweep --out outputs/cpu
CF_DEVICE=cpu ./dani python -c 'import json; print({k:v["success"] for k,v in json.load(open("outputs/cpu/scores.json"))["suites"].items()})'
```

按同一协议复核表中第一列基线。

```bash
./dani evaluate --weights release/best.npz --out outputs/baseline
```

## 3 · 核对机体和辨识参数

复现表中默认值时保留 [vehicle.toml](config/vehicle.toml) 和 [controller.toml](config/controller.toml)。换电池、加装拍面后，参照[实物测量与辨识手册](docs/identification.md)及[参数字段表](config/README.md)更新装机质量、质心、惯量、力臂、电机推力与扭矩曲线。剔除触球和其他外力冲量片段，使用独立日志验证。

```bash
./dani identify check
./dani identify drag-check
./dani identify init
```

前两条执行合成数据检查。最后一条在 `outputs/measurements/` 创建测量模板。完成真实采集并确认所选片段阻力可忽略后，可使用 `./dani identify rotor --negligible-drag` 导出物理表，在下一节训练命令上增加 `--model-params outputs/measurements/physical.toml`。控制器如需覆盖，另加 `--controller-params outputs/measurements/controller.toml`。合成输出、简化闭环阻力模型与真实第一性原理物理表须区分使用。

## 4 · 从头训练，再微调

![从 24 维观测到 50 Hz 控制、500 Hz 物理、单段训练和整回合验证](docs/media/architecture.svg)

[训练与选模方法](docs/method.md)解释了状态输入、反馈网络、双向碰撞及评分。运行完整流程使用以下命令。训练与微调会拒绝复用已有的结果目录，第二次实验可改用 `--out` 并同步更新下游路径。

```bash
./dani train
./dani tune
./dani evaluate --weights outputs/tune/best.npz --sweep --out outputs/retrained
./dani play --from-run outputs/retrained --out outputs/retrained-video
```

| 阶段 | 训练量 | 验证与权重 |
|---|---|---|
| [BPTT 配置](release/config.json) | 5,000 次更新 × 1,024 个接近段 × 46 步 × 10 个物理子步 | [每 100 次在 512 个变向风回合验证](release/selection.json)，选择[第 700 次](release/best.npz) |
| [整回合微调配置](release/tune/config.json) | 50 轮 × 24 个候选 × 2 种扰动 × 48 个回合 | [每 5 轮验证](release/tune/selection.json)，选择[第 35 轮](release/tune/best.npz) |

BPTT 通过电机、刚体和角速率环反传。虽然单段损失继续下降，变向风验证成功率从第 700 次的 96.09% 降至第 5,000 次的 64.45%，因此按完整回合选模。接下来冻结网络，仅用成对扰动的进化策略更新最后 12 个偏置。微调使速度延迟组额外成功 105 次，提升 10.25 个百分点。两阶段均用种子 11111 验证。不同 GPU、XLA 编译和批次可能改变临界碰撞的结果。建议对比多回合统计和验证趋势。

该次训练在 RTX 4070 Ti SUPER 上运行。BPTT 用时约 552 秒，微调用时约 65 秒，两者使用相同的 JAX 0.12.0.1 和 Optax 0.2.9。BPTT 长训使用已缓存的 Docker 训练环境，使用本分支锁定镜像复核了短训、微调、正式评测和回放。

快速检查命令只跑两个小批次，用独立目录，不改动正式结果。

```bash
./dani train --iterations 2 --batch-size 32 --validation-size 16 --out outputs/smoke
./dani tune --weights outputs/smoke/best.npz --iterations 2 --pairs 2 \
  --episodes 8 --validation-size 16 --out outputs/smoke-tune
```

## 5 · 查看曲线和数值验证

![BPTT 损失、整回合成功率与两阶段选模](docs/media/learning.svg)

```bash
./dani curves
./dani tensorboard
```

`curves` 从[训练事件](release/tensorboard)和[微调事件](release/tune/tensorboard)生成 `outputs/learning.svg`。在浏览器打开 [TensorBoard](http://127.0.0.1:6006)，按 Ctrl+C 停止服务。重训后可分别使用 `./dani tensorboard outputs/train`、`./dani tensorboard outputs/tune`，或运行 `./dani curves --run outputs/train --tune-run outputs/tune`。

[评分一致性报告](docs/parity.md)给出与上游 PyTorch 函数的 1,024 组逐样本对照。五项布尔判据完全吻合，奖励最大绝对差 7.63 × 10⁻⁶。默认测试包含冻结的参考输入和输出。需要重新下载上游函数并生成参考值时，执行 `./dani reference`，它使用单独的 CPU 容器。对照范围不包括 PhysX 碰撞。理想拍面没有附加质量，球只受重力及法向冲量，未模拟空气阻力、摩擦、自转和桨叶下洗，未验证实机效果。

任务来自 [THU-UAV JuggleRL_train](https://github.com/thu-uav/JuggleRL_train/tree/7ff6efb499e53b16dbaa024f2397f1101c7614ad) 的 SingleJuggle，参考 [Ji 等，JuggleRL](https://arxiv.org/abs/2509.24892)。遵循[上游许可](docs/THU-LICENSE)。机体、控制和辨识基于 [dani 的 7285978](https://github.com/superboySB/crazyflow/tree/7285978c51ff9bb16c3796e8ea6fb4beef07c5ea)，保留 [Crazyflow 许可](LICENSE)。
