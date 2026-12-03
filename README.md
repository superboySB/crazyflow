# dani-appo：单 GPU Crazyflow / JAX APPO ToF 避障

使用 Crazyflow 原生动力学与 JAX 单 GPU 异步 APPO 训练，无课程学习。采样与 learner 在同一 GPU 上独立调度，使用有界队列、版本化不可变策略、V-trace 与 IMPACT 修正；本分支不提供同步 PPO 训练入口。实现与 UniLab 固定源码出处见 [APPO 说明](docs/appo.md)。保留 [CrazyRL](https://github.com/superboySB/CrazyRL/tree/reimplement-20261127) 的 state、姿态 action、ToF 与决策频率接口；MuJoCo 用于闭环可视化，独立 Isaac Sim 容器用于与官方 baseline 配对评测。所有必要代码、资产和权重均在本仓库。

以下命令从项目根目录执行，每个代码框对应一步操作。

## 1. 配置 Docker

宿主需要 Docker、NVIDIA 驱动与 NVIDIA Container Toolkit。构建训练、辨识和 MuJoCo 镜像，并检查 JAX GPU：

```bash
./crazyrl setup --device gpu
```

构建独立的 Isaac 评测镜像：

```bash
./crazyrl sim2sim build
```

两套镜像分别为 `crazyflow:dani-crazyrl`、`crazyflow:dani-crazyrl-eval`，配置位于 [`docker/`](docker/)。

## 2. 参数辨识（可选）

**当前训练和随仓库提供的 Crazyflow 策略均未做实机参数辨识。** 默认采用 dani 的原生 `cf21B_500`：质量 43.4 g、原生惯量、RPM 电机响应和阻力。参数来源是 [`params.toml` 的 `[cf21B_500]`](config/dynamics/first_principles/params.toml)，可读物理表在 [`config/vehicle.toml`](config/vehicle.toml)。

后续有实测数据时，先生成测量与日志模板：

```bash
./crazyrl identify init --directory outputs/measurements
```

完成装机测量并准备独立的训练、验证日志后，按[辨识教程](docs/identification.md)拟合，例如满足可忽略阻力的采样条件时：

```bash
./crazyrl identify flight --directory outputs/measurements --negligible-drag
```

验证拟合结果后，将训练配置的 `environment.model_params_path` 从 `null` 改为 `/outputs/measurements/physical.toml`。辨识不自动修改训练参数或重调控制器；[完整样例](docs/identification/examples/README.md)保留在 `docs/`。

## 3. 训练

唯一训练入口为 [`config/training.yaml`](config/training.yaml)。动力学与 MDP 沿用 `dani-crazyrl`，训练器已替换为 APPO：

```bash
CRAZYFLOW_GPU_ID=0 ./crazyrl train --device gpu --config config/training.yaml --output outputs/my-tof
```

默认 **2048 环境 × 120 步 rollout，16 minibatches，5 epochs**；每 minibatch 15,360 样本，V-trace λ=1、`appo_replay_segments=1`。目标为 **3,250 次已接受更新、798,720,000 个已接受新轨迹样本**，对应每环境 390,000 策略步。`max_transitions=3133440000` 保留可延长至历史 12,750 轮的名义已接受样本上限；实际采样包含被拒绝轨迹，单独记录。28 张固定地图的每张图内混合七档障碍密度，GPU reset 随机选图；无课程、无周期重建。网络从随机初始化开始，只使用自身采样更新归一化。

奖励版本为 `esdf_speed_v1`，含进展、速度/朝向、ESDF 净空、动作平滑和终止五组，与附带预训练模型一致。接口、公式、终止与随机化范围见[任务设计](docs/task-design.md)。

继续发布的 [APPO 模型](assets/trained_policies/appo/README.md)于 2026-12-03 在 tencent-231 **单张 GPU4** 上完成 0→3000 轮及 3000→3250 轮续训；两段日志计时共 **2552.64 秒（42.54 分钟）**，初次容器启动至最终退出为 **2849.57 秒（47.49 分钟）**。真实采样为 798,965,760 条、每环境 390,120 步，包含一次拒绝。历史同步 PPO 在 RTX PRO 5000 72GB 上约 29 万样本/秒、10812.00 秒完成 12,750 轮。

2026-12-04 复验发现并修复了最终 KL 超限仍发布、KL 停止后学习率未降的问题。修复后在 GPU4–7 各自单卡完成四组 3250 轮，包含真实 SIGTERM/恢复；采样与 learner 始终同卡。GPU4 稳态 rollout/learner/实际周期平均为 **0.765/0.138/0.769 秒**，日志计时 **42.16 分钟**、容器启动至退出 **42.98 分钟**。两个阶段重叠，不能相加或当作互斥时间占比；完整试验、计时与模型选择见[最新验证报告](docs/verification-20261204.md)。

历史训练池的 20 次更新回合加权成功率首次达到 90% 时，λ=1 APPO v1 用时 899.08 秒，历史 PPO 为 1575.27 秒；[完整曲线与 milestones](assets/trained_policies/appo/evidence/v1-training-milestones.csv)保留实际采样横轴。两者训练预算与运行条件不同，该曲线不能单独证明 Isaac 泛化质量或同硬件加速倍数。两段重放 K2 已在单 GPU7 实际运行 132 次更新，随后按预定显存条件停止并保存，默认继续采用 K1；[记录](assets/trained_policies/appo/evidence/replay2-decision.json)不据此判断 K2 的最终学习效果。

本文采样数均截至最后已接受轨迹对应的 sampler cut，包含此前拒绝的轨迹；退出时未消费的队列与在途后缀不计入该计数或 TensorBoard 横轴，其计算开销仍计入运行耗时。

| 训练产物 | 用途 |
| --- | --- |
| `outputs/my-tof/policy.npz` | JAX 推理、Crazyflow 评测与 MuJoCo |
| `outputs/my-tof/policy.pt` | 同次导出的 Torch actor/critic 及归一化，用于 Isaac 推理 |
| `outputs/my-tof/checkpoint.msgpack` | APPO learner、优化器及已消费 sampler 状态；恢复时丢弃在途队列 |

查看训练曲线：

```bash
./crazyrl tensorboard --logdir outputs/my-tof --port 6007
```

打开 [localhost:6007](http://localhost:6007)。默认每 10 秒异步写入，横轴为**每环境累计采样策略步数**，不乘环境数；按已消费 packet 的采样序号×rollout 长度计算，包含此前被拒绝的轨迹。没有拒绝时默认终点为 390,000；附带 APPO 因一次拒绝终点为 390,120。采样数与已接受更新数分别记录。重点看成功/碰撞、各密度采样、超速近障、动作变化及计算检查，见[指标说明](docs/tensorboard.md)。

查看附带 APPO 自己的完整训练曲线：

```bash
./crazyrl tensorboard --logdir assets/trained_policies/appo/tensorboard --port 6007
```

查看历史 PPO 与附带 APPO 的同轴曲线，先创建历史日志的纠正副本：

```bash
docker run --rm --init --user "$(id -u):$(id -g)" -e JAX_PLATFORMS=cpu \
  -v "$PWD:/opt/crazyflow:ro" -v "$PWD/outputs:/outputs" \
  --workdir /opt/crazyflow crazyflow:dani-crazyrl \
  python scripts/compare_training.py --output /outputs/training-comparison \
  --run appo=/opt/crazyflow/assets/trained_policies/appo/tensorboard
./crazyrl tensorboard --logdir outputs/training-comparison --port 6007
```

历史日志错误地多乘了 2048 个环境；工具只在独立副本中精确除以 2048，保留原文件、数值和来源哈希。新日志已经使用每环境策略步，不再次缩放。输出目录需为新目录；更多配置与官方 baseline 的单位校验见[指标说明](docs/tensorboard.md)。监控需手动启动，结束后用 `./crazyrl tensorboard --stop --port 6007` 释放端口。

## 4. Crazyflow 评测与 MuJoCo 推理

在新地图运行附带 APPO 模型，统计 256 个完整首回合；使用自己的模型时替换 checkpoint 路径：

```bash
./crazyrl evaluate --checkpoint assets/trained_policies/appo/policy.npz --episodes 256 --seed 14001 --map-seed 14001 --output outputs/my-evaluation
```

打开交互 GUI：

```bash
./crazyrl play --checkpoint assets/trained_policies/appo/policy.npz
```

`R` 重新采样回合，`Backspace` 精确重开，`Space` 暂停，`C` 切换相机，`T` 切换干净/带噪 ToF。右侧显示前方 8×8 深度及左、右、后、下测距。JAX 运行策略与物理，MuJoCo 负责显示。

下面是历史 Crazyflow PPO 第 12,750 次更新模型三个真实回合的 MuJoCo 渲染，含两次成功和一次碰撞；视频测距由记录姿态重算用于显示。([MP4](assets/media/crazyflow-mujoco.mp4))

![Crazyflow 模型的三个 MuJoCo 回合](assets/media/crazyflow-mujoco.gif)

## 5. Isaac Sim 配对评测

使用同次训练导出的 PT，统一重新比较官方 baseline、历史 Crazyflow PPO 与 APPO：

```bash
./crazyrl sim2sim compare --policy assets/trained_policies/appo/policy.pt --num-envs 32 --seeds 42,43,44,45,46,14201,14202,14203 --output outputs/sim2sim/my-appo
```

评测使用 [`sim2sim/reference/`](sim2sim/reference/) 内冻结的 CrazyRL 原生任务、动力学和资产，保留其默认配置；不载入本训练的地图或奖励。三策略核验地图、初始状态和 domain randomization 哈希，每环境统计首回合，失败保留在分母。种子 42 用于候选开发，42–46 属于既有图，14201–14203 作为新留出组单列；当前各配置只有一个训练 seed，不能推断跨训练 seed 的优势。

在 Isaac GUI 加载附带 APPO；使用自己的模型时替换 policy 路径：

```bash
./crazyrl sim2sim play --policy assets/trained_policies/appo/policy.pt --gui --num-envs 8
```

加载原始 baseline：

```bash
./crazyrl sim2sim play --policy assets/trained_policies/baseline/model_36825.pt --gui --num-envs 8
```

最新四策略复验使用 24201–24208 八张保留地图，每策略 256 个完整首回合；评测入口、Isaac 镜像、场景及随机化逐字节匹配。

| 2026-12-04 保留集 | 成功 | 碰撞 |
| --- | ---: | ---: |
| 官方 CrazyRL baseline | 254/256（99.22%） | 2 |
| 冻结 Crazyflow PPO | 244/256（95.31%） | 12 |
| **现有 APPO，继续发布** | **246/256（96.09%）** | **10** |
| 修复后候选 APPO，λ=1、seed43 | 246/256（96.09%） | 10 |

四者均无数值异常或超时。候选由三组最终 3250 轮模型的开发集结果预先选定，未按保留集重选。候选没有增加总成功数，按地图配对的单侧检验 p=0.8125，未达到预注册替换条件，故保留原权重与 TB；当前训练代码保留 KL/LR 修复。详见[验证报告与原始证据](docs/verification-20261204.md)。

以下为 2026-12-03 发布模型的历史三策略结果：同一冻结 Isaac 任务、8 个 seed、每策略 256 个完整首回合，初始场景和随机化逐项相同。

| 2026-12-03 历史 Isaac 评测 | 成功 | 碰撞 |
| --- | ---: | ---: |
| 官方 CrazyRL baseline | 250/256（97.66%） | 6 |
| 原 Crazyflow PPO | 243/256（94.92%） | 13 |
| **单 GPU APPO** | **247/256（96.48%）** | **9** |

三者均无数值异常或超时。APPO 两段训练日志共 **42.54 分钟**，含初始化与续训间隙的启动至退出为 **47.49 分钟**；同一模型的 Isaac 与 MuJoCo GUI 均已实测通过。seed42 参与开发选型，八图并非全部独立留出；保留地图组 APPO 为 94/96。完整配置、计时、分组及原始证据见[实测记录](docs/appo-results.md)。

以下为两个冻结 baseline 的历史出处。历史 Crazyflow PPO 模型在 RTX PRO 5000 72GB 上训练约 **3.0 小时**，观测到训练进程峰值显存 **1782 MiB（约 1.74 GiB）**。历史评测结果：

| 完整回合评测 | Crazyflow | CrazyRL baseline |
| --- | --- | --- |
| Crazyflow 两张新地图 | 495/512（96.68%） | — |
| Isaac 配对，种子 42–46 | 152/160（95.00%） | 155/160（96.88%） |
| Isaac 新留出，种子 14201–14203 | 91/96（94.79%） | 95/96（98.96%） |

历史 Crazyflow PPO 成功率已接近官方 baseline，但仍有更多碰撞。官方 baseline 使用 Isaac Lab、26,000 环境和课程，其检查点对应历史日志累计约 **203 小时**；历史 PPO 以较小训练规模取得上述结果。Baseline 原始显存与硬件记录不完整，不能据此计算显存节省倍数或作同硬件效率结论。Isaac 共八张共享地图，默认起始障碍间距 1.5 m，成绩不代表最密集课程终点。

下面为同场景的**真实 Isaac 轨迹顶视回放**，含双方成功和 Crazyflow 碰撞案例，非 GUI 录屏。([MP4](assets/media/isaac-paired-rollouts.mp4))

![Isaac 配对评测轨迹回放](assets/media/isaac-paired-rollouts.gif)

部署模型统一位于 [`assets/trained_policies/`](assets/trained_policies/README.md)，包含[当前 APPO 训练说明](assets/trained_policies/appo/README.md)、[历史 Crazyflow PPO](assets/trained_policies/crazyflow/README.md)与[官方 baseline 来源、配置及曲线](assets/trained_policies/baseline/README.md)。`crazyflow/` 和 `baseline/` 保留为两个冻结参照；`appo/` 保存同次导出的 `policy.npz`、`policy.pt`、自身归一化及自己的 TensorBoard 曲线。完整 checkpoint、中间日志和分析记录留在 Git 忽略的 `outputs/`。

Crazyflow 核心沿用 [MIT](LICENSE)；打包的 CrazyRL 参考代码保留 [GPLv3](sim2sim/reference/LICENSE) 与[来源哈希](sim2sim/provenance.json)。[辨识参考资料](docs/crazyflow_experiments_sysid/)保留原许可证。
