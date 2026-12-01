# dani-crazyrl：Crazyflow / JAX PPO ToF 避障

使用 Crazyflow 原生动力学与 JAX GPU 并行训练，无课程学习。保留 [CrazyRL](https://github.com/superboySB/CrazyRL/tree/reimplement-20261127) 的 state、姿态 action、ToF 与决策频率接口；MuJoCo 用于闭环可视化，独立 Isaac Sim 容器用于与官方 baseline 配对评测。所有必要代码、资产和权重均在本仓库。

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

唯一训练入口为 [`config/training.yaml`](config/training.yaml)，已恢复为下方约 3 小时模型使用的奖励与训练设置：

```bash
./crazyrl train --device gpu --config config/training.yaml --output outputs/my-tof
```

默认 **2048 环境 × 120 步 rollout，16 minibatches，5 epochs**；每 minibatch 15,360 样本，默认训练到附带模型的保存进度：**12,750 次更新、3,133,440,000 次交互**。28 张固定地图的每张图内混合七档障碍密度，GPU reset 随机选图；无课程、无周期重建。网络从随机初始化开始，只使用自身采样更新归一化。

奖励版本为 `esdf_speed_v1`，含进展、速度/朝向、ESDF 净空、动作平滑和终止五组，与附带预训练模型一致。接口、公式、终止与随机化范围见[任务设计](docs/task-design.md)。

同规模完整 PPO 实测约 29 万样本/秒；RTX PRO 5000 72GB 上达到该保存进度实测约 **3 小时**，其他 GPU 耗时不同。原运行预算更长，附带的是第 12,750 次更新保存的模型；默认配置已将终点设在这里。相同配置用于复现实验设置，不保证跨硬件、依赖版本逐位相同。

| 训练产物 | 用途 |
| --- | --- |
| `outputs/my-tof/policy.npz` | JAX 推理、Crazyflow 评测与 MuJoCo |
| `outputs/my-tof/policy.pt` | 同次导出的 Torch actor/critic 及归一化，用于 Isaac 推理 |
| `outputs/my-tof/checkpoint.msgpack` | 完整 JAX PPO 状态，用于恢复训练 |

查看训练曲线：

```bash
./crazyrl tensorboard --logdir outputs/my-tof --port 6007
```

打开 [localhost:6007](http://localhost:6007)。默认每 10 秒异步写入，横轴为**不乘环境数的策略步数**，训练终点 1,530,000。重点看成功/碰撞、各密度采样、超速近障、动作变化及计算检查，见[指标说明](docs/tensorboard.md)。

查看附带模型的原始训练曲线：

```bash
./crazyrl tensorboard --logdir assets/trained_policies/crazyflow/tensorboard --port 6007
```

附带日志保留模型保存进度之前的原始记录，横轴为总交互样本；新训练使用上面的每环境策略步横轴，不能直接按横轴数值对齐。监控需手动启动，结束后用 `./crazyrl tensorboard --stop --port 6007` 释放端口。

## 4. Crazyflow 评测与 MuJoCo 推理

在新地图运行自己训练的模型，统计 256 个完整首回合：

```bash
./crazyrl evaluate --checkpoint outputs/my-tof/policy.npz --episodes 256 --seed 14001 --map-seed 14001 --output outputs/my-evaluation
```

打开交互 GUI：

```bash
./crazyrl play --checkpoint outputs/my-tof/policy.npz
```

查看仓库附带的已评测模型：

```bash
./crazyrl play --checkpoint assets/trained_policies/crazyflow/policy.npz
```

`R` 重新采样回合，`Backspace` 精确重开，`Space` 暂停，`C` 切换相机，`T` 切换干净/带噪 ToF。右侧显示前方 8×8 深度及左、右、后、下测距。JAX 运行策略与物理，MuJoCo 负责显示。

下面是附带的第 12,750 次更新模型三个真实回合的 MuJoCo 渲染，含两次成功和一次碰撞；视频测距由记录姿态重算用于显示。([MP4](assets/media/crazyflow-mujoco.mp4))

![Crazyflow 模型的三个 MuJoCo 回合](assets/media/crazyflow-mujoco.gif)

## 5. Isaac Sim 配对评测

使用同次训练导出的 PT，自动与仓库中的官方 baseline 比较：

```bash
./crazyrl sim2sim compare --policy outputs/my-tof/policy.pt --num-envs 32 --seed 42 --output outputs/sim2sim/my-tof-seed42
```

评测使用 [`sim2sim/reference/`](sim2sim/reference/) 内冻结的 CrazyRL 原生任务、动力学和资产，保留其默认配置；不载入本训练的地图或奖励。两策略核验初始场景哈希，每环境统计首回合，失败保留在分母。正式结论应重复多个地图种子。

在 Isaac GUI 加载自己的模型：

```bash
./crazyrl sim2sim play --policy outputs/my-tof/policy.pt --gui --num-envs 8
```

加载原始 baseline：

```bash
./crazyrl sim2sim play --policy assets/trained_policies/baseline/model_36825.pt --gui --num-envs 8
```

当前附带 Crazyflow 模型在 RTX PRO 5000 72GB 上训练约 **3.0 小时**，观测到训练进程峰值显存 **1782 MiB（约 1.74 GiB）**。实际评测结果：

| 完整回合评测 | Crazyflow | CrazyRL baseline |
| --- | --- | --- |
| Crazyflow 两张新地图 | 495/512（96.68%） | — |
| Isaac 配对，种子 42–46 | 152/160（95.00%） | 155/160（96.88%） |
| Isaac 新留出，种子 14201–14203 | 91/96（94.79%） | 95/96（98.96%） |

成功率已接近 baseline，但仍有更多碰撞。Baseline 使用 Isaac Lab、26,000 环境和课程，其检查点对应历史日志累计约 **203 小时**；本模型以较小训练规模和较短耗时取得上述结果。Baseline 原始显存与硬件记录不完整，不能据此计算显存节省倍数或作同硬件效率结论。Isaac 共八张共享地图，默认起始障碍间距 1.5 m，成绩不代表最密集课程终点。

下面为同场景的**真实 Isaac 轨迹顶视回放**，含双方成功和 Crazyflow 碰撞案例，非 GUI 录屏。([MP4](assets/media/isaac-paired-rollouts.mp4))

![Isaac 配对评测轨迹回放](assets/media/isaac-paired-rollouts.gif)

部署模型统一位于 [`assets/trained_policies/`](assets/trained_policies/README.md)，包含[本模型训练说明](assets/trained_policies/crazyflow/README.md)与[baseline 来源、配置及曲线](assets/trained_policies/baseline/README.md)。新模型评测后，将同次导出的 `policy.npz`、`policy.pt` 成对替换到 `assets/trained_policies/crazyflow/`；该模型的原始 TensorBoard 曲线随模型保存；其他完整 checkpoint、中间日志和分析记录留在 Git 忽略的 `outputs/`。

Crazyflow 核心沿用 [MIT](LICENSE)；打包的 CrazyRL 参考代码保留 [GPLv3](sim2sim/reference/LICENSE) 与[来源哈希](sim2sim/provenance.json)。[辨识参考资料](docs/crazyflow_experiments_sysid/)保留原许可证。
