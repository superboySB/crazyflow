# PX4 v1.18.0 固件闭环复核

[实验首页](../README.md) · [双固件与 CTBR 视频](../release/videos/sitl.mp4) · [权重核验](official.md) · [官方固件记录](../release/sitl/official/) · [自训固件记录](../release/sitl/trained/) · [构建脚本](../firmware/build)

每次飞行都启动真实的 Linux PX4 SITL 进程。Crazyflow 只负责机体和仿真时间。PX4 内的 [mc_raptor](https://github.com/PX4/PX4-Autopilot/blob/935addf1d6bec6e955b155494a52e7eb4b750eb3/src/modules/mc_raptor/mc_raptor.cpp) 读取完整状态与目标，执行编进二进制的 GRU，发布四路电机命令。Python 按采样时间配对这条消息并将它送回 Crazyflow。对同一批记录状态的 JAX 复算在飞行结束后进行。

**100 Hz 标称八字**中，原始策略三维 RMS 误差为 [15.285 cm](../release/sitl/official/test.json)，主选权重 `random-43` 为 [0.363 cm](../release/sitl/trained/test.json)，最大瞬时位置误差分别为 22.957 和 0.703 cm。主选权重的四路命令平均总变差从 0.0351 增至 0.0718 s⁻¹。这个对照只覆盖指定机体和标称任务，标称轨迹也参与了训练时的验证评分。

![两套固件的轨迹、跟踪误差、四个电机通道与动作复算误差](../release/sitl/trained/control.png)

图中上排为计分两圈的水平轨迹和三维误差，中排为第一圈 PX4 归一化电机指令，底部每根柱统计 250 ms 内四个通道的最大绝对复算误差。柱高按百万分之一为单位。电机图放大了工作区间，左右共享纵轴。

![五种固件工况的跟踪精度与电机命令总变差](../release/sitl/trained/rates.png)

第二张图横轴均为对数刻度，越靠左数值越小。上三行改变每秒求动作的次数，GRU 主状态始终每秒更新 100 次。下两行将升速、降速系数同时乘以 0.5 或 1.6，保持推力曲线、质量和转速范围不变。所有工况共用同一条标称八字和初始姿态。

### 为什么要检查电机指令

两套固件使用完全相同的输入、输出与时钟约定。下表列 6–18 s 内任一通道单次更新的最大绝对变化量，1 表示整个命令区间。最后一列为主选固件和 JAX 在整段相同状态记录上逐步复算后，网络顺序动作的最大绝对差。

| 控制频率 | 电机响应系数 | 官方单步峰值 | 主选单步峰值 | 主选复算最大差 |
|---:|---:|---:|---:|---:|
| 100 Hz | 1.0× | [0.00084](../release/sitl/official/test.json) | [0.01509](../release/sitl/trained/test.json) | 1.49 × 10⁻⁵ |
| 400 Hz | 1.0× | [0.00171](../release/sitl/official/test400.json) | [0.37016](../release/sitl/trained/test400.json) | 4.43 × 10⁻⁶ |
| 500 Hz | 1.0× | [0.00177](../release/sitl/official/test500.json) | [0.38926](../release/sitl/trained/test500.json) | 2.89 × 10⁻⁶ |
| 100 Hz | 0.5× | [0.00107](../release/sitl/official/motor-0.5.json) | [0.07881](../release/sitl/trained/motor-0.5.json) | 3.58 × 10⁻⁶ |
| 100 Hz | 1.6× | [0.00089](../release/sitl/official/motor-1.6.json) | [0.09999](../release/sitl/trained/motor-1.6.json) | 4.62 × 10⁻⁶ |

主选策略在 500 Hz 的跟踪误差升至 3.651 cm，电机命令每秒总变差增至 10.741，明显高于 100 Hz。初次重复实验建议先看 100 Hz 和上图的电机波形，再看第 5 节的高频专项。第 6 节另列快速八字中的两次失败。每个条件仅一次确定性仿真，数值不代表实际飞行振动、能耗或可靠性。

## 1. 从干净检出开始

使用启用 BuildKit 的 Linux x86-64 Docker Engine，在本分支仓库根目录运行。宿主机只用 Docker 和常规 shell 工具。首次构建需要访问镜像源、软件仓库和 GitHub。以下流程只使用 CPU。

```bash
CF_DEVICE=cpu ./dani setup
./dani test firmware/test_sitl.py
./firmware/reproduce
```

第二行离线核对仓库内的记录、模型摘要和采样顺序，用 SciPy 从机体四元数重建姿态，再用独立 NumPy 前向重放动作。第三行[重新编译并实际执行](../firmware/reproduce)四套固件。官方和主选模型各六次闭环，另对减振模型执行三次复核，对延迟专项模型执行两次。新产物在 `outputs/px4/{official,trained,hf,lag}/` 和 `outputs/px4/{control,rates}.png`。已有的 `release/` 保持只读。编译默认使用六个并发任务，内存较少时可执行 `JOBS=2 ./firmware/reproduce`。

### 分开执行

只复现官方或自训的 100 Hz 主结果时，选取相应的两行即可。自训示例中的 `release/selected.npz` 可换成新训练得到的同结构模型。构建和验证时要指定同一份 NPZ。

```bash
export CF_DEVICE=cpu
./firmware/build
./dani python -m firmware.verify

./firmware/build release/selected.npz
./dani python -m firmware.verify --binary outputs/px4/trained/px4 --model release/selected.npz
```

要在自己的 Python 驱动中使用固件，可直接调用同一入口。在容器里执行以下最小例子，最后一行是当次实际收到的四路 PX4 命令。

```bash
CF_DEVICE=cpu ./dani python -c 'from firmware import Sitl
from raptor.loop import external
with Sitl("outputs/px4/official/px4", hz=100) as px4:
    flight = external(None, native_state=px4.native_state, seconds=18, hz=100, physics=2000)
    print(flight["pos"].shape)
    print(px4.last.motors)'
```

每次验证默认在可执行文件旁写入 `test.json` 和 `trace.npz`。可用这些命令追加工况，或从两份新记录重新绘图。

```bash
export CF_DEVICE=cpu
./dani python -m firmware.verify --hz 400 --summary-only --out outputs/px4/official/test400.json
./dani python -m firmware.verify --response 0.5 --summary-only --out outputs/px4/official/motor-0.5.json
./dani python -m firmware.chart --root outputs/px4 --rates outputs/px4/rates.png
./dani python -m raptor.media.sitl --input release --firmware outputs/px4 --out outputs/videos/sitl.mp4
```

`--physics` 必须能被 `--hz` 整除。默认用 2,000 Hz 物理时钟，支持 100、200、400、500 Hz 控制。`--mass` 和 `--response` 分别缩放总质量和全部四项电机动力学系数。

## 2. 哪段代码在执行

```mermaid
flowchart LR
  P["Crazyflow · cf21B_500<br/>刚体和旋翼动力学"] --> X["位置、姿态、速度、角速度"]
  T["八字目标位置和速度"] --> S["本地 Unix socketpair"]
  X --> S
  subgraph F["PX4 POSIX SITL 进程"]
    B["cf_raptor<br/>ENU / FLU → NED / FRD"] --> U["uORB 状态与目标"]
    U --> R["mc_raptor::Run<br/>误差裁剪与动作历史"]
    R --> G["RLtools<br/>22 → 16 → GRU 16 → 4"]
    G --> A["actuator_motors"]
  end
  S --> B
  A --> M["配对时间戳<br/>还原 Crazyflie 电机顺序"]
  M --> P
```

- [编译阶段](../firmware/compile.sh)检出 PX4 `935addf1d6bec6e955b155494a52e7eb4b750eb3`，按 gitlink 获取 [RLtools](https://github.com/rl-tools/rl-tools/tree/15940da2a8334d7532c4a5650ee4e09526206414)、[PX4 权重](https://github.com/rl-tools/px4-blob/tree/bc6683a9a2cff29bede2add18c0d7e3ac0cc9c27)、libevents 和 heatshrink。源码和构建缓存都在 `outputs/px4/real/`。
- [外部模块](../firmware/src/cf_raptor/CMakeLists.txt)仅允许 POSIX SITL，原样使用上游 `mc_raptor.cpp` 和 `mc_raptor.hpp`，定义 `MC_RAPTOR_EMBED_POLICY`。官方模式直接使用已核对 SHA-256 的原始 `policy.h`。自训模式通过 [prepare.py](../firmware/prepare.py) 替换构建副本内的九组 FP32 张量，保留网络结构，独立生成启动自测目标。正常启动无需挂载外部策略文件。
- [启动脚本](../firmware/rc.sitl)运行 PX4 参数命令、启动 `mc_raptor`，最后输出固件计数器并退出。精简板级配置不启动 Commander、EKF、Gazebo、MAVLink 或设备驱动。桥接模块在本地响应模式注册请求，直接提供仿真真值。无解锁过程、硬件连接或刷写步骤。
- [闭环入口](../firmware/__init__.py)的 `native_state` 发送位置、xyzw 四元数、速度、机体系角速度和目标。[桥接代码](../firmware/src/cf_raptor/bridge.cpp)最后发布 `vehicle_angular_velocity` 以触发 PX4 工作队列，检查返回的 `raptor_input` 已激活，并且其 `timestamp_sample` 与 `actuator_motors` 都匹配本次请求。每步使用固件回读值 `2 * motors[[0,3,1,2]] - 1`，按 [机体上下限](../raptor/plant.py) 转成机械 RPM 命令，保留旋翼动态响应。
- 主 GRU 按 100 Hz 提交隐藏状态。400 Hz 时每四次提交一次，其余三次使用临时副本。输入包含本次更新区间的历史动作均值。[上游时钟实现](https://github.com/rl-tools/rl-tools/blob/15940da2a8334d7532c4a5650ee4e09526206414/include/rl_tools/inference/executor/operations_generic.h)使用 `IMU_GYRO_RATEMAX / 100` 的强制同步比。测量使用仿真时间。PX4 读取的宿主墙钟可能快慢不均，`wall_clock_timing_warnings` 保存对应告警数。该测试无法证明实时调度、状态估计、容错或实机安全性。

## 3. 怎样检查结果

[验证程序](../firmware/verify.py)依次执行下面三类检查。

1. 固件启动时执行上游两组各五步自测。随后 `Sitl.step(obs)` 直接调用固件内单步策略，以 PX4 TAR 中的两条 500 步序列核对 4,000 个未裁剪输出，并检查截断和电机重排。官方对 TAR 的最大绝对差为 9.54 × 10⁻⁷。自训权重使用本身的 JAX 输出作为参照。
2. `Sitl.native(obs)` 用相对误差构造等价零目标，刻意输入两种相反的历史动作，各重放 64 步大姿态与超限误差。每次重置后结果应逐位一致，证明历史由原生模块管理。这个入口与直接给定全部 22 维输入的 `step` 分开测试。
3. `Sitl.native_state` 用完整状态和真实目标闭环飞行，最长 18 s。前 6 s 悬停并平滑入轨，从第 6 s 起计两圈。完成的 100 Hz 记录共 1,800 步。固件计数器额外包含 128 步探针和两次非激活复位，因此看到 1,930 次回调。JAX 复算使用记录状态和固件报告的动作历史，检查逐步绝对差不超过 10⁻⁴。

`rms_3d_m` 使用计分段的全部控制样本，`rms_3d_100hz_m` 按 100 Hz 取样以便与[批量评测](protocol.md)比较。两次闭环各自依赖前一步动作，浮点舍入、坐标转换和 GRU 的数值差异可随时间累积。故逐帧对同样状态复算动作，比比较两条长轨迹的逐位一致性更适合检查移植。

`mean_tv_per_s` 统计计分段四个电机归一化命令的绝对变化量之和，再除以 4 和 12 秒。首项包括进入 6.00 s 的那一步。两次控制之间命令保持不变，因而对全部控制样本求和即可。`peak_motor_change` 是其中单电机单步最大变化。两项都描述命令，实际转速受电机动态滤波。

每份 JSON 保存构建版本、模型和二进制摘要、核验误差及固件日志片段。两份 100 Hz 记录另含 [官方轨迹](../release/sitl/official/trace.npz)与[自训轨迹](../release/sitl/trained/trace.npz)。`time` 为仿真秒数，`uorb_sample_us` 为 PX4 单调时钟，`actuator_motors` 为 PX4 顺序的归一化命令，`action` 为还原到网络顺序并限幅的动作，`rpm` 为控制前实际转速。不同运行的墙钟时间戳、性能计数及二进制构建标识可能不同。功能复核请比较张量摘要、数值误差和轨迹统计。

## 4. 将导出的 C++ 头文件加入交叉检查

```bash
export CF_DEVICE=cpu
./dani export --model release/selected.npz --out outputs/policy.hpp
./firmware/build release/selected.npz outputs/policy.hpp
./dani python -m firmware.verify --binary outputs/px4/trained/px4 --model release/selected.npz
```

额外头文件仅替换直接输入路径 `Sitl.step` 的计算，JSON 的 `direct.backend` 将变为 `policy.hpp`。完整闭环仍由 PX4 的 RLtools 执行同一 NPZ 权重。重新运行不带第二个参数的构建命令即可恢复默认配置。

## 5. 单独复核高频减振模型

[减振模型](../release/stability/actor.npz)单独编入 `outputs/px4/hf/px4`，主选和官方固件均保留。[独立验证](../release/stability/selection.json)选中 `hf-89`。三次原生闭环保持同一标称轨迹，在不同调用频率下直接执行网络，不加外部滤波。

| 频率 | 主选 RMS | 高频专项 RMS | 主选 TV/s | 高频专项 TV/s | 高频专项单步峰值 |
|---:|---:|---:|---:|---:|---:|
| [100 Hz](../release/sitl/hf/test.json) | 0.363 cm | 0.487 cm | 0.0718 | 0.0485 | 0.00564 |
| [400 Hz](../release/sitl/hf/test400.json) | 3.400 cm | 0.479 cm | 9.4612 | 0.1685 | 0.00569 |
| [500 Hz](../release/sitl/hf/test500.json) | 3.651 cm | 0.479 cm | 10.7412 | 0.1807 | 0.00541 |

在 500 Hz 下，高频专项把平均命令总变差降至主选模型的约 1.68%，跟踪误差也下降。100 Hz 下主选模型的跟踪误差仍小约 0.12 cm。两个模型分别来自不同种子，专项模型还接受了额外训练，差异不能全部归于一项损失。三组固件动作与 JAX 的最大绝对差均低于 6.56 × 10⁻⁷。

```bash
export CF_DEVICE=cpu
PX4_SLOT=hf ./firmware/build release/stability/actor.npz
./dani python -m firmware.verify --binary outputs/px4/hf/px4 --model release/stability/actor.npz --summary-only
for hz in 400 500
do
    ./dani python -m firmware.verify --binary outputs/px4/hf/px4 --model release/stability/actor.npz \
        --summary-only --hz "$hz" --out "outputs/px4/hf/test$hz.json"
done
```

## 6. 快速八字与失稳记录

保持 100 Hz 控制、2,000 Hz 物理时钟、标称机体和零延时。将周期从 6 s 缩到 4 s，水平半幅从 1 与 0.5 m 增至 1.28 与 0.64 m。前 6 s 仍悬停并平滑入轨，此后应完成三圈。另编译[由长延迟验证评分选出的权重](../release/lag.npz)，实测其标称与快速工况。

| 固件和轨迹 | 首次失败时刻 | 首个缺失的 100 Hz 样本 | 缺失计分点 | 三维 RMS | 含失败惩罚 |
|---|---:|---:|---:|---:|---:|
| [官方 · 快速](../release/sitl/official/fast.json) | 8.913 s | 8.92 s | 908 | — | 92.41 cm |
| [主选 · 快速](../release/sitl/trained/fast.json) | 6.288 s | 6.29 s | 1,171 | — | 99.48 cm |
| [延迟专项 · 快速](../release/sitl/lag/fast.json) | 完成 | — | 0 | 14.74 cm | 14.74 cm |
| [延迟专项 · 标称](../release/sitl/lag/test.json) | 完成 | — | 0 | 3.88 cm | 3.88 cm |

两次失败均由三维位置误差达到 1 m 触发。[仿真循环](../raptor/loop.py)每个物理步检查位置误差、高度、角速度、倾角和有限性，按照[统一判据](protocol.md)记录首次越界并终止后续控制。失稳时完整轨迹 RMS 和 TV 留空。惩罚项保留有效计分点的实际平方误差，将缺失点各计 1 m²，再对全部 1,200 点取均值并开方。这一项只改变了轨迹，无法单独判断训练时延对泛化的因果影响。

已构建前两套固件后，可以这样单独复核。

```bash
export CF_DEVICE=cpu
PX4_SLOT=lag ./firmware/build release/lag.npz
./dani python -m firmware.verify --binary outputs/px4/lag/px4 --model release/lag.npz --summary-only
for variant in official trained lag
do
    case "$variant" in
        official) model=release/official/raptor.npz ;;
        trained) model=release/selected.npz ;;
        lag) model=release/lag.npz ;;
    esac
    ./dani python -m firmware.verify --binary "outputs/px4/$variant/px4" --model "$model" \
        --period 4 --radius 1.28 --summary-only --out "outputs/px4/$variant/fast.json"
done
```
