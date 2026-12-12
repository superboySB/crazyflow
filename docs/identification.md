# cf21B_500 参数辨识

[返回钻缝说明](../README.md) · [原生参数表](../config/dynamics/first_principles/params.toml) · [控制和混控](../zuanfeng/physics.py)

本分支的预训练模型使用标称 43.4 g 的 Crazyflie。更换相机、桨、电池或支架后，可以从离线测量估计新的物理参数，再用同一策略对比两种机体。**没有实测数据时请保留标称值。** 辨识工具只读日志，飞行策略仍只需要 RGB 和 roll、pitch。

## 先用合成数据跑一遍

在本仓库的完整 Git 克隆根目录执行。已有镜像可跳过第一条。

```bash
./gap build
./gap identify check
```

[启动脚本](../scripts/identify.sh) 用 `git archive` 从本地提交 `dcaa066f25f66d4fa97801e1c0b132db5556afab` 读取与 `dani-crazyrl` 相同的 `identify_physics.py`、参数和测试。容器使用 CPU，关闭网络，退出时丢弃旧源码。宿主无需 Python。浅克隆或只同步了源码的目录可能没有该提交，在包含它的本地克隆里执行即可。

正常会看到 `8 passed` 和 `SYNTHETIC`。每次在 `outputs/measurements/check-*` 新建一份示例，终端的 `/data` 对应该目录。可直接对照 CSV 表头、两份样本和以下文件。

| 文件 | 检查内容 |
|---|---|
| `physical.toml` | 飞行日志拟合的推力和偏航反扭矩曲线，旋翼日志拟合的升降速系数 |
| `physical.json` | `synthetic` 标记、逐项参数来源 `provenance`、拟合及留出集误差 `diagnostics` |
| `static-check.toml`、`static-check.json` | 台架单电机曲线及其留出集误差 |

合成日志从已知方程生成，改变激励做验证，误差应接近数值精度。它能检查软件流程，无法证明实机预测精度。

## 准备实机测量

```bash
./gap identify init
```

默认在 `outputs/measurements` 建立 `measurements.toml` 和三对空 CSV，保留已有文件。多架飞机可为每条命令加同一个 `--directory outputs/my-drone`。每对 `*_train.csv` 用于拟合，`*_valid.csv` 放另一次独立记录。复制同一段数据无法检验泛化。保存原始时间戳、固件版本、装机配置和电压，先核实轴向、偏置、单位与多路时间同步。

### 1. 填写装机质量、质心惯量和力臂

按最终装机称量，在 `[measurements]` 填入 `mass`（kg）、质心处机体系对称正定矩阵 `J`（3 × 3，kg·m²）和 `L`（m）。本分支的 X 构型用 **电机到机体轴的垂直距离**，例如标称对角臂长 50 mm 除以 √2 得 35.355 mm。确认这三项测量后，将表头的 `confirmed_measurements` 改为 `true`。其余未测量项留空，导出时继承固定版本的原生表，并标明来源。

双线摆可辅助测量单轴惯量。以下数据只演示单位，`--spacing` 为两线全间距，`--length` 为单线长度，`--period` 为多周期平均周期，按 kg、m、s 输入。

```bash
./gap identify inertia --suspended-mass 0.0434 --spacing 0.08 --length 0.4 --period 1.0
```

示例输出约 4.314 × 10⁻⁵ kg·m²。悬挂质量包含夹具，使用 `--fixture-inertia` 扣除夹具惯量，偏心时配合 `--offset` 与 `--drone-mass`。三个轴需分别测量。非对称载荷还应核实惯性积。

### 2. 选择有测量依据的拟合方式

**飞行日志**使用 `flight_train.csv`、`flight_valid.csv`。时间单位为秒，严格递增。四路 `rpm1…rpm4` 与混控矩阵的四列同序，填实际机械转速（转/分）。PWM、归一化指令、电气 eRPM、无效值 65535 都不能直接填入。机体系为前、左、上。角速度和角加速度分别用 rad/s、rad/s²。将 IMU 比力修正到质心，水平静止时 `specific_force_z` 约为 +9.81 m/s²。若 r 从质心指向 IMU，修正公式为

`f_COM = f_IMU − α × r − ω × (ω × r)`。

选取包含总推力变化和正反偏航激励的记录。只有确认片段中阻力、其他外力和额外偏航力矩可以忽略时，才使用以下命令。

```bash
./gap identify flight --negligible-drag
```

它按四个旋翼共用一条二次曲线拟合推力和反扭矩。偏航拟合使用测得的 J 和表中的 `prop_inertia`，平衡旋向下公共常数项不可观测，固定为零。

**旋翼响应**另需 `rotor_train.csv`、`rotor_valid.csv`。按电机编号 1–4 记录时间、实际执行的目标机械 RPM 和实测 RPM。先标定驱动与目标 RPM 的映射，按执行时刻对齐。每个采样区间采用左端目标值，升速和降速各需至少 10 个偏差超过 50 RPM 的有效区间。下列命令会同时重读飞行日志和旋翼日志，重新写入 `physical.toml` 和 `physical.json`，无需先跑 `flight`。

```bash
./gap identify rotor --negligible-drag
```

**可选台架交叉检查**使用 `static_train.csv`、`static_valid.csv`，每行对应单电机稳态机械 RPM、推力（N）、反扭矩大小（N·m）。没有测扭矩就删除 `torque_nm` 整列。此命令独立写入 `static-check.*`，保留飞行拟合结果。

```bash
./gap identify static
```

## 检查结果并临时换表

先检查 JSON 的 `synthetic` 为 `false`，逐项核对 `provenance` 中的实测、拟合和继承项。查看转速覆盖范围、条件数、留出总推力误差（N）、偏航扭矩误差（N·m）和旋翼单步转速误差（RPM）。若误差随电压、转速或电机编号系统性变化，先检查数据同步和共享曲线假设。

只有姿态和角速度时，无法据此恢复四路机械 RPM 曲线。原生 `drag_matrix` 也需要另外测量。离线可利用参考速度和加速度，按 `m Rᵀ(a − g) − [0, 0, ΣF] = D Rᵀ v_air` 在多个方向和速度下验证，其中 R 将机体系旋转到世界系，`v_air` 为相对空气的世界系速度，D 应为负半定矩阵。旧分支的 `so_rpy_rotor_drag` 将闭环控制和时滞合在一起，不能直接把其结果写入原生 RPM 模型。

下列两次评估使用相同种子和批量。第二次只在容器内把候选表只读挂载到参数路径，退出即恢复。将 `--domain 0` 改为 `--domain 1` 可进一步比较标准扰动下的表现。

```bash
./gap evaluate --camera mujoco --domain 0 --episodes 4 --batch 4 --seed 71
f=outputs/measurements/physical.toml
docker run --rm --init --network=none --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e JAX_PLATFORMS=cpu -e PYTHONDONTWRITEBYTECODE=1 \
  -w /work -v "$PWD:/work:ro" \
  --mount "type=bind,src=$PWD/$f,dst=/work/config/dynamics/first_principles/params.toml,readonly" \
  "${GAP_IMAGE:-crazyflow:dani-zuanfeng}" python -m zuanfeng.evaluate \
  --camera mujoco --domain 0 --episodes 4 --batch 4 --seed 71
```

需要长期替换时，在单独工作副本中将验证过的 `[cf21B_500]` 参数写入 [原生参数表](../config/dynamics/first_principles/params.toml)，保留全局重力配置，重新启动训练和评估。当前混控用标量 `L`、共享曲线和可逆分配矩阵。拟合不会自动调整 [控制器](../zuanfeng/physics.py) 的推力上限或增益、[轨迹参考](../zuanfeng/reference.py) 的标称参数、碰撞盒和相机标定。质量变化时核对悬停油门 `physics.HOVER` 和独立 [NumPy 推理](../zuanfeng/deploy.py) 的 `_NEUTRAL`，再验证动作一致性。已有权重的原始成绩只适用于原始配置。
