# 为装机后的 Crazyflie 辨识动力学

[回到训练与评测](../README.md) · [标称参数表](../config/dynamics/first_principles/params.toml) · [拟合代码](../crazyflow/identify_physics.py) · [动力学方程](../crazyflow/dynamics/first_principles/dynamics.py) · [角速度控制与混控](../crazyflow/physics.py)

复现随仓库发布的结果时使用标称 **43.4 g 的 cf21B_500**。更换镜头、电池、桨或支架后，可以另外生成与原生表格式相同的候选文件。全过程离线运行，只需主文档中的 Docker 环境。没有硬件日志也可以先做第一步。

## 1. 用合成记录跑通流程

在仓库根目录执行

```bash
./rgb-yopo python -m crazyflow.identify_physics check
```

每次在 `outputs/measurements/check-*` 新建一组 CSV、一份测量表和两对 TOML、JSON。看到 `SYNTHETIC check passed` 表示以已知参数生成了两组不同激励，完成了拟合和留出验证，并从导出的表中恢复了原参数。合成数据没有硬件噪声，误差应接近浮点精度。这个检查只能验证软件链路。

| 文件 | 核对内容 |
| --- | --- |
| `physical.toml` | `[cf21B_500]` 下的机体、推力、偏航反扭矩、转速响应和阻力 |
| `physical.json` | `synthetic` 标记、逐项来源 `provenance`、诊断 `diagnostics` |
| `static-check.toml` 和 `static-check.json` | 独立台架曲线与验证误差，单独保存 |

## 2. 建立实测模板

```bash
./rgb-yopo python -m crazyflow.identify_physics init
```

默认在 `outputs/measurements/` 创建缺失的模板，已有文件原样保留。多架飞机可给 `init` 和后续拟合命令都加 `--directory outputs/my-drone`。只填所用路线的日志。各组 `*_train.csv` 用于拟合，`*_valid.csv` 放**另一次独立记录**，建议改变激励时序和幅值，覆盖预计拍摄时的工况。脚本会拒绝完全相同的两份数据。不要把同一段飞行的相邻采样点打散分成两份。

在 `measurements.toml` 的 `[measurements]` 栏填写最终装机数据。确认后，将文件开头的 `confirmed_measurements` 改为 `true`。

| 字段 | 单位和测法 |
| --- | --- |
| `mass` | 装好相机、桨和电池再称量，单位 kg |
| `J` | 质心处、机体系表达的对称正定 3 × 3 惯量矩阵，单位 kg·m² |
| `L` | X 构型下电机到机体轴的垂直距离，单位 m。标称对角臂长 50 mm 对应 0.05 / √2 |
| 可选 `prop_inertia` | 一只桨和随动转子绕轴的总惯量，四路共用，单位 kg·m² |
| 可选 `thrust_min` 和 `thrust_max` | 单电机可用推力范围，单位 N。检查单电机悬停推力 `mass × 9.81 / 4` 落在范围内并有余量 |
| 可选 `drag_matrix` | 机体系对称负半定阻力矩阵，单位 N/(m/s)。已有独立测量时可写入，否则可用第 4 步的 `--drag` |

可用双线摆辅助估计绕单轴的惯量。下例以 kg、m、s 输入含夹具总重、两线**全间距**、线长和多周期测得的平均小角度周期，示例结果约 4.314 × 10⁻⁵ kg·m²。

```bash
./rgb-yopo python -m crazyflow.identify_physics inertia \
  --suspended-mass 0.0434 --spacing 0.08 --length 0.4 --period 1.0
```

用 `--fixture-inertia` 扣掉同轴夹具惯量。悬挂轴偏离质心时，加入偏距 `--offset` 和去掉夹具的 `--drone-mass`。三个轴需分别测量，偏心安装还要核对惯性积。

## 3. 统一时序和坐标

- 按模板列名写逗号分隔的数值。时间单位为秒，按采样时刻严格递增，单电机记录分路检查。校正时间偏移、IMU 零偏和量程，保留原始日志、机型配置、固件版本与电压记录。
- 机体系 FLU 为前、左、上。`rpm1…rpm4` 按参数表 `mixing_matrix` 的四列排列，均填机械转速（转/分）。电气转速须先按实际极对数换算。PWM、DShot、归一化油门和无效值 65535 不能作为机械 RPM。只有姿态与角速度时无法辨识整套曲线。
- `omega_x/y/z` 和 `alpha_x/y/z` 是机体系角速度和角加速度，单位 rad/s 和 rad/s²。对角速度求导前先处理噪声，并核对滤波延迟。
- `specific_force_x/y/z` 为质心处机体系比力，单位 m/s²。水平静止时 z 分量约为 +9.81。若向量 `r` 从质心指向 IMU，按 `f_COM = f_IMU − α × r − ω × (ω × r)` 修正。

## 4. 按日志选择拟合路线

### 用飞行日志拟合推力和偏航反扭矩

准备 `flight_train.csv` 和 `flight_valid.csv`，包括四路转速、质心比力 z 分量、三轴角速度和角加速度。总转速和正反偏航差动都要有变化。仅当选用的片段可忽略平移阻力、额外外力和外加偏航力矩时，才能确认 `--negligible-drag`。

```bash
./rgb-yopo python -m crazyflow.identify_physics flight --negligible-drag
```

四个旋翼共用一条二次推力曲线和一条二次反扭矩曲线，系数按常数、一次、二次排列。总推力用 `mass × specific_force_z` 估计。偏航力矩由刚体转动方程扣除旋翼角动量变化得到。平衡旋向下公共力矩常数项不可观测，飞行拟合将它固定为零。

### 同时辨识旋翼升降速

再准备 `rotor_train.csv` 和 `rotor_valid.csv`。每行记录时间、编号 1–4、实际执行的目标机械转速 `target_rpm` 和实测转速 `actual_rpm`，先独立标定驱动指令到目标转速的映射。每个区间使用左端目标转速。两份日志都要有至少 10 个升速和 10 个降速区间，目标与实测转速差的绝对值需超过 50 RPM。

```bash
./rgb-yopo python -m crazyflow.identify_physics rotor --negligible-drag
```

该命令重新读取飞行和旋翼记录，一次写出 `physical.toml` 和 `physical.json`，无需先运行 `flight`。转速变化率为 `a × (目标 − 实测) + b × (目标² − 实测²)`。表中的四个系数依次为升速 a、b 和降速 a、b。

### 加入平移阻力

额外准备 `drag_train.csv` 和 `drag_valid.csv`，包含四路转速、三轴质心比力和三轴机体系空速 `air_vx/vy/vz`。空速是飞机相对空气的速度。若有世界系速度和风速，先相减再旋转到机体系。各轴需要覆盖多个速度和方向。

```bash
./rgb-yopo python -m crazyflow.identify_physics rotor --negligible-drag --drag
```

也可给 `flight` 添加 `--drag`。低阻力飞行片段先用于拟合推力，然后在单独的有空速记录上按 `mass × f_COM − [0, 0, Σ推力] = D × v_air` 估计 D 的三个对角元。该步骤假设三个轴解耦。若拟合出正阻尼系数，先核实速度方向、推力曲线和时间同步。不要同时在测量表内填写 `drag_matrix`。

### 用台架独立交叉检查

`static_train.csv` 和 `static_valid.csv` 每行记录电机编号、稳态机械 RPM、单电机推力 N 和反扭矩大小 N·m。没有测扭矩时，从两份表都删掉 `torque_nm` 整列。

```bash
./rgb-yopo python -m crazyflow.identify_physics static
```

本命令只写 `static-check.*`。比较两组曲线时限定在共同覆盖的 RPM 区间内。若误差随电压或电机编号系统性改变，需要重新检查四路共用曲线的假设。

## 5. 检查留出误差，临时换表

`flight` 和 `rotor` 每次从标称参数表和当前输入重新生成同名 `physical.*`。保留所需的原始记录与配置。检查 JSON 中 `synthetic` 为 `false`，逐项核对 `measured`、`fit from …` 与 `inherited`。留意转速覆盖范围和条件数，并检查以下留出误差。

| 字段 | 单位和解释 |
| --- | --- |
| `validation_thrust_rmse_n` | N，飞行记录为总推力，台架为单电机推力 |
| `validation_torque_rmse_nm` | N·m，飞行为扣除旋翼角动量项的偏航反扭矩，台架为单电机反扭矩大小 |
| `validation_one_step_rmse_rpm` | RPM，旋翼响应的单步预测误差 |
| `validation_force_rmse_n_xyz` | N，机体系 x、y、z 三轴的阻力预测误差 |

检查候选表实际加载的质量、单电机推力上下限和悬停转速。

```bash
CRAZYFLOW_PARAMS=outputs/measurements/physical.toml ./rgb-yopo python -c \
 'from crazyflow import physics as p; print(p.MASS, p.MIN_N, p.MAX_N, float(p.rpm(p.MASS*9.81/4)))'
```

复用主文档中的训练或评测命令，在 `./rgb-yopo` 前加同样的 `CRAZYFLOW_PARAMS=outputs/measurements/physical.toml`。保持权重、场景和种子固定，分别用标称表和候选表评测。去掉环境变量即可恢复标称参数。改表会同时影响仿真动力学和依赖参数的混控换算。控制增益、执行器固件映射、传感器延迟及相机标定需要另外验证。单步拟合通过后，还需用未参与拟合的完整飞行记录检验多步预测和闭环表现。
