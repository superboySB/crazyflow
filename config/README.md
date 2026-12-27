# cf21B_500 机体与控制器参数

[机体物理表](vehicle.toml) 下文记为 V，[控制器表](controller.toml) 记为 C。CTBR 基线使用总推力与机体系角速度指令。RAPTOR 和各版 JAX 策略直接给出四路电机动作，映射到 V 表的机械 RPM 范围，不使用 C 表的姿态和混控增益。Crazyflow 的 `body_rate2force_torque` 使用 C 的 `[attitude]` 参数表，`force_torque2rotor_vel` 使用 `[force_torque]`。训练与评测入口见[任务手册](../README.md)。

`vehicle.toml` 的 `[cf21B_500]` 包含 12 个官方物理字段；`J_inv` 由 J 计算，不单独配置。质量用 kg，J 用 kg·m²，L 用 m，推力边界为**单电机** N。`rpm2thrust`、`rpm2torque` 系数依次为常数、一次、二次项，输入为机械 RPM，不能用 PWM 或电气 eRPM 代替。

`controller.toml` 的 `[attitude]` 保存姿态反馈、角速度反馈、积分/微分及边界；`[force_torque]` 保存分配用的力臂、曲线、混控与推力边界。它们是控制器自身采用的参数，与飞机物理值分别保存；物理拟合不会自动同步控制器。当前没有控制器增益自动辨识，也没有把总推力 N 自动校准成真实固件驱动。

显式替换物理导出表或控制器表：

```bash
./dani train --out outputs/refit --model-params outputs/measurements/physical.toml
CF_DEVICE=cpu ./dani evaluate --model outputs/refit/best.npz --model-params outputs/measurements/physical.toml --controller-params config/controller.toml --out outputs/recheck
```

默认两份表由官方加载函数导出，逐字段值相同。以后填写实测值时保留独立验证与来源，流程见[实物参数辨识](../docs/identification.md)。不能只按质量比例缩放 J，也不能把 `so_rpy` 闭环系数放进第一性原理表。

## 辨识覆盖范围

| 量或配置 | 所需测量 | 当前工具覆盖 | 填写位置 |
| --- | --- | --- | --- |
| 质量、质心、力臂、J | 最终装机称重、几何/平衡、摆测或可信 CAD | `inertia` 计算悬挂轴惯量；其它值人工测量与确认，不自动识别全部 J | `measurements.toml` 后导出物理表 |
| 推力与反扭矩曲线 | 可信机械 RPM、质心比力/角加速度、已测质量/J；或台架推力/扭矩 | `flight --negligible-drag` 或 `static` 拟合公共曲线，报告验证与各路残差 | `physical.toml` 的 `rpm2thrust/rpm2torque` |
| 旋翼升降速 | 校准的目标/实际机械 RPM、时间对齐与独立验证 | `rotor --negligible-drag` 拟合升/降速一次、二次系数 | `physical.toml` 的 `rotor_dyn_coef` |
| 第一性原理阻力 | 平移参考、姿态、可信 RPM/推力模型与方向/速度激励 | 当前不自动拟合该物理模型阻力，默认值为继承假设 | `vehicle.toml` 的 `drag_matrix`，需另行物理验证 |
| 简化闭环阻力与姿态响应 | 离线三维位置、姿态、姿态/总推力指令、实测质量 | `drag` 拟合两项机体系阻力、总推力比例/滞后及二阶姿态系数 | 单独闭环 TOML，**不能覆盖第一性原理 vehicle/controller** |
| 控制器增益及 N→实机驱动映射 | 固件配置、响应/饱和测量、独立完整飞行 | 导出官方模板；没有自动调增益或标定驱动 | `controller.toml` 及独立实机执行接口 |

`./dani identify check` 与 `drag-check` 使用明确标记的合成样例；合成验证不能证明实物已辨识。[统一辨识手册](../docs/identification.md)和[示例数据说明](../examples/identification/README.md)解释所需观测与范围。
