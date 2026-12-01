# 配置

[`training.yaml`](training.yaml) 是唯一训练入口：原生 43.4 g `cf21B_500`、RK4、28 张混合密度地图、五组奖励，无课程；奖励为附带约 3 小时模型使用的 `esdf_speed_v1`，默认训练 12,750 次更新、3,133,440,000 次交互。`training` 配置 PPO 与并发，`environment` 配置动力学、观测、动作、奖励和地图；实际配置会随模型保存。

默认未做实机辨识，`model_params_path: null`。原生物理参数位于 [`dynamics/first_principles/params.toml`](dynamics/first_principles/params.toml)；[`vehicle.toml`](vehicle.toml)、[`controller.toml`](controller.toml)、其余动力学和控制表保留用于[参数辨识](../docs/identification.md)。采用实测结果时显式指定 `/outputs/measurements/physical.toml`，姿态控制器读取同一质量/惯量表。

Isaac sim2sim 使用独立且冻结的 CrazyRL 评测配置，不读取这里的训练动力学。
