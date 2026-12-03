# 配置

[`training.yaml`](training.yaml) 是唯一训练入口，采用单 GPU 异步 APPO。原生 43.4 g `cf21B_500`、RK4、28 张混合密度地图、五组奖励和无课程设置保持；奖励为历史 Crazyflow PPO baseline 使用的 `esdf_speed_v1`。默认目标为 **3,250 次已接受更新、798,720,000 条新轨迹样本**，即每环境 390,000 策略步。`max_transitions=3133440000` 保留可延长至历史 12,750 轮的名义已接受样本上限；被拒绝的轨迹仍消耗真实采样，实际采样数另记，不受该名义上限精确限制。`training` 配置 APPO、V-trace 与队列，`environment` 配置动力学、观测、动作、奖励和地图；实际配置会随模型保存。

每个 trial 的采样与学习共享同一张 GPU，`CRAZYFLOW_GPU_ID` 选择这张卡。队列容量默认 1，最大策略版本差 2，V-trace 的 rho/c 上限均为 1，trace lambda 为 1（与 UniLab 实际递推一致）。`appo_replay_segments=1` 为默认；可选 2 保留两段版本有效轨迹，恢复时清空 staging。历史 `gae_lambda` 不再参与 APPO。GPU4/7 分别完成独立 K1 试验及 3000→3250 轮续训；附带 [APPO](../assets/trained_policies/appo/README.md)冻结 GPU4 λ=1/K1，实际采样包含一次拒绝，为 798,965,760 条 / 390,120 步每环境。K2 在单 GPU7 运行 132 次更新后按预设显存条件停止并保存，未采纳为默认；短试验不提供最终学习效果结论。

默认未做实机辨识，`model_params_path: null`。原生物理参数位于 [`dynamics/first_principles/params.toml`](dynamics/first_principles/params.toml)；[`vehicle.toml`](vehicle.toml)、[`controller.toml`](controller.toml)、其余动力学和控制表保留用于[参数辨识](../docs/identification.md)。采用实测结果时显式指定 `/outputs/measurements/physical.toml`，姿态控制器读取同一质量/惯量表。

Isaac sim2sim 使用独立且冻结的 CrazyRL 评测配置，不读取这里的训练动力学。
