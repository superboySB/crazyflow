# 钻缝任务和方法依据

[回到复现步骤](../README.md) · [对照实验](https://github.com/superboySB/crazyflow/blob/9756c2e/docs/experiments.md) · [大倾角专项训练](https://github.com/superboySB/crazyflow/blob/9756c2e/docs/steep.md)

## 机载图像

[相机配置](../config/camera.json) 与 `dani` 的 `7285978` 逐字节一致。OV5647 广角预设为水平 120°、焦距 184.75 px、主点 (320,240)、机体系前移 30 mm、安装角全零。采用校正后的针孔模型。部署和 GUI 都使用原始分辨率，训练用同视场、同归一化标定的 **80 × 60** 可微 RGB 光栅。四根 8 mm 青色灯条在黑背景上发光。训练随机化曝光，部分阶段还随机化模糊与亚像素偏移。

[图像前端](../zuanfeng/deploy.py)用 RGB 亮度与颜色加权像素，借助 roll、pitch 校平视线，拟合四条发光边，再把测得的角点投影到训练网格，提取基于图像矩的 8 个特征。它使用灯条宽度与半跨之比 8/135.765 以及标称中心线短长比 0.232。近距离灯条出画或拟合失败时，转用校准后的原图特征。全黑帧给出零特征。GRU 同时接收特征、两个角度和自己的上一条指令。

## 缝宽、域随机化与计分

- 在本地 `zuanfeng@3d8d1d2` 的 `tasks/env_common_cfg.py` 中，机体尺寸是 340 × 340 × 130 mm。`assets/feng_old/feng_laodemo.usda` 的矩形净口为 640 × 220 mm，厚 20 mm。`gcopter_zuanfeng@7fae119` 的 `gcopter/config/gate_planning.yaml` 采用相同净口，另设 0.3 m 深度。旧工程还有 600 × 220 mm 版本和随机椭圆，不能把所有训练门视为同一尺寸。
- 以 [cf21B_500.xml](../assets/drones/cf21B_500.xml) 的 `col_box` 保持各轴净口与对应机体尺寸的比值。宽为 640 × 140 / 340 = **263.53 mm**，高为 220 × 40 / 130 = **67.69 mm**，厚为 20 × 140 / 340 = **8.24 mm**。旧椭圆生成器的 200 mm 短轴下界按比例为 61.54 mm。默认进一步收紧到 **55 mm**，极限测试为 **50 mm**。只存在横滚误差时，55 mm 门的居中角度容差约为 6.25°，平移和俯仰误差会继续消耗净空。
- 门心在地面上方 1.5 m，默认绕前向轴均匀滚转 ±30°。设 `--min-roll 60 --max-roll 65` 时绝对值均匀分布在 60–65°，正负方向等概率。初始位置相对门心为 (−1.5 ± 0.15, ±0.18, ±0.13) m，初速 (2 ± 0.20, ±0.15, ±0.15) m/s，初始机身水平，航向对准门面法线。任务包含 32 次决策，持续 1.28 s，范围不含起飞、找门和刹停。
- [原生动力学](../crazyflow/dynamics/first_principles/dynamics.py) 使用 [43.4 g 机型参数](../config/dynamics/first_principles/params.toml)、惯量、旋翼升降速、推力和反扭矩曲线、陀螺项与阻力。[角速度内环](../zuanfeng/physics.py) 沿用 `dani-crazyrl` 的控制律及混控限幅。物理和内环 150 Hz，前 4 个子步执行旧指令，后 2 个执行新指令。原姿态外环增益与混控不变。具体对照见[控制实验](https://github.com/superboySB/crazyflow/blob/9756c2e/docs/experiments.md)。
- [默认域强度 1](../zuanfeng/task.py) 下控制器力矩倍率 0.8–1.2，实际机体质量和惯量固定，推力效率初值 0.85–1，每物理步按回合抽取的速率衰减，最低 0.7。三轴风使用零初值 OU 过程，时间常数 1 s，稳态标准差 0.5 m/s²。施加到机体时再乘同一倍率，条件稳态标准差为 0.4–0.6 m/s²。域强度同时缩放倍率偏差、效率损失和风。
- MuJoCo 逐决策渲染，飞行状态由 Crazyflow 推进。每个 150 Hz 子步只要机体与门板厚度重叠，就要求整只旋转包围盒的投影在净口内。接触即失败，所有失败都计入分母。还要确实进入门面区域，未触地、状态有限，结束时越过门面 0.25 m。此判据在斜穿时偏保守，离散检测仍可能漏掉两步之间的接触。仿真没有计算撞击反弹。

## 研究参考与轨迹合成

[高飞团队论文](https://doi.org/10.1126/scirobotics.aeb0180)与 [UZH 窄缝项目](https://github.com/uzh-rpg/agile_narrow_gap_diffsim)提供视觉与训练设计参考。本地 `last_PreciseDroneRL@f80ae2e` 的学生在关闭线速度输入后使用 roll、pitch 和上一条动作。这里沿用这组输入，改用 RGB 提取亮框。

[Crazyflow research 分支的使用说明](https://github.com/superboySB/crazyflow/blob/595b4260cb8f7aa08e1bda85573639632e05de87/usage.md)第 9 节展示了 splax 的批量可微 RGB 接口。这里沿用可 JIT、可对相机位姿求导的设计，为暗室单灯框写了[可微光栅](../zuanfeng/vision.py)，无须点云和 splax 运行时。它直接生成彩色像素，训练时从图像矩向相机位姿、控制器和动力学反向传播。机体距门不足 27 cm 后只截断相机位姿这条梯度，前向仍使用当前图像。最终验收用独立的 [MuJoCo 渲染器](../zuanfeng/camera.py)。

[轨迹合成博客](https://github.com/zita-ch/techblogs/blob/main/2026-12-07-Agentic%20trajectory%20synthesis%20rather%20than%20capture.md)中，轨迹优化为不同边界条件生成运动参考，底层跟踪是否包含感知仍是开放问题。这里参考本地 `gcopter_zuanfeng` 的过门约束，用[等式约束二次规划](../zuanfeng/reference.py)在门坐标系内合成每个回合的参考。名义穿越时间为 0.8 s，要求经过门心、短轴速度为零、穿越前后保持推力方向对齐。预先解 KKT 系统，采样时只批量乘边界值。参考用于计算训练损失和显示虚线，策略没有轨迹输入，推理无需规划器。
