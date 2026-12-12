# YOPO 的建模与验证

本分支从 `dani-crazyrl` 的 `ad34cee` 分出，沿用 Docker 依赖和宿主入口习惯。参照 [research 595b426](https://github.com/superboySB/crazyflow/tree/595b4260cb8f7aa08e1bda85573639632e05de87) 的 JAX 设备批处理、可微计算和独立验证方式，在 [crazyflow/yopo](../crazyflow/yopo) 中实现了专用任务。策略接收深度、速度、加速度和目标相对向量。训练用轨迹优化目标，没有 PPO 的交互奖励、动作空间或 Crazyflie 控制器。

## 1. 比较所用的参考

YOPO 来自 [superboySB/YOPO 的 YOPO-Simple 固定版本](https://github.com/superboySB/YOPO/tree/efb91d61e6d0ef4d71f91a836831cbc3537b5a85)。[源码摘要](../sim2sim/yopo/upstream.sha256)和[部署检查](../crazyflow/yopo/verify.py)分别绑定仿真依赖和模型。原版 `epoch50.pth` 的 SHA-256 为 `09ec31094ed83e09702efc1facf18076564ebbe1afc164960c41036e16ba229f`。

| 项目 | 原版定位 | 对齐方式 |
| --- | --- | --- |
| 机体几何 | [Quadrotor.cpp](../sim2sim/yopo/upstream/Controller/src/so3_quadrotor_simulator/src/dynamics/Quadrotor.cpp) | 臂长 0.26 m、桨半径 0.062 m，计算保守球半径 0.322 m |
| 采集时的排除区 | [Simulator 配置](../sim2sim/yopo/upstream/Simulator/src/config/config.yaml) | 采样中心距最近占据点至少 0.5 m |
| 可微障碍代价 | [safety_loss.py](../sim2sim/yopo/upstream/YOPO/loss/safety_loss.py) 和 [traj_opt.yaml](../sim2sim/yopo/upstream/YOPO/config/traj_opt.yaml) | 有符号距离，0.2 m 体素，30 点时间均值，阈值 1.2 m，衰减尺度 0.6 m |
| 原生触碰 | [test_simulator_cuda.cpp](../sim2sim/yopo/upstream/Simulator/src/src/test_simulator_cuda.cpp) | 里程计位置进入占据体素，原生网格分辨率 0.1 m |
| 结束 | [test_yopo_ros.py](../sim2sim/yopo/upstream/YOPO/test_yopo_ros.py) | 距目标严格小于 5 m 算到达。对两模型统一加 25 s 超时 |

球半径用于额外评测。它不会再从训练 ESDF 扣除，也不会改变深度图、决策、仿真控制或原生中心判定。球碰到树枝后仍然继续计算中心结果，直到中心首次接触、到达或超时。测得的是离散时刻的球和几何体相交，不能解释成每一片桨叶都真实发生了碰撞。

## 2. 数据如何进入 JAX

1. [world.py](../crazyflow/yopo/world.py) 读取原版单棵树的二进制点云。JAX 在 60 × 60 m 的每个 4 m 方格随机放置一棵树，缩放 0.5–1，滚转和俯仰各 0–10°，偏航全圆。柱阵用原版 `maze_type=2` 的 100 根表面柱，宽 0.6–1.5 m，高度上限 15 m。地图只存入当前采集批次，不需要下载数据集。
2. 在中心 40 × 40 m 内采样，z 为 0.5–4 m，偏航均匀，俯仰与滚转独立且标准差 10°。采集时排除距占据体素中心小于 0.5 m 的点。姿态和位置与每帧深度一一对应。
3. JAX 按原版相机光轴每 0.05 m 步进，投影首个命中体素的中心，x、y 边缘镜像，地面占据、天空开放。相机为 160 × 90，焦距 80 px，主点 (80,45)，使用轴向 20 m 上限。最近邻缩放成 160 × 96，深度按 uint16 存储。每张图对应一个 `forest-NNN.npz`，包括 `depth/pos/rot/esdf`。混合数据最前面的 `--pillars` 张是柱阵，分片命名不变。
4. 采集时将 0.1 m 占据格合并到 0.2 m 网格，向下扩展 0.2 m、向上扩展 6 m。用三次一维平方距离变换分别算出到障碍和自由区的欧氏距离，障碍内为负。训练按原版局部裁剪跨度、边界限幅和三线性插值计算距离及梯度。用同一张图上的原生 Torch `grid_sample` 验证了梯度。
5. 每次训练将各分片加载到设备，随机抽地图及帧，最后一张完整森林留出。在线重新采样速度、加速度、目标。验证用同一批 1,024 个视角和状态抽样，允许有放回重复，不参与梯度更新。采集脚本支持同配置断点续采，已完成分片重新加载时检查维度、类型和有限性。

### 与原版采集的差异

JAX 使用固定 72 × 72 × 15 m 栅格，原点为 (−36,−36,0) m，以便堆叠多图。原版 PCL 用点云实际边界和细小的格点偏移，先体素降采样再按质心建 ESDF。这里使用占据格中心近似该质心，树木倾斜时边界、地面和障碍表面可能相差一个或数个体素。JAX 与 C++ 的随机数生成器也不同。相同种子在两套引擎间没有逐体素相等的含义。正式比较在各自引擎内共享同一个地图对象与初始观测，原生仿真完全使用 YOPO 自己的地图与传感器。

## 3. 网络和代价

[model.py](../crazyflow/yopo/model.py) 复现原版 ResNet-18。第一层接收单通道深度，去掉最大池化，每个残差阶段的第一块进行步长为 2 的投影。图像特征和旋转至各自原语方向的九维状态拼接，在 3 × 5 网格上输出九个有界的终端状态参数和一个非负代价。最小预测代价决定唯一执行轨迹。输入中没有地图、ESDF、未来真值或额外避障器。

[planner.py](../crazyflow/yopo/planner.py) 将 15 个候选按图像顺序映射回世界系，用起点和终点的位置、速度、加速度约束五次多项式。名义速度 6 m/s，时间跨度 10/6 s。四点 Gauss–Legendre 积分对这两个多项式的加速度平方与 jerk 平方精确。每条轨迹的代价为

```text
J = (10 / 6⁵) ∫ ||jerk||² dt + (1 / 6³) ∫ ||a||² dt
    + mean_i exp((1.2 − ESDF(p(iT/30))) / 0.6)     i = 1,…,30
    + 0.15 × (SmoothL1(平行投影误差) + perp_weight × 横向位移)
L = mean(J) + mean(SmoothL1(score − stop_gradient(J)))
```

原版 [guidance_loss.py](../sim2sim/yopo/upstream/YOPO/loss/guidance_loss.py) 默认横向权重 0.5，注释指出随附模型训练时为 0。训练配方会明确记录使用的横向权重。所有阶段使用同一个安全项和几何口径。

训练使用 JAX 编译的 `lax.scan`、`value_and_grad` 和 Optax AdamW，全网络和 BatchNorm 统计一起更新。TensorBoard 直接记录标量，Torch 在训练端只负责可选导入和最终导出。NPZ 中卷积核按 HWIO 保存，PTH 按 OIHW 保存，后者是原版可直接严格载入的 state dict。两者均包含推理参数及 BatchNorm 缓冲区，不含 AdamW 动量。`--initial` 加载训练起点并创建新的优化器。

## 4. 两套闭环分别回答什么问题

- **MuJoCo** 在 60 × 60 m 内生成 100 根实心方柱，起终点净空至少 1.5 m，直飞至到达边界前至少被一根柱阻挡。起点 (−25,0,2)，目标 (25,0,2)。每 10 ms 根据多项式更新位姿，用期望加速度和偏航定相机朝向，33 Hz 调用 `mj_multiRay` 取得轴向深度。归一化到 8 位后送网络。这里有连续几何表面，未使用原生点云深度的 OpenCV 孔洞修补。MuJoCo 还用 `mj_geomDistance` 测净空。两套模型均用 JAX 推理。此处测试理想轨迹跟随。
- **YOPO-Simple** 用原版场景、CUDA 相机、Torch 推理、位置指令、HGDO 和 SO3 仿真执行真值反馈闭环。原版起点 (0,0,2)，目标 (50,0,2)，跨越 60 m 随机图的镜像边界。对两模型都固定 33 Hz 深度、50 Hz 指令、100 Hz 里程计、1 kHz 积分。同步调用代替 ROS 消息调度，悬停初值代替起飞。见[原生接口与差异](../sim2sim/yopo/README.md)。
- **配对统计** 每个种子的两次试验从全新状态开始。报告记录地图、初始状态与深度、完整轨迹及模型哈希。成功、碰撞和超时互斥，同帧触碰优先。报告保留起点就接触的试验。两套地图的成功率不能直接相减。各引擎内按配对胜负和共同成功时的飞行时间比较模型。

`./yopo report 文件名` 会验证样本数、地图唯一性、初始哈希、碰撞时刻、到达和计数，输出共同成功、仅一方成功、共同失败及中位耗时。`./yopo verify` 还会校验附带权重、原版依赖、训练事件和正式报告。工程判据为每个引擎两项成功率的观测差值均不低于 −5 个百分点，且共同中心成功的中位耗时不超过原版的 1.2 倍。该判据用于本次发布，不构成统计等效性或实飞安全结论。
