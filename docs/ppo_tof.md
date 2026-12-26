# CrazyRL 前向 ToF 策略如何接入同场评测

[首页](../README.md) · [适配器](../rgb_yopo/ppo_tof.py) · [原始权重](../assets/rgb_yopo/compare/ppo.npz) · [对齐测试](../tests/test_rgb_ppo.py)

这里使用 [dani-yopo 分支中独立的 CrazyRL 任务](https://github.com/superboySB/crazyflow/blob/961dea95ffe161fdae2304bfdf40e63aa98fd06b/README-crazyrl.md)。它从前向测距和飞行历史直接输出姿态、偏航角速度和油门。分支里的 YOPO-Simple 使用深度图与轨迹基元，两套网络分别统计。

## 权重和观测

[第 12,750 次 PPO 更新](https://github.com/superboySB/crazyflow/tree/961dea95ffe161fdae2304bfdf40e63aa98fd06b/assets/trained_policies/crazyflow)的 `policy.npz` 原样随仓库提供。SHA-256 为 `aa22c24446581c9c65ce025b0337b5faa0e01d29345bfd289b3bcb12d941a5bc`。训练种子为 42，在 28 张混合密度地图上累计约 31.3 亿个交互步。本次比较冻结全部参数和归一化统计。

- 前相机输出 8 × 8 光轴深度。焦距 20，孔径 20.955，左上角朝向机体左上方。另有左、右、后、下四条单点射线。各光心沿对应方向偏移 2 cm，最大量程 4 m，使用与碰撞相同的物体几何。
- 每帧 28 维，包括机体系速度、旋转矩阵、角速度、水平目标方向、目标高度、高度误差、期望速度、上次动作和四条辅助射线。按旧到新保留 10 帧，前面不足的帧填零，再附上本帧 64 个前向距离。网络看不到地图、最近障碍物向量或训练时的价值网络输入。
- 用冻结的 `(obs − mean) / (sqrt(var) + 0.01)` 归一化。ELU 网络宽度为 344 → 256 → 256 → 128 → 64 → 4。使用动作分布均值，执行一次 tanh，最后一维映射到 0–1。训练时目标速度在 0.5–1.5 m/s 采样。评测固定为 1.5 m/s，进入最后 1 m 时随剩余直线距离线性降低。

## 从动作到物理积分

沿用[源环境的动作定义、外环和时序](https://github.com/superboySB/crazyflow/blob/961dea95ffe161fdae2304bfdf40e63aa98fd06b/crazyflow/tof/env.py)。策略每 10 个物理步更新一次，即 15 Hz。每次更新后先执行原命令 4 步，再执行新命令 6 步。初始动作历史为零，延迟队列按原环境初始化为 `[0, 0, 0.5, 0]`。滚转和俯仰角限幅 ±30°，由 `20 × 角度误差 − 0.5 × 实测角速度` 得到机体系速率目标。偏航角速度量程为 ±120°/s，总推力满量程为 0.775313294 N。

所有策略共用[本分支的 Crazyflie 旋翼积分和速率内环](../crazyflow/physics.py)。此处将总推力除以机体质量得到 CTBR 第一项，每个 150 Hz 物理步重新计算外环并调用 `physics.tick`。与原任务的 RK4、原生混控、机身包络碰撞和低速悬停终止规则存在差异。评测统一从悬停朝向目标开始，使用干净测距，关闭风和推力随机化，按同一评分器的首次碰撞或到达时刻截断。不同策略的传感器、动作空间、训练预算和更新频率仍不同。

## 快速核验

```bash
./rgb-yopo python -m pytest -q tests/test_rgb_ppo.py
GPU=0 ./rgb-yopo test -k 'crazyrl or clean_camera_history'
```

在 CPU 上用固定种子 77 生成 128 组归一化输入，比较[原版推理函数](https://github.com/superboySB/crazyflow/blob/961dea95ffe161fdae2304bfdf40e63aa98fd06b/crazyflow/tof/policy.py)及动作映射，最大绝对动作误差为 1.2 × 10⁻⁷。测试固定了前两组参考输出、传感器几何、历史排列及悬停推力。

另用 16 个均匀水平朝向各飞 14 m，起终点高度均为 1.6 m，场地只有地面。CPU 上 16 次均在 25 秒内进入半径 0.5 m 的目标球。把时间延长到 50 秒，前 25 秒的逐步输出完全相同。飞行途中最高位置达 3.22 m。原任务使用约 2 m 高的房间，去掉顶板后会出现明显爬升。这个检查用于验证闭环能运行，未计入同场避障成绩。
