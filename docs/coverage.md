# THU-UAV 任务和 Crazyflow 分支索引

按 [thu-uav 的公开仓库](https://github.com/orgs/thu-uav/repositories?type=all) 整理。检索时共 25 个条目，按是否定义飞行任务来归类。每条复现分支各自包含 Docker 入口、机体参数辨识、策略、测试和演示。成绩只针对对应手册的仿真协议。

## 五个新分支

| 任务源 | 实验入口 | 继承起点 | 研究问题 |
| --- | --- | --- | --- |
| [SimpleFlight](https://github.com/thu-uav/SimpleFlight) | [thu-simpleflight](../README.md) | [dani-juggle](https://github.com/superboySB/crazyflow/tree/dani-juggle) | 连续控制中预览、控制先验、并行度与反传各有什么作用 |
| [NeuralIMC](https://github.com/thu-uav/NeuralIMC) | [thu-neuralimc](https://github.com/superboySB/crazyflow/tree/thu-neuralimc) | dani-juggle | 刚体预测的误差有没有带来额外信息 |
| [multi-UAV-formation](https://github.com/thu-uav/multi-UAV-formation) | [thu-formation](https://github.com/superboySB/crazyflow/tree/thu-formation) | [dani-pursuit](https://github.com/superboySB/crazyflow/tree/dani-pursuit) | 编队穿越静态障碍、避开动态物体并迁移队形 |
| [VolleyBots](https://github.com/thu-uav/VolleyBots) | [thu-volleybots](https://github.com/superboySB/crazyflow/tree/thu-volleybots) | [dani-hcsp](https://github.com/superboySB/crazyflow/tree/dani-hcsp) | 双机协作颠球、二次进攻与单打对抗 |
| [FlightBench](https://github.com/thu-uav/FlightBench) | [thu-flightbench](https://github.com/superboySB/crazyflow/tree/thu-flightbench) | dani-juggle | 在官方场景比较通行速度、碰撞与安全裕量，包含 Fast-Planner 的 B 样条优化阶段和 bench_mpc 的线性时变 MPC 对照 |

这里的继承起点指 Git 基线。单机保留 cf21B_500 物理、辨识和离屏回放工作流，移除原来的球与球拍。可微训练延续 [dani](https://github.com/superboySB/crazyflow/tree/dani) 的物理展开思路，向量化 PPO 和导航可对照 [dani-crazyrl](https://github.com/superboySB/crazyflow/tree/dani-crazyrl)、[dani-yopo](https://github.com/superboySB/crazyflow/tree/dani-yopo) 和 [vs-ndm-gym](https://github.com/superboySB/crazyflow/tree/vs-ndm-gym)。多智能体方法可对照 [swarm-diagonal-swap](https://github.com/superboySB/crazyflow/tree/swarm-diagonal-swap)。不同任务和观测条件下的数字不可直接排名。

## 已有三个任务

- [HCSP](https://github.com/thu-uav/HCSP) 的六机排球见 [dani-hcsp](https://github.com/superboySB/crazyflow/tree/dani-hcsp)。
- [Multi-UAV-pursuit-evasion](https://github.com/thu-uav/Multi-UAV-pursuit-evasion) 的围捕见 [dani-pursuit](https://github.com/superboySB/crazyflow/tree/dani-pursuit)。
- [JuggleRL_train](https://github.com/thu-uav/JuggleRL_train) 的单机接球见 [dani-juggle](https://github.com/superboySB/crazyflow/tree/dani-juggle)。

## 其余 17 个条目

以下是配套软件或方法实现。复现的是与它们相关的飞行任务。没有分别复刻全部 ROS 节点、求解器、固件或 SDK，也没有用上游飞控栈的名称标注 Crazyflow 策略。

| 用途 | 对应仓库 |
| --- | --- |
| 外部定位、通信与部署 | [crazyswarm_SimpleFlight](https://github.com/thu-uav/crazyswarm_SimpleFlight)、[JuggleRL_rospack](https://github.com/thu-uav/JuggleRL_rospack)、[JuggleRL_NatNetSDK](https://github.com/thu-uav/JuggleRL_NatNetSDK)、[natnet_ros_cpp](https://github.com/thu-uav/natnet_ros_cpp) |
| 固件和客户端 | [crazyflie-firmware](https://github.com/thu-uav/crazyflie-firmware)、[crazyflie-lib-python](https://github.com/thu-uav/crazyflie-lib-python) |
| 通用仿真环境 | [IsaacGymEnvs](https://github.com/thu-uav/IsaacGymEnvs) |
| 规划与评测基础设施 | [bench_quadrotor_control](https://github.com/thu-uav/bench_quadrotor_control)、[bench_quadrotor_common](https://github.com/thu-uav/bench_quadrotor_common)、[bench_rotors_simulator](https://github.com/thu-uav/bench_rotors_simulator)、[motion_primitive_library](https://github.com/thu-uav/motion_primitive_library) |
| 规划器和控制器 | [bench_mpc](https://github.com/thu-uav/bench_mpc)、[benchmark_sb_min_time](https://github.com/thu-uav/benchmark_sb_min_time)、[benchmark_fast-planner](https://github.com/thu-uav/benchmark_fast-planner)、[benchmark_tgk-planner](https://github.com/thu-uav/benchmark_tgk-planner)、[benchmark_agile_autonomy](https://github.com/thu-uav/benchmark_agile_autonomy)、[benchmark_ego-planner](https://github.com/thu-uav/benchmark_ego-planner) |
