# 从五次样条合成钻缝数据

[博客原文](https://github.com/zita-ch/techblogs/blob/main/2026-12-07-Agentic%20trajectory%20synthesis%20rather%20than%20capture.md)建议直接在目标机器人的动力学和场景约束下生成示范，再筛选可行样本。这里用 [GCOPTER 分支](https://github.com/VegickenYe/gcopter_zuanfeng/tree/7fae11908999df717f7b39acb74c669ce2ea36e3) 的 SplineSFCOptimizer 和 FlatnessMap 做离线教师。代码按 MIT 许可发布。构建脚本只修改临时头文件，让每次 SDLP 约束置换使用独立、默认种子的随机数引擎，使筛选结果不受多进程调度影响。无需 ROS 或 GPU。

三份数据已收录在 [data](data) 中。仅重新求解时需要有权访问包含该提交的本地 GCOPTER 仓库。构建只导出指定版本的头文件和许可。进入本目录执行以下命令。实验数据由 Ubuntu 24.04、g++ 13.3、Eigen 3.4.0、Python 3.12.3 和 NumPy 1.26.4 生成。不同编译器、数学库或 CPU 架构可能使非线性求解器保留不同样本，逐样本比对请使用发布文件。

```bash
sha256sum -c data.sha256
./build_gcopter.sh ~/projects/gcopter_zuanfeng
mkdir -p generated
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/generated:/data" cf-flight:teacher bash -ec '
  python3 synthesize.py --seed 101 --count 8192 --output /data/flights.npz
  python3 synthesize.py --seed 102 --count 1024 --output /data/pilot.npz
  python3 synthesize.py --seed 103 --count 2048 --output /data/test.npz
  python3 verify_flights.py /data/*.npz
'
```

初态各轴独立均匀采样，位置范围为 x ∈ [−2, −1.5]、y ∈ [−0.4, 0.4]、z ∈ [−0.3, 0.3] m，速度范围为 x ∈ [1.8, 2.2]、y 和 z ∈ [−0.2, 0.2] m/s。终点 (1.5, 0, 0) m，终速 (1.8, 0, 0) m/s，两端加速度为零。门在 x=0，宽轴和高轴半长分别采样 [0.165, 0.23] 和 [0.105, 0.15] m，倾角 ±60°。四边形是矩形，5–8 边形从半轴放大 1.16 倍的椭圆上按等角间隔采点，每个角独立扰动 ±10% 间隔。只覆盖凸多边形。成功筛选会改变以上采样分布。

轨迹优化器在门前、门洞、门后三段重叠凸走廊中联合优化分段时间与航点。门洞每条边内缩 80 mm 作为质心约束。目标含积分平方 jerk、总时间乘 200 和五项软约束，依次对走廊越界、速度、角速度、倾角和推力设罚，系数为 [10⁶, 10⁴, 10⁴, 10⁵, 10⁵]。平坦映射取机体质量 0.0434 kg、重力 9.81 m/s²、水平及垂直线性阻力系数 0.02164364 和 0.02477139 kg/s。保留前 1.28 秒，按 150 Hz 检查样条的有限性、z ≥ −1.4 m、终点 x > 0.25 m、推力 0–0.7753 N、角速度范数 ≤6 rad/s。机体旋转盒半轴 (70,70,20) mm 与半厚 4.118 mm 的门板沿 x 投影重叠时，要求整个盒在所有边的投影净空均为正。这里验证的是离散时刻的几何与控制范围，后续的电机跟踪另由 [flight/sim.py](../flight/sim.py) 完成。没有实飞验证。

NPZ 按整条轨迹切分，每条有 33 个时刻，间隔 0.04 s。世界系原点位于门心，x 向前、y 向左、z 向上。

| 键 | 每条样本形状 | 含义 |
|---|---|---|
| pos, vel, acc | 各 33×3 | 世界系位置、速度、加速度，单位 m、m/s、m/s² |
| quat_xyzw | 33×4 | 机体到世界的单位四元数 |
| omega, thrust | 33×3、33 | 机体系角速度 rad/s、总推力 N |
| vertices, nverts | 8×2、标量 | 逆时针 y,z 顶点，单位 m，仅前 nverts 行有效，多余行重复第一点 |
| margin, duration | 各标量 | 150 Hz 检查的最小过门净空 m、截取前的样条总长 s |
| sample_id | 标量 | 生成候选序号，从 0 开始，配合文件级 seed 唯一标识轨迹 |
| seed, dt | 文件级标量 | 数据种子、采样周期 s |
