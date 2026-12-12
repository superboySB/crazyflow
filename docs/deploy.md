# 用 NumPy 独立运行 RGB 策略

[deploy.py](../zuanfeng/deploy.py) 只依赖 Python 标准库和 NumPy。复制这个文件和一个 `kind="rgb"` 的 NPZ 到已有 NumPy 的容器，就能用 `from deploy import RGBPolicy` 独立推理。支持旧版多帧 MLP、增加历史帧与第二个动作输出头的 MLP，以及 [DAgger 训练的 GRU](dagger.md)。状态教师权重会被拒绝。

## 跑一帧

在仓库根目录使用 [README](../README.md) 中的 Docker 镜像。下面用合成亮框检查接口。

```bash
GPU=cpu ./gap python -c '
import numpy as np
from zuanfeng.deploy import RGBPolicy

policy = RGBPolicy("assets/rgb2/robustgru.npz")
rgb = np.zeros((36, 48, 3), dtype=np.uint8)
rgb[16:20, 19:29] = [38, 230, 255]
rgb[17:19, 20:28] = 0
policy.reset()
print(policy.predict(rgb, roll=0.0, pitch=0.0))
'
```

实际序列中，每路相机独占一个实例，每隔 40 ms 调用一次 `predict`。每个新回合开始前调用一次 `reset()`。初始化时已自动重置。连续帧之间要保留历史。

| 项目 | 约定 |
|---|---|
| `rgb` | 一张 `(36, 48, 3)` 的 RGB 图像，按高、宽、通道排列。`uint8` 直接除以 255，浮点输入须在 [0, 1]。使用 BGR 的数据源应先交换通道。 |
| `roll, pitch` | 与图像同步的机体横滚角、俯仰角，弧度制。机体系 X 向前、Y 向左、Z 向上。 |
| 返回值 | `float32[4]`，依次为目标横滚角、俯仰角、偏航角速度、归一化油门。范围分别为 ±π/6 rad、±π/6 rad、±2π/3 rad/s 和 [0, 1]。 |
| 内部状态 | 自身上一步返回的指令、历史帧特征或 GRU 隐状态。重置后历史清零，上一动作取训练机型的悬停指令 `[0, 0, 0, 0.549138]`。 |

策略直接从像素计算[八维图像矩](vision.md)，可用 `features(rgb)` 单独查看。外部无需提供位置、速度、角速度、偏航角、门姿、深度、轨迹或时间索引。预测接口不读取 VIO，仍需外部提供机体 roll 和 pitch。输出对应 Crazyflow 的姿态控制接口，底层控制器另需角速度等传感器信息。

## 与 JAX 核对

执行下方命令会检查独立导入、输入约束、特征与单帧动作、四种权重的连续推理和重置。它也会在 MuJoCo 原生 8 位 RGB 图像上使用 NumPy 输出驱动 Crazyflow，逐帧与并行计算的 JAX 指令比较。单独运行策略时无需这些仿真依赖。

```bash
GPU=cpu ./gap test -q -o addopts="" tests/test_deploy.py
```

另用 CPU 在标准门和 8 cm 门加 1.5 倍扰动下各跑 5 个种子、每次 32 帧。先由 JAX 闭环生成浮点 RGB 和姿态，再将相同的 RGB 与 roll、pitch 逐帧交给 NumPy。两者各自维护上一动作和记忆。下表统计每个条件下全部 160 帧、4 个输出分量的最大绝对差，单位随分量而定。误差会受浮点归约顺序和硬件影响。

| 检查点 | SHA-256 前 12 位 | 标准门 | 8 cm + 1.5 倍扰动 |
|---|---|---:|---:|
| [5 帧 MLP](../assets/policies/rgb.npz) | `ac6c370ce8e0` | 5.841e-6 | 6.199e-6 |
| [6 帧双头 MLP](../assets/rgb2/controlled.npz) | `fa03328283ca` | 9.239e-6 | 3.636e-6 |
| [GRU 学生](../assets/rgb2/dagger.npz) | `a5ba1e6f947b` | 6.080e-6 | 5.364e-6 |
| [推荐 GRU](../assets/rgb2/robustgru.npz) | `538c5dea35ca` | 8.166e-6 | 6.974e-6 |

可在同一容器环境复核这些误差。

```bash
GPU=cpu ./gap python -c '
import numpy as np
from zuanfeng import deploy, evaluate, physics, policy

for path in ("assets/policies/rgb.npz", "assets/rgb2/controlled.npz", "assets/rgb2/dagger.npz", "assets/rgb2/robustgru.npz"):
    actor = deploy.RGBPolicy(path)
    jax_actor = policy.load_policy(path)
    for height, domain in ((0.11, 1.0), (0.08, 1.5)):
        errors = []
        for seed in (917, 123, 44, 0, 37):
            trace = evaluate.replay(jax_actor, seed, height=height, domain=domain)
            rp = np.asarray(physics.angles(trace["state"][:-1]))
            actor.reset()
            u = np.stack([actor.predict(x, *a) for x, a in zip(trace["rgb"], rp, strict=True)])
            errors.append(np.abs(u - trace["action"]).max())
        print(path, height, domain, max(errors))
'
```

## 适用范围

- 训练场景是暗室中的单个青色发光框，针孔相机水平视场 90°，光轴沿机体 X 轴。接口只做数值归一化，不会校正畸变、色彩曲线、自动曝光或相机外参。
- 训练时飞机已有前向初速，每段 1.28 秒。模块没有起降、目标丢失保护或丢帧补偿。黑帧的视觉特征为零，历史仍可产生动作。
- 接口假设上一次输出已执行。若外部系统改写指令，实际执行历史会与策略内部记录不同。上述核对衡量相同观测下的数值一致性，尚未验证实机飞行或真实相机的成功率。
