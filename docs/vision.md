# 窄缝 RGB 观测

## 策略能看到什么

[相机](../zuanfeng/vision.py)将机体和窄缝的相对位姿变成每架飞机一张 48 × 36 的浮点 RGB 图。LED 发青色光，背景接近黑色，策略输入端只用像素、机体 roll 和 pitch 以及上一条控制指令。[视觉策略](../zuanfeng/policy.py)保留这些观测的短历史。[闭环](../zuanfeng/rollout.py)里，真值门位置、门姿、速度、参考轨迹和前馈控制量均不进入 RGB 策略。训练损失和评测仍使用仿真真值。状态策略另有输入，比较时需区分这两种信息条件。

这里用固定的可微图像矩编码器加可学习的控制网络。前端针对暗室、单个亮框、已知内参设计。若场景中同时出现多个亮框，编码器会把它们混在一起。光照强、画面被裁切或遮挡时，中心和角度都会偏。当前结果只代表仿真。

## 参考项目与取舍

- [Wu 等的 Science Robotics 论文](https://doi.org/10.1126/scirobotics.aeb0180)及[预印本](https://arxiv.org/abs/2604.05828)用轨迹规划器提供初始化，先强化学习，再将知识蒸馏到视觉策略。核对本地 `last_PreciseDroneRL` 的 `f80ae2e`，其 `distill/pixel_env_wrapper/wrapper.py` 在关闭线速度时将 roll、pitch 和上一条四维动作交给学生。这里保留这一观测约束，去掉原先的深度或二值渲染管线。
- 本地 `zuanfeng` 的 `3d8d1d2` 在 `tasks/drone_zuan/drone_zuan_env_cfg_student.py` 中保留了旧的 RGB 转掩码路径，也有基于深度的蒸馏配置。这里只借鉴从暗背景提取亮框的做法，无需 Isaac Lab、D435 或 USD 场景库。
- [Bianco 等的动态窄缝论文](https://arxiv.org/abs/2610.37557)采用可微仿真和时序视觉特征。[公开实现](https://github.com/uzh-rpg/agile_narrow_gap_diffsim/blob/94148ffa6059f0c99832ccee3bd31876334cfe34/flightning/envs/static_gap_vision_env.py)用四个角点的投影坐标构造中心、面积、朝向和可见性等特征。这里从实际生成的三通道像素计算几何量，避免把角点真值直接送入网络。
- 本仓库 `research` 分支的 `595b426` 在 `usage.md` 第 9 节介绍了 splax 批量 RGB 相机。沿用其浮点 RGB、可 JIT 的纯函数和可对相机位姿求导的接口思路。针对简单矩形，直接在图像平面计算四条投影边的带宽和高斯亮度，无需额外的场景点云、splax 或 CUDA 自定义算子。MuJoCo 用于回放，并在下方测试中独立生成另一份 RGB 作为几何校验。

## 像素与特征约定

- 机体系的 X 向前，Y 向左，Z 向上。光心在机体原点，光轴沿 X。针孔相机水平视场 90°，垂直约 73.74°，焦距 24 像素。图像内向左、向上对应正坐标。内框尺寸就是可穿越开口，18 mm LED 条装在内框外侧，面向来机。
- `render(pos, rotation, roll, half, key)` 给出 `[N, 36, 48, 3]`，值域为 0 到 1。LED 线在像平面的宽度由物理宽度和 0.68 像素的光学模糊共同决定。每帧按环境随机曝光 ±18%、逐通道增益扰动 ±4%，逐像素加入三通道共享的 0 到 0.024 随机黑电平。将 `key` 设为 `None` 可关闭随机化。
- `features(rgb)` 只接受 RGB 数组，按 `max(0, 0.45 G + 0.55 B − 0.50 R − 0.055)` 为每个像素加权。设亮度加权质心为 `(y,z)`，中心二阶矩为 `μyy, μzz, μyz`，均以焦距为单位，`r² = μyy + μzz`，最小半径为一像素。输出 8 维。

| 维度（从 0 开始） | 计算 | 含义 |
| --- | --- | --- |
| 0、1 | `3(y,z)` | 门在图像中的方向 |
| 2、3 | `(y,z)/r`，截断到 ±4 | 相对于门的图像尺度的偏移 |
| 4 | `4r` | 门的图像尺度 |
| 5、6 | `(μyy − μzz, 2μyz)/r²` | 长轴的二倍角方向，幅值表示长短轴差异 |
| 7 | `max(0, 1 − 5 × 外圈一像素亮度占比)` | 裁剪置信度的近似值 |

总亮度权重低于 4 时，对整个向量再乘以权重总和的四分之一，黑帧输出全零。门即将通过时，大部分 LED 会移出画幅，单帧估计容易出错。历史帧能提供短时变化信息，置信度本身不能保证估计正确。

## 检验

在项目根目录，使用已构建的训练镜像执行。覆盖独立构造的图像、通道置换、噪声可复现性、机体滚转、掠射时求导和独立 MuJoCo 渲染。最后一项使用 OSMesa，另建关灯的 MuJoCo 场景，在相机偏离光轴且门倾斜 25° 时，对比 192 × 144 的 MuJoCo 图像与 48 × 36 的 JAX 图像的特征。此项只检验几何一致性。

```bash
docker run --rm -v "$PWD:/work:ro" -w /work -e JAX_PLATFORMS=cpu -e MUJOCO_GL=osmesa \
  --entrypoint python "${IMAGE:-crazyflow:dani-zuanfeng}" \
  -m pytest -p no:cacheprovider -o addopts="" -q tests/test_vision.py
```

初始姿态水平、无遮挡、随机曝光和噪声开启时，在 4096 个初始场景中测得中心误差中位数 0.013 像素、95 分位 0.038 像素，门滚转角绝对误差中位数 0.19°、95 分位 0.56°。这些数值衡量相机和图像矩的自洽性，无法据此推断飞行成功率或实拍图像精度。

```bash
docker run --rm -i -v "$PWD:/work:ro" -w /work -e JAX_PLATFORMS=cpu \
  --entrypoint python "${IMAGE:-crazyflow:dani-zuanfeng}" - <<'PY'
import jax
import jax.numpy as jnp
from zuanfeng import task, vision

s = task.sample(jax.random.key(31337), 4096)
p = s.initial[:, :3]
r = jnp.broadcast_to(jnp.eye(3), (len(p), 3, 3))
obs = jax.jit(lambda: vision.features(vision.render(p, r, s.roll, s.half, s.sensor_keys[0])))()
center = jnp.linalg.norm(obs[:, :2] / 3 - p[:, 1:] / p[:, :1], axis=1) * vision.FOCAL
angle = jnp.abs(jnp.rad2deg(jnp.arctan2(obs[:, 6], obs[:, 5]) / 2 - s.roll))
for e in center, angle:
    print(jnp.quantile(e, jnp.asarray([.5, .95])))
PY
```

## 使用 MuJoCo RGB 重新闭环

[相机对照脚本](../zuanfeng/camera_check.py)在同一批初态、缝隙角度和外扰上，用同一个 RGB 检查点分别飞两遍。第一遍走训练用的 JAX 解析相机，第二遍逐步读取 MuJoCo 的机载相机像素，重新计算动作和后续轨迹。两遍都用 Crazyflow 动力学、同一控制器、同一历史长度和同一碰撞判据。

```bash
./gap python -m zuanfeng.camera_check --checkpoint assets/policies/rgb.npz \
  --episodes 256 --seed 77431 --output outputs/zuanfeng/camera-check.json
```

输出含权重 SHA-256、MuJoCo 版本、相机分辨率和两次飞行各自的成功场景编号。`paired` 中 `both` 代表两次均成功的数量，`analytic_only` 和 `mujoco_only` 统计只在其中一遍成功的数量，`neither` 统计均失败的数量。每个批次从同一随机键采样，复核第一遍结果时需让常规评测的 `--batch` 与 `--episodes` 同为 256，并使用同样的种子。

默认两路分辨率均为 48 × 36。MuJoCo 使用无头 OSMesa、关灯暗室、实体发光边框和原生 8 位 RGB，直接按 255 归一化。解析相机含模拟曝光和黑电平扰动，MuJoCo 分支没有再叠加这些扰动。添加 `--scale 4` 可只把 MuJoCo 图像提高到 192 × 144，视觉编码器按焦距归一化后仍输出相同维度。这个对照检验换渲染器的影响，两个分支都没有建模自动曝光历史、运动模糊或真实镜头畸变。

## 训练中的相机变化

`--augment` 将训练门高改为 0.08–0.13 m，逐帧随机化点扩散标准差 0.29–0.85 像素、亮条有效宽度倍率 0.88–1.32 和 ±0.16 像素主点偏移。评测固定使用前文的标准相机。MuJoCo 闭环对照使用种子 77431，在 256 个场景里测得以下成功数。

| RGB 训练阶段 | 解析相机 | MuJoCo 相机 |
|---|---:|---:|
| [对准穿越时刻](results/camera-focus.json) | 241 | 160 |
| [继续训练并随机化光学参数和门高](results/camera-aug.json) | 242 | 222 |
| [加入净空代价和更强扰动](results/camera-rgb.json) | 243 | 232 |

多个因素和训练预算一起变化，因此这个对照不能单独定量归因于光学随机化。最后一行仍有 15 个场景只在解析相机成功，另有 4 个场景只在 MuJoCo 成功。

## 无 VIO 循环策略

后续实验沿用上述八个图像特征和角度输入，用 96 维 GRU 汇总历史。另加可选的实体门框光栅训练，和多种扰动强度及主点抖动设置。旧的对照数字仍对应第一轮权重。见[当前评测](rgb2/README.md)、[MuJoCo 逐场景对照](rgb2/camera.json)与[独立推理接口](deploy.md)。
