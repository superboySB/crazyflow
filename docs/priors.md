# 从视频位姿生成风格先验

按 [README](../README.md) 配好容器后，从项目根目录执行以下命令。只需仓库内的数值数据和 NumPy、SciPy，无需下载原视频或 VGGT 模型。

```bash
./cine python -m cinema.priors --output outputs/priors
./cine python -m pytest -q tests/test_priors.py
```

每种风格写出一份 `outputs/priors/<style>.npz`。默认取原始时长、原始仿真尺度和 8 个等间隔偏航角。每行的 8 份旋转来自同一段动作，独立示范数仍为 1。偏航增强只作用于判别器样本，轨迹字段保存原始方向。

| 风格 | 来源和假设 | 输入帧 | 50 Hz 输出帧 | 48 维转移数 |
| --- | --- | ---: | ---: | ---: |
| `orbit` | FPV 补充视频裁剪的 VGGT 位姿。树根作为静态拍摄点，近似水平绕行，平均水平半径设为 1.3 m | 32 | 194 | 1544 |
| `approach` | [鸟载视频](https://www.youtube.com/watch?v=G3QrhdfLCO8)的 VGGT 位姿。静态屋檐角作为拍摄点，起始相机水平，终点距离设为 1 m | 39 | 305 | 2432 |
| `powerloop` | 程序生成，半径 0.65 m 的竖直圆随主体平移，2 s 内负俯仰转一圈 | 101 | 101 | 800 |
| `corkscrew` | 程序生成，沿前进轴以 1 m/s 推进，横截面半径 0.65 m，2 s 内正横滚转一圈 | 101 | 101 | 800 |

两段视频只提供独立重建的位姿估计。重力方向、安装姿态、尺度和静态拍摄点均有假设，FPV 裁剪还受剪辑速度影响。这里没有原论文的七段完整示范、主体真值和机载控制量。特技的两条解析曲线只定义风格。先验未施加推力、力矩和旋翼带宽约束。飞行成功率应从 Crazyflow 闭环轨迹单独计算。

## 使用自己的数据

`--source` 接受一段已对齐的位姿 NPZ。准备拍摄点的同步三维轨迹，统一世界坐标为右手系、z 向上，机体系为前、左、上。若从 OpenCV 的相机外参 `[R | t]` 开始，相机中心为 `-Rᵀ t`。将相机的右、下、前轴转换成机体的前、左、上轴，并按安装外参修正旋转和杆臂。用实测尺度和重力校准位置、姿态和主体坐标。相机外参本身无法确定移动主体的三维位置。

| 输入字段 | 形状 | 内容 |
| --- | --- | --- |
| `time` | `[N]` | 时间，秒，严格递增，至少 5 帧 |
| `position` | `[N,3]` | 机体位置，m |
| `quaternion` | `[N,4]` | 机体系到世界系的四元数，xyzw，非零 |
| `subject_position` | `[N,3]` | 同一时刻的主体位置，m，静态点也要重复 N 行 |
| `meta_json` | 标量字符串 | JSON 对象，`style` 与命令相同，`provenance` 写明来源与标定假设 |

```bash
./cine python -m cinema.priors --style orbit --source inputs/my_orbit.npz \
  --temporal-scale 1 --spatial-scale 1 --yaw-copies 8 --output outputs/my_priors
```

导出的文件含上述五个字段及 `pairs`。如需直接提供给训练代码，调用同一接口，避免对已拟合的导出轨迹做第二次拟合。

```bash
./cine python - <<'PY'
from cinema.priors import expert_pairs

pairs = expert_pairs("orbit", "inputs/my_orbit.npz", temporal_scale=1, yaw_copies=8)
print(pairs.shape, pairs.dtype)
PY
```

## 从姿态到判别器

1. 翻转相邻点积为负的四元数符号，保留整圈后的符号变化。位置和四元数共 7 通道。三次样条重采样到约 50 Hz 后做三阶 Savitzky–Golay 平滑，窗口最多 11 帧。
2. 在归一化时间 `u` 下拟合动态运动基元（DMP）。使用 `s = exp(−u)`、3,000 个高斯基函数、相对正则化系数 1e−5 的岭回归，以及 `y'' = 4(g − y − y') + f(s)`。首尾差接近零的通道按极差缩放，常量通道取 1。用四阶 Runge–Kutta 积分，按 20 ms 采样，再归一化四元数。
3. `--temporal-scale` 是时长倍率。设为论文补充材料列出的 0.2 会将时长缩至五分之一。默认保留原时长，便于检查速度和角速度。空间倍率以机体首帧为中心同时缩放机体和拍摄点，姿态保持不变。
4. 用位置的二阶差分格式估计世界速度，旋转到机体系。用当前姿态附近的 SO(3) 对数差估计体轴角速度。两个端点分别使用前向、后向三点公式。姿态采样太稀时，无法从相邻帧恢复隐藏的多圈旋转。
5. 每个时刻取旋转矩阵前两行按行展开的 6 维、机体线速度 3 维、机体角速度 3 维、世界系主体减机体位置 4×3 维，按当前到过去排列，片头用首帧补足。相邻两帧按时间拼成 `pairs[N,48]`，类型为 float32，保留物理单位。不同增强之间不跨段配对。

## 来源与许可

[数值数据和算法的 MIT 许可](../assets/priors/LICENSE)来自 Aerial Cinematography reproduction contributors 的 `agile_aerial_cinematography`，版本 `1a2fd236b94a0910b1ef571291a7b07624e34a5e`。本分支沿用其七通道拟合及转移特征约定，并只提取已发布数值文件中的时间、相机外参、对齐参数和静态点。原档案 SHA-256、VGGT 版本和帧编号可在 [orbit.npz](../assets/priors/orbit.npz) 与 [approach.npz](../assets/priors/approach.npz) 的 `meta_json` 中核对。

- 环绕取自 `artifacts/demonstrations/video_orbit_gauge1p3.npz`，静态点取其标注三角化结果。
- 接近取自 `artifacts/demonstrations/avian_camera_poses.npz`，静态点与世界对齐见原项目的 `docs/validation/avian_landmark_geometry.json` 和 `docs/experiments/avian_prepare.json`。

本仓库不包含原视频、图像、VGGT 权重与审稿材料。视频来源的授权另行适用。
