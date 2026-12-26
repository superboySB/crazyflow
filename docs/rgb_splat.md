# 3DGS 相机与碰撞代理

同一个 [Crazyflie 闭环](../rgb_yopo/flight.py)可以切换三种场景来源。程序场景适合配对测量渲染变化，已配准的 PLY 适合检查相机在重建环境里的表现。启动方法见[项目首页](../README.md)，以下在仓库根目录执行，默认使用 CPU。在 `./rgb-yopo` 前加 `GPU=0` 可选择已有 CUDA 容器。

| 输入 | 机载 RGB | 碰撞检查 |
| --- | --- | --- |
| `--camera ray` | [针孔射线与实体相交](../rgb_yopo/world.py) | 原场景的实体盒 |
| `--camera splat` | 在同一组表面上采样椭球，按实际位姿投影 | 原场景的实体盒，改变高斯数量不会移动墙或树 |
| `--ply scene.ply` | 外部 3DGS 重建，含视角相关球谐颜色 | `--boxes` 注册的实体，或由高斯协方差估计的包围盒 |

## 1. 在相同地图上切换相机

```bash
./rgb-yopo evaluate --camera ray --scene forest garage --seed 50 --out outputs/gs-ray
./rgb-yopo evaluate --camera splat --scene forest garage --seed 50 \
  --gaussians 8192 --out outputs/gs-surface
./rgb-yopo viewer outputs/gs-{ray,surface}/flights/*.npz --out outputs/gs-pair.html
```

两次重置使用相同的起点、目标和障碍物。随附模型在 CPU 上的四场仿真均到达。森林中最小净空由射线相机的 0.961 m 降至高斯相机的 0.293 m，车库中由 0.483 m 降至 0.355 m。样本仅各一张地图，不能推断哪种渲染更安全。

第一次规划后，选轨不同会让实际机位分离。要单独比较画面，在固定机位运行下例，查看 `outputs/rgb-cameras.png`。图中每行依次为射线 RGB、高斯 RGB、射线深度和高斯深度，白色表示 12 m 或无回波。

```bash
./rgb-yopo python - <<'PY'
from pathlib import Path
import jax
import numpy as np
from PIL import Image
from rgb_yopo import splat, world

ray, gs = jax.jit(world.render), jax.jit(splat.render)
rot = np.eye(3, dtype="f")
frames = []
for name in world.SCENES:
    boxes, pos, _ = world.scene(name, 50)
    cloud = splat.from_boxes(boxes, seed=0, count=4096)
    a, d = ray(boxes, pos, rot)
    b, e = gs(cloud, pos, rot)
    print(name, "RGB MAE", float(abs(a-b).mean()), "depth MAE (m)", float(abs(d-e).mean()))
    grey = [np.repeat(z[..., None], 3, -1) / world.FAR for z in (d, e)]
    frames.append(np.hstack((a, b, *grey)))
Path("outputs").mkdir(exist_ok=True)
im = Image.fromarray((np.vstack(frames)*255).astype("uint8"))
im.resize((im.width*3, im.height*3), Image.Resampling.NEAREST).save("outputs/rgb-cameras.png")
PY
```

每次只取初始机位，六张地图各占同等权重。上述 CPU 实验中，RGB 三通道平均绝对差为 **0.0611**（取值 0–1），光轴深度平均绝对差为 **0.861 m**，含无回波像素。车库的深度差为 1.128 m，办公室为 0.622 m。半透明的柱体边缘会混入远处背景，固定的表面采样预算也会使窄通道看起来更窄。这里比较两种成像模型，不能据此推断闭环成功率。

程序地图训练里的 `--splats 12` 表示每批前 12 **对** RGB 用 3DGS，其余程序样本保留射线相机。`--batch` 至少为 12。`--splats 0` 关闭这项混合。两张图共用一组 4,096 个高斯槽位，包括透明补位。程序样本的深度监督、特权专家输入和轨迹安全代价来自同一张实体地图。[数据采样](../rgb_yopo/data.py)在网络求梯度之前完成，无需对排序、遮挡或碰撞事件反传。外部 PLY 也可用于第 3 节的专项校准。

## 2. 用研究分支的机器人大厅复飞

[Crazyflow research 的相机示例](https://github.com/superboySB/crazyflow/blob/595b4260cb8f7aa08e1bda85573639632e05de87/examples/rendering/splat_camera.py)引用了慕尼黑工业大学 Learning Systems and Robotics Lab 的 [amacati/splats 数据集](https://huggingface.co/datasets/amacati/splats)。数据集标注 `all-rights-reserved`，本仓库不附带原始 PLY。请按数据集条款使用。这里仅下载固定版本的 `robot_hall.ply` 并核对 SHA-256。此步联网，运行训练或复飞的容器无需联网。

```bash
mkdir -p data/rgb_yopo
docker run --rm -i --user "$(id -u):$(id -g)" \
  -v "$PWD/data/rgb_yopo:/data" python:3.12-slim-bookworm python - <<'PY'
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

revision = "12424dcc42a6b414c81374107d9139afa34a956c"
url = f"https://huggingface.co/datasets/amacati/splats/resolve/{revision}/robot_hall.ply"
path = Path("/data/robot_hall.ply")
if path.exists():
    data = path.read_bytes()
else:
    with urlopen(url, timeout=90) as response:
        data = response.read()
if sha256(data).hexdigest() != "ac883665efc87f84174f0a7d385277299da39e49df7c3838d78dad860ddf2681":
    raise ValueError("Unexpected robot_hall.ply checksum")
if not path.exists():
    path.write_bytes(data)
print(path, len(data), "bytes")
PY
```

```bash
./rgb-yopo evaluate --ply data/rgb_yopo/robot_hall.ply \
  --bounds -6 -6 -0.5 25 6.5 6.5 --start -5 0 1.6 --goal 8 0 1.6 --out outputs/hall
./rgb-yopo viewer outputs/hall/flights/*.npz --out outputs/hall/index.html

./rgb-yopo evaluate --mode depth --model assets/rgb_yopo/model/expert.npz \
  --ply data/rgb_yopo/robot_hall.ply --bounds -6 -6 -0.5 25 6.5 6.5 \
  --start -5 0 1.6 --goal 8 0 1.6 --out outputs/hall-depth
```

这里的起点与目标相距 13 m。原文件有 98,372 个高斯。按中心位置裁剪后剩 64,031 个。默认 `--gaussians 32768` 进一步抽样，`--alpha 0.5 --sigma 1.5` 得到 21,894 个碰撞盒。用 0.1 m 的间距沿直线取 131 点，扣除 0.1 m 机体半径后的最小净空为 **1.40 m**。

**直线畅通，RGB 策略仍可能撞地。** CPU 复飞时，随附单目策略（SHA-256 前八位 `3b80a11a`）不断掉高，2.427 s 时在 (−2.774, 0.104, 0.156) m 接触地面代理。相同起点的深度专家在 5.620 s 进入目标半径，最小净空 1.441 m。两者共用动力学、跟踪器和碰撞几何，输入和规划权重都不同。这一例显示在程序地图上学到的 RGB 策略尚不能可靠地泛化到实拍重建，无法用单次对照定位具体是哪一层导致失误。逐次结果在两份输出目录的 `episodes.csv`。

### 换成自己的 PLY

- 文件应与 Crazyflow 世界坐标配准，长度单位为米，+Z 向上。`--bounds` 依次为最小 xyz 和最大 xyz。给相机、两侧墙和远处背景保留余量，避免把裁剪边界当成开阔区域。`--start` 和 `--goal` 使用同一坐标系。
- [读取器](../rgb_yopo/splat.py)支持 ASCII、大小端二进制的标准 3DGS 标量顶点字段。需要 `x/y/z`、`scale_0…2` 对数标准差、`rot_0…3` 的 wxyz 四元数、`opacity` 的 logit、`f_dc_0…2` 和可选的 `f_rest_*`。支持 0–3 阶实球谐，普通 xyzrgb 点云缺少协方差和不透明度。二进制文件采用内存映射。
- 当裁剪后仍超出预算，加载器用固定种子 0 按不透明度和尺度加权无放回抽样。增加 `--gaussians` 可减少丢失细节的概率。Python 接口 `splat.load_ply(path, max_points=None)` 保留裁剪后全部高斯。渲染内存随点数和批量增加。
- 若有精确碰撞几何，用 `--boxes data/rgb_yopo/solids.npy` 单独加载。文件是有限值浮点数组 `[N,9]`，各行依次为中心 xyz、正半尺寸 xyz、0–1 RGB。此时 PLY 只负责成像。请用同一份几何比较不同高斯预算。
- 省略 `--boxes` 时，`proxy_boxes` 保留不透明度大于零且至少为 `--alpha` 的高斯。令 Σ 为世界系三维协方差，每根轴的碰撞半尺寸为 `sigma × sqrt(Σii)`。这给出指定椭球的轴对齐外包盒。增大 `--sigma` 会扩张障碍物，增大 `--alpha` 会移除低置信度表面。薄结构可能漏检，漂浮噪声或斜面包围盒可能引起误触。裁剪或重采样也会改变代理，不能将其当作实测接触真值。

## 3. 用大厅图像做可选的第二阶段校准

先完成第 2 节的 PLY 下载和未校准评测。以下从同一份大厅重建里采集新机位，然后微调 RGB 支路、重新适配规划头。图像、校准权重和飞行日志都保存在本地 `outputs/`。下列命令使用单张 GPU，可先用 `./rgb-yopo setup gpu` 构建镜像。

```bash
GPU=0 ./rgb-yopo collect --ply data/rgb_yopo/robot_hall.ply \
  --bounds -6 -6 -0.5 25 6.5 6.5 --region 0 -1.6 0.55 8 1.6 2.7 \
  --pairs 2048 --out outputs/rgb-hall-pairs.npz

GPU=0 ./rgb-yopo train --expert assets/rgb_yopo/model/expert.npz \
  --init-rgb assets/rgb_yopo/model/transfer.npz --pairs outputs/rgb-hall-pairs.npz \
  --batch 64 --splats 0 --steps 1 1000 800 --lr 0.00015 --depth-weight 0.5 \
  --interval 200 --save-every 2000 --seed 42 --out outputs/rgb-calibrated

./rgb-yopo evaluate --model outputs/rgb-calibrated/policy.npz \
  --ply data/rgb_yopo/robot_hall.ply --bounds -6 -6 -0.5 25 6.5 6.5 \
  --start -5 0 1.6 --goal 8 0 1.6 --out outputs/hall-calibrated
./rgb-yopo viewer outputs/{hall,hall-depth,hall-calibrated}/flights/*.npz \
  --out outputs/hall-compare.html
```

[采集器](../rgb_yopo/collect.py)用 `--bounds` 裁剪场景，用 `--region` 限定两帧相机中心。默认朝 +X，可用 `--yaw 90` 让平均朝向转到 +Y。以 0.1 s 帧间隔采样速度、加速度和姿态，保留部分静止帧对。为避免跨过薄障碍物，沿双帧基线取中点，要求中点到碰撞几何的距离大于机体半径、半段基线长度和 `--clearance` 的总和，额外净空默认 0.20 m。这个保守判据可能排除靠墙的有效机位。可用 `--boxes`、`--sigma` 和 `--alpha` 与评测设置对齐。

| NPZ 字段 | 形状 | 内容 |
| --- | --- | --- |
| `images` | N × 2 × 48 × 80 × 3 | 前帧、当前帧，uint8 RGB |
| `depth` | N × 48 × 80 | 当前帧的高斯合成光轴深度，float32 米 |
| `pose` | N × 7 | 前帧到当前帧坐标变换，xyzw 四元数和 xyz 米 |
| `positions`、`rotations` | N × 2 × 3、N × 2 × 3 × 3 | 世界坐标中的光心、从机体系到世界系的旋转 |
| `config` | 字符串 | JSON 采集参数、设备、文件 SHA-256 |

本次共 2,048 对，平均基线 0.145 m，87.76% 的像素深度小于 12 m。传入 `--expert` 后跳过阶段 I。阶段 II 从原迁移权重继续训练，每批以 32 个大厅帧对替换后半批数据，只读取前三个字段，训练特征对齐和深度辅助任务。阶段 III 回到程序地图，固定感知支路更新规划头。上面两次 `--pairs` 在采集时表示帧对数，在训练时表示文件路径。

**校准后同一条航线在 5.880 s 到达，最小净空 1.441 m。** 训练机位的 x 范围是 0–8 m，包含部分评测航段，且纹理、投影和场景来自同一份 PLY。应单列为同场景适配结果，不计入未见场景的泛化成绩。该实验也没有排除额外训练步数的影响。若需要独立测试，可换成另一张配准地图并冻结全部权重。

## 4. 投影、合成与梯度检查

[研究分支](https://github.com/superboySB/crazyflow/blob/595b4260cb8f7aa08e1bda85573639632e05de87/docs/user-guide/splat-rendering.md)使用 Splax。这里在原有镜像内用纯 JAX 实现静态场景的各向异性椭球渲染和光轴深度，支持 `jit` 与 `vmap`，未依赖浏览器、Unity、Warp 或 ROS。

1. 机身 +X 朝前、+Y 朝左、+Z 朝上。机体系坐标 `(x,y,z)` 的像素投影为 `(40 − 40y/x, 24 − 40z/x)`，采样位于像素中心。高斯中心的前向距离大于 4 cm，归一化投影位于水平 ±1.4 和垂直 ±0.9 的保护区。程序场景沿用 12 m 可见范围与指数雾，实拍 PLY 默认允许 100 m 内远景进入 RGB。
2. 用投影雅可比将旋转后的三维协方差映到像平面，并加 0.3 像素² 对角项。按光轴距离从近到远排序，在 8×8 像素块内保留相交的三倍标准差椭圆。每 64 个高斯一组，分块之间传递透射率，密集区域继续处理下一组。
3. 每个像素的合成权重为当前不透明度乘以前面各层的剩余透射率。RGB 加上剩余背景，光轴深度取权重归一化后的中心距离，最大 12 m。覆盖率低于 0.5 时返回 12 m。深度对照模型在评测时读所选相机给出的深度，单目模型只读 RGB 与机体信息。
4. 需要对相机位姿做反向微分时，用 `splat.render(cloud, pos, rot, pose_grad=True)` 开启静态循环边界。可见性、深度排序和覆盖阈值变化处是离散切换，梯度只描述当前分段内的局部变化。程序表面采样本身包含取整和离散选择。

```bash
./rgb-yopo python -m pytest -q tests/test_rgb_splat.py
```

[测试](../tests/test_rgb_splat.py)覆盖两种 PLY 编码、旋转椭球的碰撞包围盒、球谐颜色、前后遮挡、超过 64 层的累积、远景限距、空视野、批量采样、双帧基线避碰、相对位姿与深度对齐，以及位姿梯度的有限差分校验。
