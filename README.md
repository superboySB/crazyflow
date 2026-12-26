# Crazyflow 航拍 · 用 58 维观测直接控制四旋翼

[离线交互回放](reports/direct.html) · [四种运镜 MP4](assets/media/styles.mp4) · [柱阵跟拍 MP4](assets/media/pillars.mp4) · [测试汇总](assets/benchmark/pooled.csv) · [复训](docs/retrain.md) · [动力学辨识](docs/identification.md)

[![Crazyflow 实际闭环飞行的回环、环绕、接近与螺旋。左边为三维航迹，右边为刚性安装相机。点击播放 MP4。](assets/media/styles.gif)](assets/media/styles.mp4)

本分支用 JAX 和 Crazyflow 的 **cf21B_500 旋翼动力学**，复现 *Learning Agile Aerial Cinematography from Egocentric Videos* 中的动态跟拍和四种拍摄动作。默认跟拍策略从零开始学，直接把论文 S12 的观测映射到 S13 的推力和机体角速度。推理只加载一个网络，不需要未来目标位置、参考机位或轨迹控制器。

- **跟拍**　两组留出种子、每场 80 秒、目标限速 4 m/s。默认策略在 5、10、15、20 根柱子的 512 场中，455 场无碰撞飞完，并且至少 90% 的采样点距主体 0.4–2.5 m。20 柱最难，99/128 场飞完。
- **运镜**　每种镜头在空场测试 128 次，各有 128 次飞满 12 秒并达到几何要求。特技以规定初速度入场，前 2 秒由特技策略控制，随后切到跟拍网络。回环时有 6.25% 的有效帧出画。
- **适用范围**　这是状态已知的仿真。相机画面用于检查飞行，网络接收估计量的真值。即使主体出画，仿真仍提供它的位置。原论文的完整视频、主体真值和原机型系数不可用。风格策略先从模拟飞行示范学习，再用 PPO/AMP 微调。不能据此推断视觉感知或实机性能。

## 1. 第一次复飞

只看结果可下载仓库，用浏览器打开含 **32 场飞行** 的 `reports/direct.html`。支持拖动三维视角、查看机载画面、跳转至最小净空、空格暂停和方向键逐帧检查。底部曲线为实际下发的四个指令。GitHub 文件页只展示 HTML 源码。

下列命令面向 Linux x86_64 和 Docker Engine，均在仓库根目录执行。已有仓库可从 `git switch` 开始。输出目录使用新名字，避免混合多次实验。

```bash
git clone --branch dani_aerial_cinematography --single-branch https://github.com/superboySB/crazyflow.git
cd crazyflow
git switch dani_aerial_cinematography
./cine setup cpu
./cine python -m cinema.direct_eval assets/paper/ppo-local/actor.npz \
  --count 5 20 --speed 4 --seed 729173 --episodes 8 --seconds 80 --out outputs/first
./cine python -m cinema.viewer outputs/first/flights/*/*.npz --out outputs/first/index.html
```

打开 `outputs/first/index.html` 对照同一条主体轨迹。默认每组存第 0 场，用 `--save 0 1 2` 多存几场。全部回合都写入 `episodes.csv`，每组汇总在 `summary.csv`，参数和权重 SHA-256 在 `manifest.json`。把数量和存档参数改为 `--offset 17 --episodes 1 --save 17` 可以单独复飞编号 17。

### 复飞特技和跟拍交接

```bash
./cine python -m cinema.direct_eval assets/paper/trust-{powerloop,corkscrew}/actor.npz \
  --follow assets/paper/bp-local/actor.npz --cut 2 --path random --count 0 \
  --seconds 12 --seed 729173 --episodes 8 --out outputs/acro
./cine python -m cinema.direct_eval assets/paper/trust-{orbit,approach}/actor.npz \
  --path random --count 0 --seconds 12 --seed 828631 --episodes 8 --out outputs/shots
./cine python -m cinema.viewer outputs/{acro,shots}/flights/*/*.npz --out outputs/shots/index.html
```

第 100 个控制间隔结束时，切换网络并保留电机转速、机体状态、历史相对位置和上一条指令。去掉 `--follow` 和 `--cut` 可以观察特技网络单独控制 12 秒后的失稳。环绕和接近不切换。[回放操作](docs/viewer.md) · [剪辑、视频导出](docs/showcase.md)

## 2. 看不同场景的实际结果

新增的 7 段视频全部取各组测试集的第 0 场，含出画、接触和提前终止。点击预览看 MP4。轨迹显示单位比例，画面中的金色标记表示主体中心。[各片段取样规则](cinema/direct_gallery.py)

| 柱阵最小净空附近 | 高速段与提前终止 |
| --- | --- |
| [![5、10、15、20 柱的最小净空时段](assets/media/pillars.gif)](assets/media/pillars.mp4) | [![20 柱，限速 8 和 12 m/s](assets/media/fast.gif)](assets/media/fast.mp4) |
| **八字、爬升与频繁变速** | **变速专项训练前后** |
| [![跨轨迹族测试](assets/media/transfer.gif)](assets/media/transfer.mp4) | [![默认跟拍与四组变速专项](assets/media/surge.gif)](assets/media/surge.mp4) |
| **风格训练是否保住机动** | **同一地图的三种结局** |
| [![直接微调与约束微调的回环、螺旋](assets/media/ablation.gif)](assets/media/ablation.mp4) | [![世界坐标 PPO、BPTT 和航向坐标 PPO 最后四秒](assets/media/limits.gif)](assets/media/limits.mp4) |

## 3. 怎样读结果

下表用默认 `ppo-local`，每行 2 个种子 × 64 场。地图大小 20 × 20 × 3 m。Ruckig 生成地面主体的加加速度受限运动，柱体半径 1 m、高 3 m。速度是给主体设置的上限，实际速度随转向和制动变化。

| 柱数 | 限速 m/s | 飞完 80 秒 | 主体可见 / 计划帧 | 失败 / 有效帧 | 平均构图偏角 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 4 | 123/128 | 97.44% | 0.010% | 11.04° |
| 10 | 4 | 119/128 | 96.99% | 0.032% | 10.32° |
| 15 | 4 | 114/128 | 95.55% | 0.063% | 9.74° |
| 20 | 4 | 99/128 | 91.24% | 0.079% | 9.24° |
| 20 | 8 | 93/128 | 85.60% | 0.278% | 10.05° |
| 20 | 12 | 87/128 | 81.14% | 0.437% | 10.81° |

**为什么逐帧失败率很低，仍有不少回合撞柱？** 每次碰撞只计一次，回合随即结束。有效帧从第 1 步计到首次接触，失败按主体或柱体碰撞、出画、遮挡的并集计算。越界另列。计划帧固定为每场 4,000 步，提前结束后剩下的时间全部损失。请一起看完成数、可见时间和构图偏角。

**频繁加减速另有专项权重。** 在独立的 15 柱近停复测中，默认策略只飞完 16/128 场，`surge-safe` 飞完 102/128 场，其中 93 场还通过距离检查。专项模型仍有 26 场发生接触。在八字轨迹上，默认策略的完成数更高。

```bash
./cine python -m cinema.direct_eval assets/paper/{ppo-local,surge-safe}/actor.npz \
  --path stop --count 15 --stress 1.5 --seconds 30 --seed 443029 --episodes 64 --out outputs/stop
```

![世界系 PPO、航向坐标 PPO 和首次命中距离对照，横向比较完整航次、可见时间和构图误差](assets/media/direct.png)

[逐回合记录](assets/benchmark/episodes.csv) · [分种子结果](assets/benchmark/summary.csv) · [两组汇总](assets/benchmark/pooled.csv) · [开发集](assets/benchmark/development.csv) · [调参和失效分析](docs/benchmark.md)

## 4. 推理接口与模型选择

```mermaid
flowchart LR
    A[姿态和速度] --> S[58 维 S12]
    B[主体相对位置 4 帧] --> S
    C[30 个扇区间距] --> S
    S --> E[坐标变换和归一化]
    E --> M[共享 MLP 128 × 128]
    M --> U[4 维 CTBR]
    U --> D[Crazyflow 每拍积分 3 次]
    D --> A
    U -->|上一拍| S
    D --> V[接触检查和相机回放]
```

| 要做什么 | `assets/paper/` 中的目录 | 每拍的输入和输出 |
| --- | --- | --- |
| 跟拍和柱阵 | [ppo-local](assets/paper/ppo-local/) | S12 共 58 维，网络内部转换到航向坐标，输出绝对 CTBR |
| 原始坐标对照 | [ppo-raw](assets/paper/ppo-raw/) | 58 维世界系输入仅缩放，输出绝对 CTBR |
| 环绕、接近 | [trust-orbit](assets/paper/trust-orbit/) · [trust-approach](assets/paper/trust-approach/) | 58 维转机体系，分别输出对应镜头的 CTBR |
| 回环、螺旋 | [trust-powerloop](assets/paper/trust-powerloop/) · [trust-corkscrew](assets/paper/trust-corkscrew/) | 与环绕相同，2 秒后外部切换到 [bp-local](assets/paper/bp-local/) |
| 变速专项 | [surge-safe](assets/paper/surge-safe/) · [全部对照](docs/benchmark.md) | 同 `ppo-local`，针对反复加减速单独微调 |
| 训练时的 AMP 判别器 | 各 `amp-*` 与 `trust-*` 中的 `critic.npz` | 相邻两帧各 24 维，返回风格分数。推理不加载 |

S12 依次包含旋转矩阵前两行 6 维、世界线速度 3 维、机体角速度 3 维、上一拍动作 4 维、由新到旧四个主体相对位置 12 维和水平扇区间距 30 维。动作顺序为单位质量推力 m/s²、滚转、俯仰和偏航机体角速度 rad/s。相机固定朝机头，视场设为 100° × 76°。每 20 ms 下发一次指令。第一拍用悬停动作，历史重复首帧。

```bash
./cine python - <<'PY'
import jax
from cinema import direct, paper_scenes
p, mode, style = direct.load("assets/paper/ppo-local/actor.npz")
s = paper_scenes.batch(729173, 1, 1.0, count=20)
x, previous, history = direct.initialize(s.initial, s.target[0])
z = direct.observe(x, previous, history, s.obstacles, mode)
u = jax.jit(lambda a: direct.action(p, a, mode))(z)
print(style, z.shape, u.shape, u[0])
PY
```

[逐维输入和模型文件](docs/direct.md) · [S1–S13 奖励和评测定义](docs/paper_task.md) · [场景生成](docs/paper_scenes.md) · [扇区编码对照](docs/decode.md) · [视频位姿和 DMP](docs/priors.md) · [机动几何](docs/geometry.md)

## 5. 重训、验证和更换机型

CPU 镜像足以复飞、生成媒体和测试。训练推荐 NVIDIA CUDA 12，宿主先配置 NVIDIA Container Toolkit。每个训练进程只看到一张卡。下面的卡号用本机可用编号替换。镜像只包含锁定的依赖，仓库挂载到容器里的 `/work`。

```bash
./cine setup gpu
GPU=0 ./cine python -c 'import jax; print(jax.devices())'

# 先验证两轮训练、权重写入与日志
GPU=0 ./cine python -m cinema.direct_ppo --mode local --pool 16 --batch 10 \
  --horizon 20 --steps 2 --interval 1 --stages 1 --out outputs/smoke

# 按发布的完整配置从头训练 3 万轮
GPU=0 ./cine python -m cinema.retrain assets/paper/ppo-local --out outputs/refit --execute

# 从示范控制器开始，依次训练回环策略、末端恢复和 PPO/AMP
GPU=0 ./cine python -m cinema.retrain assets/paper/trust-powerloop --out outputs/refit-loop --execute
./cine tensorboard --logdir assets/paper
```

浏览器访问 [本机 TensorBoard](http://127.0.0.1:6006/)。去掉 `--execute` 只打印训练命令。加 `--frozen-parents` 从已发布的上游权重开始。[27 组训练目录](assets/paper/)随仓库提供权重、配置、训练日志和事件文件。完整重训保留相同种子、数据划分和训练预算，运行时间、硬件和并行浮点运算可能引起结果差异。新训练的模型可直接传给 `cinema.direct_eval`。

### 复算、重飞与导出

```bash
./cine python -m pytest -q
./cine python -m cinema.direct_suite --summarize assets/benchmark/episodes.csv --out outputs/tables
./cine python -m cinema.direct_suite --split dev --out outputs/development
./cine python -m cinema.direct_suite --out outputs/replay
./cine python -m cinema.direct_gallery outputs/replay --out outputs/gallery
./cine python -m cinema.direct_figures outputs/replay/summary.csv \
  --models ppo-raw ppo-local dense-range --speed 4 --out outputs/gallery/direct.png
```

`--summarize` 只重算表格。省略该选项会按[冻结清单](assets/paper/protocol.json)检查动力学、模型和判别器文件摘要，再重新积分。只跑其中一项可指定 `--split map`、`style`、`cut`、`transfer` 或 `adapt`。完整回放目录里保留每组第 0 场的原始 NPZ，最后两条命令从这些记录生成 HTML、视频和配图。

### 动力学辨识与其他入口

标称机型质量 43.4 g，沿用 Crazyflow 的[旋翼、电机和刚体方程](crazyflow/dynamics/first_principles/dynamics.py)。换装镜头、电池或桨后，先按[动力学辨识教程](docs/identification.md)做合成日志自检、实测拟合和留出验证。使用 `CINE_PARAMS=outputs/measurements/physical.toml` 指定候选表，重新求解示范机动和训练，不要复用标称机型的成绩。

- [Docker 和 GPU 排查](docs/docker.md) · [按配置重训](docs/retrain.md) · [各网络、控制周期和物理量](docs/direct.md)
- [参考轨迹控制器的完整教程](docs/reference.md)保留规划器、JEPA 消融、残差 PPO/AMP 和旧版对照。该路线依赖参考机位，使用独立的试验协议和[原版离线回放](reports/flight.html)。
- [各分支的实现取舍](docs/experiments.md) · [Crazyflow MIT 许可](LICENSE) · [示范与几何评测许可](assets/priors/LICENSE)
