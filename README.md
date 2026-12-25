# Aer-JEPA · 新房间里还能绕障找门吗？

[![六类未见布局的飞行片段](aer/assets/generalization.gif)](aer/assets/generalization.mp4)

**[12 间房的完整视频](aer/assets/generalization.mp4)** · [六组失败回放](aer/assets/failures.mp4) · [离线交互对比](reports/generalization.html) · [留出验证手册](aer/GENERALIZATION.md) · [逐项统计](aer/assets/generalization.json)

固定上一版纠偏 JEPA 和 BC 的全部六份权重。每种新布局抽取 512 间房，核对了 30,718 个训练房间和 1,792 个验证房间，没有发现重复。即使消去门色和纹理，允许镜像与重排柜子，新布局仍通过 20 厘米平面几何查重。

| 8.5 秒内成功的比例，三个训练种子 | JEPA | 同规模 BC |
|---|---:|---:|
| 训练时出现过的单柜和交错双柜 | 99.86% | 99.93% |
| 同一类布局重新抽房间 | 99.80% | 99.93% |
| 六类训练中没有的障碍布局 | **88.05%** | 82.93% |

单换房间，JEPA 成功率变化很小。换成新障碍布局，成功率下降约 11.74 个百分点。三道折返最难，JEPA 的成功率为 69.03%，碰撞率为 21.81%。两种方法在新布局上的整体碰撞差异仍不明确。主视频固定展示每类前两间房的红、蓝指令，失败视频另选每类之后第一间出现失败的房间。

## 绕过两道高柜，飞到指定的门前

第一道柜子让飞机向一侧绕行，第二道要求它换到另一侧。越过两柜后，红、蓝两条指令把同一架飞机带向不同的门。点动图看四组真实仿真回放，或下载仓库，在浏览器里打开 [交互回放](reports/flight.html) 逐帧比较三种策略。

[![交错双柜，同一起点分别飞到红门和蓝门](aer/assets/slalom.gif)](aer/assets/slalom.mp4)

**[运行和训练手册](aer/CHALLENGE.md)** · [环境安装](aer/SETUP.md) · [四组回放 MP4](aer/assets/slalom.mp4) · [成绩和审计](aer/assets/challenge.json) · [预训练权重](aer/assets/)

单帧前视 RGB、机载状态、上次控制量和缓存语言特征，20 Hz 直接输出姿态和总推力。Tiny 在线 **1,343,866** 个参数，Micro **303,386** 个，均包含视觉编码器。训练使用动作条件下的潜在状态预测。飞行时无需 ToF、目标坐标、地图或航点规划器。

| 新房间，每间分别执行红、蓝指令，种子 0 | 原版单柜 JEPA | Tiny JEPA | Tiny BC | Micro JEPA |
|---|---:|---:|---:|---:|
| 交错双柜，正常 | 24 / 1024 | 1024 / 1024 | 1024 / 1024 | 1024 / 1024 |
| 交错双柜，含 50 ms 相机延迟和传感误差 | 38 / 1024 | 1024 / 1024 | 1024 / 1024 | 1023 / 1024 |
| 镜像第二个柜子，含相同扰动 | 387 / 1024 | 1024 / 1024 | 1023 / 1024 | 1019 / 1024 |

在交错双柜正常测试中，Tiny JEPA 的 1,024 次成功都按顺序从侧面通过，500 Hz 重积分得到最小机身净距 21.3 cm。仅从相机画面抹掉后柜、保留物理碰撞体，会撞 820 次。

### 给飞机多一点时间，结果会改变吗？

![正面高柜的截止时间、成功率和碰撞数](aer/assets/deadline.svg)

这项复测在另一批正面高柜房间进行，使用[纠偏 JEPA](aer/assets/slalom-exit.pt) 与[纠偏 BC](aer/assets/slalom-exit-bc.pt) 对应的训练方案。每个时限统计相同的 512 间房、红蓝指令、正常和扰动条件、三个训练种子，共 6,144 次。

| 截止时刻 | JEPA 成功率 | BC 成功率 | JEPA 碰撞 | BC 碰撞 |
|---|---:|---:|---:|---:|
| 8.5 秒，原时限 | 92.32% | **96.84%** | 61 | 0 |
| 10 秒 | **98.29%** | 96.94% | 61 | 0 |
| 12 秒 | **98.54%** | 96.94% | 62 | 0 |

在 9 秒时，JEPA 成功率为 96.24%，BC 为 96.91%。到 9.5 秒时，JEPA 达到 97.87%，BC 为 96.92%。JEPA 较少停错门，但需要更长的纠偏时间。原时限下 BC 更快完成任务，且碰撞更少。双柜上两者都接近满分。[查看全部条件、训练种子和首次碰撞分析](aer/CHALLENGE.md)。实验限于程序化静态房间和两种门色，尚无实机验证。

## 第一版单柜实验

[单柜使用手册](aer/README.md) · [四个房间的 MP4](aer/assets/doors.mp4) · [逐项结果](aer/assets/results.json)

原版 Tiny JEPA 在标准单柜上达到 1,024 / 1,024，在距离和遮挡增加的测试中达到 994 / 1,024。这套权重继续作为双柜迁移的起点对照。

该研究分支保留 Crazyflow 的 `Sim` 和 `Control.attitude` 用法。下方为原版模拟器说明。

---

<p align="center">
  <img src="https://github.com/learnsyslab/crazyflow/raw/main/docs/img/logo.svg" alt="Crazyflow Logo" width="300"><br>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/learnsyslab/crazyflow/raw/main/docs/img/logo_text_white.svg">
    <img src="https://github.com/learnsyslab/crazyflow/raw/main/docs/img/logo_text_black.svg" alt="Crazyflow" width="500">
  </picture>
</p>
<div align="center">

--------------------------------------------------------------------------------

  **Fast, parallelizable simulations of quadrotor drones with JAX.**

  [![Python](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org)
  [![arXiv](https://img.shields.io/badge/arXiv-2606.01478-b31b1b.svg)](https://arxiv.org/abs/2606.01478)
  [![Tests](https://github.com/learnsyslab/crazyflow/actions/workflows/testing.yml/badge.svg)](https://github.com/learnsyslab/crazyflow/actions/workflows/testing.yml)
  [![Fuzzing](https://github.com/learnsyslab/crazyflow/actions/workflows/fuzzing.yml/badge.svg)](https://github.com/learnsyslab/crazyflow/actions/workflows/fuzzing.yml)
  [![Ruff](https://github.com/learnsyslab/crazyflow/actions/workflows/ruff.yml/badge.svg)](https://github.com/learnsyslab/crazyflow/actions/workflows/ruff.yml)
  [![Docs](https://github.com/learnsyslab/crazyflow/actions/workflows/docs.yml/badge.svg)](https://learnsyslab.github.io/crazyflow)

</div>

Crazyflow is a research simulator for quadrotors. It runs batched, differentiable simulations on CPU and GPU via JAX, with analytical and abstracted dynamics.

```python
import numpy as np
from crazyflow.sim import Sim
from crazyflow.control import Control
from scipy.spatial.transform import Rotation as R

sim = Sim(n_worlds=4096, n_drones=1, control=Control.state)
cmd = np.zeros((4096, 1, 16))
cmd[..., 9:13] = R.from_euler("z", 0.0).as_quat()
cmd[..., 2] = 0.5  # hover at 0.5 m across all worlds

for _ in range(100):
    sim.state_control(cmd)
    sim.step(sim.freq // sim.control_freq)
    sim.render()
```

## Documentation

[learnsyslab.github.io/crazyflow](https://learnsyslab.github.io/crazyflow) — installation, user guide, examples, and API reference.

## Features

- **n\_worlds x n\_drones** — batched over independent environments and multi-drone swarms simultaneously
- **GPU-accelerated** — up to 914 M steps/s on an RTX 4090 (first-principles dynamics, 262 K worlds)
- **Differentiable** — `jax.grad` works through the full dynamics and control pipeline
- **First-principles dynamics** — dynamics using first-principles equations and parameters identified from real-world measurements
- **Abstracted dynamics** — simplified dynamics in three flavors fitted from real flight data
- **Modular pipelines** — step and reset are tuples of plain JAX functions; insert anything, anywhere
- **MuJoCo integration** — onscreen and offscreen rendering, raycasting, and contact detection via MJX

## Supported drones

Crazyflow supports a variety of drones:

| Drone | Platform |
|---|---|
| `cf2x_L250` | Crazyflie 2.x |
| `cf2x_P250` | Crazyflie 2.x, plus propellers |
| `cf2x_T350` | Crazyflie 2.x, thrust upgrade kit |
| `cf21B_500` | Crazyflie 2.1 Brushless (default) |
| `hb_x500` | Holybro X500 V2 |

New platforms can be added as described in the [docs](https://learnsyslab.github.io/crazyflow/user-guide/adding-drones/).

## Installation

```bash
pip install crazyflow           # CPU
pip install "crazyflow[gpu]"    # GPU (Linux x86-64, CUDA 12)
```

Developer install with editable install ([pixi](https://pixi.sh/) recommended):

```bash
git clone https://github.com/learnsyslab/crazyflow.git
cd crazyflow
pixi shell
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/learnsyslab/crazyflow.git
cd crazyflow
uv sync          # core + dev tooling (tests, docs, ruff)
```

## Performance

First-principles dynamics, one drone. CPU: AMD Ryzen 9 7950X. GPU: NVIDIA RTX 4090.

| n\_worlds | CPU steps/s | GPU steps/s |
|---|---|---|
| 64 | 3.3 M | 1.2 M |
| 1 024 | 9.2 M | 18.7 M |
| 16 384 | 11.9 M | 257 M |
| 65 536 | 15.6 M | 678 M |
| 262 144 | 12.6 M | 914 M |

Full benchmarks including multi-drone scaling are in the [documentation](https://learnsyslab.github.io/crazyflow).

## Citation

```bibtex
@misc{schuck2026crazyflow,
      title={Crazyflow: An Accurate, GPU-Accelerated, Differentiable Drone Simulator in JAX}, 
      author={Martin Schuck and Marcel P. Rath and Yufei Hua and Abhishek Goudar and SiQi Zhou and Angela P. Schoellig},
      year={2026},
      eprint={2606.01478},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2606.01478}, 
}
```
