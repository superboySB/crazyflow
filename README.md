# Aer-JEPA · 一帧 RGB，飞到指定的门前

同一间房、相同起点，左边收到「飞到红门」，右边收到「飞到蓝门」。飞机先升高看清门的位置，再绕过柜子，最后在门前悬停。两架飞机各自闭环飞行。点动图可以打开四组完整对照。

[![两条指令下的独立飞行、实时姿态和轨迹](aer/assets/doors.gif)](aer/assets/doors.mp4)

**1,343,866 个在线参数**，包含视觉编码器。20 Hz 直接输出滚转、俯仰、偏航和总推力，附加停止概率。输入为前视单目 RGB、机载状态和缓存指令，无 ToF、GPS、目标坐标、地图或航点规划器。

| Crazyflow 仿真，每个房间飞红、蓝两次 | Tiny JEPA | 同规模 BC |
|---|---:|---:|
| 新房间，512 间，发布权重 | 1,024 / 1,024 | 1,023 / 1,024 |
| 更远、更高遮挡和新措辞，512 间，发布权重 | 994 / 1,024 | 979 / 1,024 |
| 加难测试，三个训练种子的平均成功率 | 95.41% | 93.82% |

在标准测试中，有 626 条直线路径会碰到柜子，发布的 JEPA 全部从侧面通过。仅把柜子从画面中隐藏，保留物理碰撞体，会撞柜 285 次。普通测试已接近饱和，加难测试中 JEPA 合计碰撞 8 次，BC 4 次。数据来自程序生成的静态双门房间，尚无真机验证。

**[使用与复现实验](aer/README.md)** · [环境安装](aer/SETUP.md) · [四个房间的 MP4](aer/assets/doors.mp4) · [逐项成绩](aer/assets/results.json) · [预训练权重](aer/assets/)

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
