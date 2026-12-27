# 四架 Crazyflie 换位，比较 MAPPO 与三种反传

[完整结果与逐种子数据](docs/super/README.md) · [Docker 从零复现](docs/super/docker.md) · [算法结构和采样预算](docs/super/method.md) · [权重与 TensorBoard](docs/super/release) · [参数辨识教程](docs/user-guide/dynamics/system-identification.md) · [三个多机任务](docs/ma_swarm/branches.md)

四架飞机各自飞向对角目标。必须在 9 秒内全部到达，绕开五根方柱，始终与队友相隔至少 0.48 m。每种方法用五个配对种子训练，在同一套 500 Hz Crazyflow 仿真中独立测试 3,840 局。

**主实验 1,200 轮的全队安全到达率**　MA-BPTT 99.17%，直接物理 BPTT 99.09%，原生 MAPPO 98.75%，在线 SuperMimic 95.00%。MA-BPTT 比 MAPPO 多通过 16 局，五个种子中四胜一平。两者的平均差为 0.42 个百分点。

**长训和强风给出了不同的排序。** 在同一冻结模型上把训练延长到 32,000 轮，整段 MA-BPTT 达到 99.74%，固定短窗加末端价值为 99.32%。把每轴风加速度上限提高到 1.50 m/s² 后，两者分别只有 25.94% 和 85.16%。[对照失败原因](docs/super/media/failures.png)

[![在同一初态下同步回放四种策略](docs/super/media/nominal.gif)](docs/super/media/nominal.mp4)

**同场 MuJoCo 回放**　[标准场地](docs/super/media/nominal.mp4) · [横风](docs/super/media/wind.mp4) · [压力场景](docs/super/media/stress.mp4) · [32,000 轮长训](docs/super/media/extended.mp4)

**下载后离线查看**　[逐局对照](docs/super/media/paired.html) · [主实验交互回放](docs/super/media/replay.html) · [长训交互回放](docs/super/media/extended.html) · [风强扫描](docs/super/media/wind.png) · [反传窗口对照](docs/super/media/phase.png) · [动作梯度核对](docs/super/media/alignment.png)

已在分支根目录时，用 Docker 运行以下命令即可从发布权重生成视频和交互页。完整重训和查看 TensorBoard 见[复现手册](docs/super/docker.md)。

```bash
./swarm setup
./swarm test
./swarm trials films
./swarm duel
./swarm viewer
./swarm pairview
```

## 早期 800 轮实验与 MAPPO-WM 采样环境消融

[中文复现手册](docs/ma_swarm/README.md) · [对照设计与奖励公式](docs/ma_swarm/method.md) · [三个多智能体任务](docs/ma_swarm/branches.md) · [权重和 TensorBoard](docs/ma_swarm/release) · [原有 A* 示例](peibiao_assets/swarm_planning.py)

四架 Crazyflie 各自飞到对角目标。9 秒内必须全部到达，绕开五根柱子，始终与队友相隔至少 0.48 m。用相同的五个训练种子、每种方法 51.2 万个团队回合，统一在 Crazyflow 中复飞。

**全队安全到达率**　MAPPO 98.57%，MA-BPTT 95.81%，MAPPO-WM 98.59%。使用相同世界模型把后两组都延长到 26,000 轮后，MA-BPTT 为 99.90%，MAPPO-WM 为 99.79%。手册分别列出了同样采样量、相近耗时与相同世界模型的结果。

[![四机换位，左右同步回放 MAPPO 和 MA-BPTT](docs/ma_swarm/media/nominal.gif)](docs/ma_swarm/media/nominal.mp4)

**MuJoCo 双视角录像**　[原始场地](docs/ma_swarm/media/nominal.mp4) · [初态和障碍偏移](docs/ma_swarm/media/jitter.mp4) · [横风](docs/ma_swarm/media/wind.mp4) · [配对曲线](docs/ma_swarm/media/comparison.png)

已在本分支根目录时，用 Docker 执行 `./swarm setup`、`./swarm test`、`./swarm evaluate`、`./swarm movie`。从空目录拉取、重新训练和查看 TensorBoard 的命令见[手册](docs/ma_swarm/README.md)。

---

![Crazyflow Logo](https://github.com/learnsyslab/crazyflow/raw/main/docs/img/logo.png)
--------------------------------------------------------------------------------
<div align="center">

  **Fast, parallelizable simulations of Quadrotor drones with JAX.**

  [![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org)
  [![arXiv](https://img.shields.io/badge/arXiv-2606.01478-b31b1b.svg)](https://arxiv.org/abs/2606.01478)
  [![Tests](https://github.com/learnsyslab/crazyflow/actions/workflows/testing.yml/badge.svg)](https://github.com/learnsyslab/crazyflow/actions/workflows/testing.yml)
  [![Ruff](https://github.com/learnsyslab/crazyflow/actions/workflows/ruff.yml/badge.svg)](https://github.com/learnsyslab/crazyflow/actions/workflows/ruff.yml)
  [![Docs](https://github.com/learnsyslab/crazyflow/actions/workflows/docs.yml/badge.svg)](https://learnsyslab.github.io/crazyflow)

</div>

Crazyflow is a research simulator for quadrotors. It runs batched, differentiable simulations on CPU and GPU via JAX, with analytical and abstracted dynamics for the Crazyflie 2.x family.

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
- **Abstracted dynamics** — simplified dynamics in three flavors fitted from real Crazyflie flight data
- **Modular pipelines** — step and reset are tuples of plain JAX functions; insert anything, anywhere
- **MuJoCo integration** — onscreen and offscreen rendering, raycasting, and contact detection via MJX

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
