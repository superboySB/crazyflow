# RAPTOR 公开权重与逐步推理

[实验首页](../README.md) · [权重与自测向量](../release/official) · [JAX 控制器](../raptor/official/__init__.py) · [上游复核程序](../raptor/official/reference.py) · [C++ 导出程序](../raptor/export.py)

这里复现 [RAPTOR 作者公开的预训练策略](https://github.com/rl-tools/raptor/tree/2c789dfcf16cc96fe697704492b3bf79dd2cc5a0)。每次调用接收 22 个浮点数，输出右前、右后、左后、左前四个独立电机的原始动作。CTBR 的四个分量则是总推力与三轴角速度目标。对照实验需要分别接入相应执行路径。

## 1. 先在 Docker 内做离线自测

在分支根目录执行。首次构建需要网络。测试只用 CPU、发布的 NPZ 文件和容器里的 Python。

```bash
CF_DEVICE=cpu ./dani setup
./dani test tests/test_raptor_official.py tests/test_raptor_export.py
CF_DEVICE=cpu ./dani python -c 'import jax, jax.numpy as j
from raptor.official import load_weights, reset, step
p = load_weights()
s = reset(p)
zero = j.zeros(3)
s, raw = jax.jit(step)(p, s, zero, j.eye(3), zero, zero, zero, zero, 0.0)
print(raw)
print(s.previous_action)'
```

单位姿态、零位置误差、零速度、零角速度和初始历史为零时，首步原始输出约为 `[0.042914, 0.101502, 0.109320, 0.012529]`。两行在这个例子中相同。新回合先调用 `reset`，回合内将返回的状态传给下一次调用。

## 2. 独立获取上游并核对转换

```bash
./dani reference
```

[脚本](../raptor/official/reference.sh) 单独启动可联网的只读 CPU 容器，在临时内存盘安装[固定版本且核对哈希的 HDF5 读取依赖](../raptor/official/reference.lock)，按固定摘要下载三份源文件。原始 Python 包只取未经修改的模块和内置 HDF5，调用作者的 `foundation_policy.Raptor()` 与 `evaluate_step()`。检查会对照仓库发布权重，生成 `outputs/official/{raptor.npz,vectors.npz,parity.json}`。运行过的 [复核报告](../release/official/parity.json) 保留版本与详细误差。日常飞行或训练无需执行该下载流程。

| 来源 | 用途 | SHA-256 |
|---|---|---|
| [foundation-policy 1.0.1](https://pypi.org/project/foundation-policy/1.0.1/) | 原版 NumPy 前向和 HDF5 | `6edd925757873a69beb9808678fa3cf9a474652fda6873146c45441d1fc208d4` |
| [包内 checkpoint.h5](https://github.com/rl-tools/foundation-policy-blob/blob/7ed9794865fec7d93ed864013c5c09d6757ef76b/checkpoint.h5) | 网络与第一组自测 | `db11f14ca2a8547f646d9baa57ccceaaff00b1be1c751b632641f514972355c5` |
| [原始 checkpoint.h](https://github.com/rl-tools/foundation-policy-blob/blob/7ed9794865fec7d93ed864013c5c09d6757ef76b/checkpoint.h) | 字节数组交叉核查 | `4d53ea19b19f4682282dfc2ebb8f1538a30323e0298cca31ba9d386b6a9960b1` |
| [PX4 policy.tar](https://github.com/rl-tools/px4-blob/blob/bc6683a9a2cff29bede2add18c0d7e3ac0cc9c27/policy.tar) | 固件权重与第二组自测 | `5327c83dc57f094ca1977a2533ebce318645be010e16b9354c96c337cd5c278b` |

[转换](../raptor/official/weights.py) 展平全连接层的单行偏置，保留权重矩阵的输出行、输入列布局及 GRU 门顺序。HDF5、旧头文件和 TAR 的 9 个参数张量逐字节一致，合计 2,084 个 FP32 数，即 8,336 字节，不包含参数名、封装或运行状态。用 `LAYERS` 指定顺序取小端连续数据，得到参数摘要 `d627b31374cbe2afe165a9275305e21be5861992c610ff99aecbf886ce7fb285`。加载时检查摘要、形状、类型和有限值，禁止 pickle。作者在 PyPI 包中标记 MIT，发布目录附 [PX4 权重的 MIT 声明](../release/official/LICENSE)。

### 两组序列核验

每组是两条各 500 步的独立序列，每组开始时复位一次。旧头文件和 TAR 的测试向量相同。HDF5 使用另一组输入。误差均取绝对值，分别对每组 4,000 个原始动作标量和 16,000 个隐状态分量统计。

| 测量 | HDF5 | PX4 TAR |
|---|---:|---:|
| 原版 Python 对内置输出，均值 | 1.079 × 10⁻⁷ | 1.021 × 10⁻⁷ |
| 原版 Python 对内置输出，最大 | 7.153 × 10⁻⁷ | 4.917 × 10⁻⁷ |
| JAX 对内置输出，最大 | 6.258 × 10⁻⁷ | 7.153 × 10⁻⁷ |
| JAX 对原版 Python，动作最大 | 7.153 × 10⁻⁷ | 7.153 × 10⁻⁷ |
| JAX 对原版 Python，隐状态最大 | 4.061 × 10⁻⁷ | 3.381 × 10⁻⁷ |
| 每步清空记忆后对内置输出，动作均值 | 0.3250 | 0.3200 |

HDF5 的原始动作范围约为 [−2.723, 3.347]，其中 1,491 个标量超出 [−1,1]。自测输入包含非正交的姿态矩阵，越界比例不能外推为飞行饱和率。CPU 复核使用 JAX 0.12.0.1、NumPy 2.5.5。并行归约、矩阵乘加和平台数学库会改变最低几位。

## 3. 一次控制更新

```mermaid
flowchart LR
  S["估计状态与目标"] --> T["目标航向坐标系"]
  T --> X["22 维观测"]
  X --> D["全连接 16 · ReLU"]
  D --> G["GRU 16"]
  H["上次主隐状态"] --> G
  G -- 每 10 ms 提交 --> H
  G --> A["线性头 4"]
  A --> L["逐电机限幅"]
  L --> M["Crazyflow 机械 RPM"]
  L --> F["上次动作或周期内均值"]
  F --> X
```

`observation` 接受世界 ENU、机体 FLU 的输入。旋转矩阵 R 将机体系列向量变换到世界系。设参考偏航角为 ψ，Q 为绕世界 Z 轴转 −ψ。参考位置、速度分别是 p*、v*。角度均为弧度。下表使用 Python 左闭右开切片。

| 下标 | 观测 | 默认处理 |
|---|---|---|
| 0:3 | Q(p − p*)，m | 逐轴限制到 ±0.5 |
| 3:12 | QR | 按行展开 |
| 12:15 | Q(v − v*)，m/s | 逐轴限制到 ±1 |
| 15:18 | 机体系角速度，rad/s | 保留三轴，不减偏航速度 |
| 18:22 | 上一步动作或均值 | 保留策略电机顺序 |

默认误差限制和首次上一步动作 0 来自 [PX4 v1.18.0 设置](https://github.com/PX4/PX4-Autopilot/blob/v1.18.0/src/modules/mc_raptor/mc_raptor.hpp#L112-L116)。若研究未经误差限制的输入，显式传入 `clip_errors=False`。直接使用 `policy(p, hidden, obs22)` 时，传入的 22 维特征保持原值，得到新隐状态和线性头原值。

当数据来自 PX4 时可调用 `observation_ned`。输入为 NED 世界系、FRD 机体系及 NED 偏航角。设 F = diag(1,−1,−1)，按 [原版 observe](https://github.com/PX4/PX4-Autopilot/blob/v1.18.0/src/modules/mc_raptor/mc_raptor.cpp#L344-L413) 对世界向量和角速度左乘 F，旋转矩阵取 FRF，目标偏航角取反，然后按上表计算。对同一物理场景，分别从 ENU 与 NED 输入应给出相同观测。[坐标测试](../tests/test_raptor_official.py) 用 83 组姿态、速度和非零参考偏航验证了这条关系。

### 网络与动作

输入层为 22 → 16 和 ReLU，记输出为 x。令 i = Wᵢₕ x、g = Wₕₕ h，各有 48 行，按 r、z、n 分成三组。前两组令 r、z 分别等于对应的 `sigmoid(g + i + bₕₕ + bᵢₕ)`。第三组按下式计算。

```text
n = tanh(r · (gₙ + bₕₕ,ₙ) + iₙ + bᵢₕ,ₙ)
h_new = z · h + (1 − z) · n
raw = W_out h_new + b_out
```

其中 · 表示逐元素乘。三个门共享一次输入与隐状态矩阵乘法。最后一层只有线性变换。初始隐状态是权重中的 16 维 `initial_hidden`，官方版本为全零，自训后可改变。

- [Crazyflow 机体适配](../raptor/plant.py) 的电机顺序与策略一致。令 `u = (clip(raw,−1,1)+1)/2`，在该机型的机械 RPM 下限和上限间线性插值，之后用机体模型更新实际转速、力和反扭矩。
- [PX4 Quadrotor X 分配](https://github.com/PX4/PX4-Autopilot/blob/v1.18.0/src/modules/mc_raptor/mc_raptor.cpp#L867-L894) 使用 `to_px4_motors(raw)`，即归一化后取 `[0,2,3,1]`。历史动作仍按原策略顺序保存。该函数只实现软件接口转换，未验证实机输出通道或驱动器。

### 高频执行与记忆

`ratio` 是 10 ms 内等间隔的策略调用次数，100、400、500 Hz 分别为 1、4、5。400 Hz 时，记 aₖ 为第 k 次推理后保留的动作。

| 调用编号 | 输入的历史动作 | 主隐状态 |
|---:|---|---|
| 0 | 复位值 | 提交 |
| 1 | a₀ | 仅用副本求值 |
| 2 | (a₀ + a₁) / 2 | 仅用副本求值 |
| 3 | (a₀ + a₁ + a₂) / 3 | 仅用副本求值 |
| 4 | (a₀ + a₁ + a₂ + a₃) / 4 | 提交 |
| 5 | a₄ | 仅用副本求值 |

这复现了 [RLtools 主状态与副本](https://github.com/rl-tools/rl-tools/blob/e43ae4bcda4556321a63f4eb5dcc826cd637aa39/include/rl_tools/inference/executor/operations_generic.h#L175-L204)和[历史动作聚合](https://github.com/rl-tools/rl-tools/blob/e43ae4bcda4556321a63f4eb5dcc826cd637aa39/include/rl_tools/inference/applications/l2f/operations_generic.h#L72-L101)在固定时钟下的规则。每次均执行新动作。返回的 `state.history` 是这次前向使用的均值，`state.previous_action` 是将于下次使用的新动作。默认历史限幅，设置 `clip_history=False` 可保留线性头原值。送入执行器的命令仍须限幅。该实现不模拟上游时间戳异常检查、调度抖动与异步传感器聚合。

另用 NumPy、SciPy 和原版网络独立构造同一时钟，对每个条件执行 16 路 × 100 步。100 Hz 使用两种历史规则，400、500 Hz 使用限幅历史。四组原始动作最大绝对误差均为 7.153 × 10⁻⁷，主隐状态和历史最大绝对误差均低于 8 × 10⁻⁷。这项检查覆盖时序逻辑，不涉及飞行器动力学。

## 4. 并行、梯度与自训模型

`reset(p, (N,))` 为 N 个独立世界初始化状态。其他张量保留相同的批次前缀，偏航角形状为 `(N,)` 或标量。工作负载固定时，在循环外加载权重并只编译一次。以下例子同时使用 `vmap`、`jit` 和 `grad`。

```bash
CF_DEVICE=cpu ./dani python -c 'import jax, jax.numpy as j
from raptor.official import load_weights, reset, step
p = load_weights()
def example(x):
    z = j.zeros(3)
    state, raw = step(p, reset(p), x, j.eye(3), z, z, z, z, 0.)
    return j.sum(raw ** 2)
value_grad = jax.jit(jax.vmap(jax.value_and_grad(example)))
loss, dx = value_grad(j.full((16, 3), 0.1))
print(loss.shape, dx.shape)'
```

预期打印 `(16,) (16, 3)`。自动测试另以中心差分检查穿过 9 次调用、3 次隐状态提交的梯度。若使用训练分支产生的新权重，调用 `from raptor.export import load_parameters` 和 `p = load_parameters(path)`，它保留形状、类型与有限值检查。官方 `load_weights` 还要求官方参数摘要一致。

## 5. 导出纯 C++ 并编译复核

从模型导出无框架依赖的 C++11 头文件。下例分别导出官方权重和主评测选中的自训权重。编译器使用项目的固件镜像，宿主无需编译器。若已构建过该镜像，可省去第一行。

```bash
docker build -t crazyflow:raptor-sitl firmware/
CF_DEVICE=cpu ./dani export --model release/official/raptor.npz --out outputs/official.hpp
CF_DEVICE=cpu ./dani export --model release/selected.npz --out outputs/policy.hpp
CF_DEVICE=cpu ./dani check-export release/official/raptor.npz
CF_DEVICE=cpu ./dani check-export release/selected.npz
./dani test tests/test_raptor_export.py
```

对其他模型，把导出与复核命令中的 `release/selected.npz` 换成对应的 `best.npz`。每个控制器实例单独分配状态，首步之前调用复位函数。

```cpp
#include "policy.hpp"

struct Controller {
    float hidden[cf_policy::hidden_size];
    Controller() { cf_policy::reset(hidden); }
    void tick(const float *observation, float *raw) {
        cf_policy::step(observation, hidden, raw);
    }
};
```

`step` 每次原地提交隐状态。高频中间步需先复制 16 个浮点数，再在副本上调用。调用方负责坐标变换、历史动作、时序与执行器映射。导出器用 9 位有效数字写入每个 FP32 常量，保留全部参数位。检查程序在临时目录中重新生成所给 NPZ 的头文件，编译后逐次核对四条序列，检查完成即清理临时文件。

### 官方与自训权重的独立复核

[自训模型](../release/selected.npz)采用 `random-43` 第 11,520 步的[验证最优参数](../release/runs/random-43/best.json)。两套模型使用相同的四条 500 步输入序列。每条序列开始时分别加载该模型的初始隐状态。JAX 和 C++ 从各自上一步的隐状态独立递推。每步比较限幅前的四个动作和更新后的 16 个隐状态分量。自训模型只复用官方的输入序列，参考输出由自训权重在 JAX 中重新计算。

| 模型与实测报告 | 动作平均绝对误差 | 动作最大绝对误差 | 隐状态平均绝对误差 | 隐状态最大绝对误差 |
|---|---:|---:|---:|---:|
| [官方](../release/official/cpp.json) | 1.175 × 10⁻⁷ | 7.153 × 10⁻⁷ | 6.275 × 10⁻⁸ | 7.786 × 10⁻⁷ |
| [自训](../release/official/trained-cpp.json) | 1.423 × 10⁻⁷ | 9.537 × 10⁻⁷ | 8.172 × 10⁻⁸ | 1.498 × 10⁻⁶ |

每套检查覆盖 8,000 个动作和 32,000 个隐状态标量。实测使用 g++ 12.2.0、C++11、`-O2 -fno-fast-math -ffp-contract=off`，两项最大绝对误差均须小于 10⁻⁵。报告中的 `tensor_sha256` 对应模型的九个浮点张量，`header_sha256` 对应实际编译的完整头文件。离线测试会用当前发布权重重新生成头文件并核对两项摘要。此项检查覆盖独立头文件和 JAX 的数值一致性，未验证固件调度、硬件资源时限与实机安全。
