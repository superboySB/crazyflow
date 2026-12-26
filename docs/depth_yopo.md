# 两套冻结的单帧深度 YOPO

[回到 README](../README.md) · [闭环与推理](../rgb_yopo/depth_yopo.py) · [回归测试](../tests/test_rgb_depth.py) · [来源分支](https://github.com/superboySB/crazyflow/tree/961dea95ffe161fdae2304bfdf40e63aa98fd06b)

`dani-yopo` 单帧深度网络和 RGB 三阶段训练中的深度教师是两个独立模型。前者来自 YOPO-Simple 的 JAX 复现，使用 160 × 90 高密度轴向深度，后者使用 80 × 48 的教师深度。前者的输入也与四向 8 × 8 ToF 不同。两套独立 YOPO 权重都从随机参数训练，保持来源分支的归一化和推理流程。

## 从同一仓库提取权重

首次使用在仓库根目录执行。浅克隆只需额外获取固定提交一次。已有该提交时，全部步骤都能离线完成。

```bash
rev=961dea95ffe161fdae2304bfdf40e63aa98fd06b
git cat-file -e "$rev^{commit}" 2>/dev/null || git fetch --depth=1 --no-tags origin "$rev"
./fetch-yopo
./rgb-yopo python -m pytest -q tests/test_rgb_depth.py
```

[提取脚本](../fetch-yopo)用 Git 对象校验两份 NPZ，保存在忽略的 `data/rgb_yopo/`。推理加载时再次核对 SHA-256 后，才允许读取。新分支不重复打包这些二进制文件。只运行 RGB 模型可跳过此步，测试会跳过三项需要外部分支权重的检查。

| 本地文件 | 固定提交中的来源 | SHA-256 |
| --- | --- | --- |
| `yopo-default.npz` | 两阶段训练，`assets/yopo/jax/policy.npz` | `03ddc17211c2e87e039d3e633a0020a3367d44f92eed89542a5e6be31b19c055` |
| `yopo-epoch50.npz` | 第 50 轮，`assets/yopo/epoch50/epoch50.npz` | `2a23bc41a6e29985db58b383512a7ef61a1827d391fc721739816ed081ef7af6` |

## 哪些量保持一致

- **传感器。** 固连机体的相机按当前物理位置与姿态发射射线，前向分量为 1。像素 `(u, v)` 对应机体系 `(1, (80−u)/80, (45−v)/80)`。首个命中的轴向米值截断于 20 m，按来源分支的连续几何评测最近邻放大至 96 行，向下量化为 8 位再除以 255。网络没有碰撞信息、ESDF 或地图输入。
- **网络。** ResNet-18 的第一层接受单通道图像。9 维状态与每个格子的方向对齐，再与 3 × 5 视觉特征拼接。每格给出终点位置、速度、加速度和代价，仅执行预测代价最低的一条轨迹。两套权重都按相同流程解码。
- **机体与时间。** 与本分支 RGB 共用 10 Hz 重规划、参考状态、航向控制、50 Hz 跟踪器和 150 Hz 旋翼积分。YOPO 的名义速度为 6 m/s，基元最大长度 10 m，原始时长 10/6 s。名义速度相同也无法保证两种网络具有相同实飞速度。
- **跨任务限制。** 来源分支的 MuJoCo 评测使用运动学轨迹、33 Hz 重规划、5 m 到达半径和另一套接触判据。这里让同一架 Crazyflie 真实跟踪，统一按本分支的目标球与机体包络评分。尤其在无顶棚的短程任务，深度策略可能持续爬升，已绕开障碍仍未进入更小的目标球。原分支公布的森林和溶洞成功率不能直接填入这里的表格。

## 只降速和同时缩短基元有何区别

设置 `q = space_scale` 和 `r = 评测速度 / (6q)`，相对位移的变换为 `p(t) = q × p网络(rt)`。输入深度、目标位移、参考速度和参考加速度分别除以 `q`、`q`、`qr`、`qr²`，用网络原有的 20 m 深度上限量化。在时间 `rt` 采样五次轨迹，输出位移、速度和加速度分别乘以 `q`、`qr`、`qr²`。物理世界、碰撞半径与评分始终使用真实米制值。

| 设定 | 规划速度 | 相机物理量程 | 基元最大长度 | 轨迹时长 |
| --- | ---: | ---: | ---: | ---: |
| 原尺寸 `q=1`，接口默认值 | 3 m/s | 20 m | 10 m | 3.33 s |
| 对齐 RGB 基元 `q=0.5` | 3 m/s | 10 m | 5 m | 1.67 s |

在 128 条开发路线中，原尺寸的两阶段权重只通过 19 条，两类短程各为 0/32。短程起终点距离甚至小于原任务的 5 m 到达半径。将最大基元长度对齐到 RGB 后，同一权重通过 119 条、碰撞 0 次、超时 9 次。50 轮权重采用同样缩放后通过 89 条、碰撞 7 次、超时 32 次。缩放同时改变有效感知距离和策略隐含的安全余量，因此它是单独报告的部署设置。以上属于选型用开发数据。

## 核对 426 帧原始推理

使用来源分支记录的 6002 号溶洞全部 426 个时刻，对固定状态和图像分别运行来源模型与适配器。每套模型各核对 6,390 条候选。CPU 测得两套模型的最优编号各为 **426/426 一致**，代价最大绝对误差均为 0，终点状态各分量最大绝对误差均约为 9.54 × 10⁻⁷。这项核对覆盖单帧推理和终点解码。相机和闭环另由回归测试检查。

```bash
rev=961dea95ffe161fdae2304bfdf40e63aa98fd06b
mkdir -p outputs
refdir=$(mktemp -d outputs/yopo-reference-XXXXXX)
git show "$rev:crazyflow/yopo/model.py" > "$refdir/model.py"
git show "$rev:crazyflow/yopo/planner.py" > "$refdir/planner.py"
git show "$rev:assets/yopo/evaluation/cave-io.npz" > "$refdir/cave-io.npz"
./rgb-yopo python - "$refdir" <<'PY'
import sys
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from rgb_yopo import depth_yopo as adapter

ref = Path(sys.argv[1])
sys.path.insert(0, str(ref))
import model, planner

with np.load(ref / "cave-io.npz", allow_pickle=False) as data:
    depth = data["depth"].astype(np.float32)[..., None] / 255
    obs = data["obs"]
assert len(depth) == len(obs) == 426

@jax.jit
def source(weights, depth, obs):
    out, _ = model.apply(*weights, depth, planner.prepare_input(obs))
    return planner.decode(out, jnp.zeros((len(obs), 3)), jnp.broadcast_to(jnp.eye(3), (len(obs), 3, 3)))

predict = jax.jit(adapter.predict)
for weight in [adapter.DEFAULT, adapter.WEIGHT]:
    original, current = model.load(weight), adapter.load(weight)
    max_state = max_score = count = 0
    for begin in range(0, len(obs), 24):
        frames, states = depth[begin:begin+24], obs[begin:begin+24]
        end, scores = jax.device_get(source(original, frames, states))
        curve, costs = jax.device_get(predict(current, frames, states.reshape(-1, 3, 3)))
        max_state = max(max_state, np.max(abs(end - curve[:, :, 3:])))
        max_score = max(max_score, np.max(abs(scores - costs)))
        count += np.sum(costs.argmin(-1) == scores.argmin(-1))
    print(weight, max_state, max_score, count)
    assert count == 426 and max_state < 3e-5 and max_score < 1e-5
PY
```

参考 [YOPO-Simple](https://github.com/superboySB/YOPO/tree/efb91d61e6d0ef4d71f91a836831cbc3537b5a85) 与其[原许可](https://github.com/superboySB/crazyflow/blob/961dea95ffe161fdae2304bfdf40e63aa98fd06b/assets/yopo/original/LICENSE)。
