# 颠球的击球判定与奖励对照

将相同的两帧状态放入上游 [SingleJuggle](https://github.com/thu-uav/JuggleRL_train/blob/7ff6efb499e53b16dbaa024f2397f1101c7614ad/omni_drones/envs/pinball/single_juggle.py#L785-L974) 与本分支的 [events](../juggle/task.py)。固定 50 Hz、球半径 4 cm、拍半径 5 cm、拍心偏移 5.5 cm。使用 35 步有效击球间隔，关闭旋转奖励和距离裁剪，开启中心击球、水平位置与偏航项。向上游提供同一对动作归一化后的差值范数。

| 1,024 组状态对 | 检出击球 | 有效击球 | 达标顶点 | 间隔过短 | 终止 |
|---|---:|---:|---:|---:|---:|
| 原版 PyTorch 与本分支 JAX | 323 | 95 | 24 | 74 | 288 |

各列布尔值逐例相同，单步奖励最大绝对差为 7.63×10⁻⁶ 以内。列之间有重叠。样本包括第 3、4、15、16、30、31、35、36 步间隔、近拍但无明显速度变化、顶点过高或过低和场地越界。上游 `check_hit` 的防抖条件为间隔大于 3 步，判定过密时用小于等于 15 步，评测有效击球需大于 35 步。

该对照由人工构造的状态直接触发判据，覆盖上游 `_compute_reward_and_done` 中截至 `terminated` 的计算。质量没有直接进入判据，但会改变碰撞后的球速和飞机状态。不同球重的飞行结果必须分别评测。此处没有验证 PhysX 与本分支的冲量求解器等价。

## 在 Docker 中复核

在仓库根目录执行以下命令。常规测试直接读取随仓库提供的[输入与上游输出](../tests/reference.npz)，训练与评测镜像只需要 JAX。

```bash
CF_DEVICE=cpu ./dani setup
./dani test -s tests/test_upstream.py
```

如果要独立生成参考值，再运行以下命令。需联网下载 PyTorch CPU 版及指定版本的源文件。

```bash
./dani reference
```

[生成脚本](../scripts/reference.py) 校验固定提交的源文件 SHA-256 后，按函数名提取需要的语法树节点。容器运行原版张量运算，替换仿真器的状态读取，省去场景初始化和统计写回。使用 NumPy 种子 20261227、PyTorch 2.11.0 和 float32。参考文件写入 `outputs/reference.npz`，随后由 JAX 容器运行[同一项测试](../tests/test_upstream.py)。无须安装 Isaac Sim 或启动图形界面。

## 独立检查飞行器实现

本分支基于 [dani 的 7285978](https://github.com/superboySB/crazyflow/tree/7285978c51ff9bb16c3796e8ea6fb4beef07c5ea)，沿用该版本的 `crazyflow/control`、`dynamics`、`drones` 和 `sim`。可在同一容器里单独运行下列 418 项测试，检查控制器、参数化动力学与积分器。本次 CPU 复核全部通过。任务封装及权重的独立测试由 `./dani test` 运行。

```bash
./dani test tests/unit/control tests/unit/dynamics tests/unit/test_integrators.py
```
