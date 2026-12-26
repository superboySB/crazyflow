# 追逃任务的数值对照

[HideAndSeek](https://github.com/thu-uav/Multi-UAV-pursuit-evasion/blob/c1041e822e3e0fafbaad687de4e5093db0742e0b/omni_drones/envs/hide_and_seek/hideandseek.py) 与 [JAX 任务](../pursuit/task.py) 处理同一批 1,024 个状态。每例含三机、一个目标与六个柱位，部分柱位无效。测试包括距离达标但视线被遮挡、目标越过上下边界、速度超限和障碍接触。

| 检查量 | 原版计算 | 实测差异 |
|---|---|---:|
| 逐机遮挡 | 线段垂足、到直线距离、地上柱掩码 | 3,072 项完全一致，其中 1,120 遮挡 |
| 团队捕获 | 任一机距离小于 0.3 m 且无遮挡 | 1,024 项完全一致，其中 123 捕获 |
| 团队碰撞 | 机间、柱体、顶界或侧壁 | 1,024 项完全一致，其中 666 碰撞 |
| 目标受力 | 原函数 `_get_dummy_policy_prey` | 最大绝对差 0.015625，最大缩放误差 5.73×10⁻⁶ 以内 |
| 目标速度 | 从 `_pre_sim_step` 抽取写入速度的赋值语句 | 最大绝对差 4.77×10⁻⁷ m/s 以内 |
| 三机平均奖励 | `_compute_reward_and_done` 的奖励计算 | 最大绝对差 1.53×10⁻⁵ 以内 |

缩放误差分母为 max(1, |原值|)。越界时上游的边界力可达 10⁵，因此同时报告绝对差和缩放误差。保留原版对形状为 `[B,1,3]` 的力沿第 1 维取范数的行为。改成沿末维归一化会改变追逃难度。

上游的状态读写由固定张量代替，最近柱体和相对坐标根据这些张量计算。地面接触是额外报告的安全条件。对照覆盖单步决策所需的量，无法验证不同引擎积分后的轨迹始终相同。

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
