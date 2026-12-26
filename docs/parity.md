# 3 对 3 排球如何判胜

这里复核 [HCSP 的 determine_game_result_3v3](https://github.com/thu-uav/HCSP/blob/009961b8f5702dd0c1c943cef0e01e09dfcd138d/hcsp/utils/volleyball/common.py#L499-L603) 对一帧场地状态的判罚。输入包括六架飞机坐标、非球拍击球与重复触球标志、球心和末次触球队。按近场一传、二传、进攻和远场同序排列，分别对应原函数的 2、3、4、5、0、1 号。比较时恢复原编号。

| 1,024 个固定测试状态 | 近侧胜 | 远侧胜 | 双方犯规 | 比赛继续 |
|---|---:|---:|---:|---:|
| 原版 PyTorch 与本分支 JAX | 244 | 228 | 178 | 374 |

三个布尔输出逐行完全一致。测试覆盖落地、界外、下网、越网、触球犯规及同时犯规。保留上游的严格不等式，例如球心处于边线外或恰好在边线上，落地按出界处理。球心到网平面距离低于 0.3 m、处于网宽内且高度低于 2.43 m 时算下网。命中和重复触球标志在这里是输入，见[比赛仿真](../hcsp/game.py)和[判罚实现](../hcsp/rules.py)。

本测试只验证给定状态的判罚。接触冲量、球拍碰撞检测、控制器和对手策略需要通过闭环回合另行评估。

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
