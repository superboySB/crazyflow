# ScaleNav · 让 Crazyflie 听指令飞到门边

一条指令、一幅前视 RGB 画面、四面各 8×8 的测距阵列。上层预测机体系航点和停车概率，下层从 11 条候选命令中选择动作。Crazyflow 以 500 Hz 执行动力学，每 250 ms 重新观察并决策。

**45 个房间，157 条短程指令，3 个独立训练种子。** 同源测距加近场制动（`band`）成功 **397/471（84.29%）**，零碰撞，SPL 0.788。相同避障底座的 BC 成功 **392/471（83.23%）**，也零碰撞。按房间配对，成功率差为 +1.06 个百分点，95% 区间 [−1.75, +3.87]。这轮最明确的改善是测距与碰撞几何一致后，原来的 20 次碰撞全部消失。上层 JEPA 相对 BC 的优势仍需新房间验证。

![真实仿真回放。左侧是前视 3DGS，右侧为轨迹和航点，下方显示四面净空及播放进度。](reports/flight.gif)

下载后用浏览器打开 [交互回放](reports/flight.html)，无需下载模型或场景。点右上角切换策略，拖动进度条观察左前方边界。这个例子专门展示改测距的影响，选用同一房间、指令和种子 1。原 3DGS 测距在第 7 拍发生碰撞，直接使用同源测距（`aligned`）时 JEPA 第 21 拍成功停车，BC 第 19 拍误停。动图对应 `aligned`，表中的 `band` 还改变了避障网络的干预距离。俯视图和终点评分只在回放时绘制。

[准备数据](docs/setup.md) · [所有对照和置信区间](reports/room.md) · [避障训练](docs/tof_forks.md) · [独立避障报告](reports/tof_forks.md) · [钻缝分支](https://github.com/superboySB/crazyflow/tree/dani-jepa)

## 1. 离线复核结果

已有 Docker 环境可先在 CPU 复核逐场结果。新机器先阅读[环境与目录](docs/setup.md)，将仓库和 `NAV_ROOT` 放在数据盘。所有命令从本分支根目录运行。

```bash
export NAV_ROOT=/diff/dzp_is_sb/tencent-231/scale-nav
./nav build
./nav python scripts/summarize_room.py --verify
./nav python scripts/room_training.py
./nav python scripts/summarize_tof_forks.py --verify
```

上面三条校验分别复算 [各航次结局与 SPL](reports/room.json)、核对 [12 次上层训练的逐轮指标与选模](reports/training.json)，再复算 [独立避障结果](reports/tof_forks.json)。校验只读取发布包。需要实际复飞时，按[准备手册第 1、2 节](docs/setup.md)构建 Torch 镜像、取固定版本的源码、冻结视觉塔和 45 个有授权的场景，并恢复 [SigLIP 语言向量](assets/language)。`./nav fetch --metric` 要在 `./nav build` 之后运行。

## 2. 在一个房间里复飞

两个终端都设置同一 `NAV_ROOT`。终端 A 启动模型，看到 `wp-net-2 ready` 后保持运行。默认在 127.0.0.1 的 23200–23202 端口分别服务种子 0、1、2。两边均可用 `--port` 更改起始端口。

```bash
export NAV_ROOT=/diff/dzp_is_sb/tencent-231/scale-nav
NAV_GPU=0 ./nav torch scripts/room_suite.py serve band
```

终端 B 运行 0058_839911 房间的 3 条指令和 3 个种子，再把其中一条轨迹重渲染为自包含页面。浏览器打开数据盘上的 `runs/room/band/demo.html` 即可。额外的俯视边界不会发给模型。

```bash
export NAV_ROOT=/diff/dzp_is_sb/tencent-231/scale-nav
export NAV_GPU=1
./nav python scripts/room_suite.py demo band
./nav python scripts/replay_room.py --demo --trial JEPA=room/band \
  --output /nav/runs/room/band/demo.html
```

## 3. 跑完 45 个房间并对比 BC

保持终端 A 的 `band` 服务，在 B 执行第一行。跑完后在 A 用 Ctrl+C 停掉旧服务，改用 `serve band-bc`，再执行余下两行。每次完整运行包含 8 个分片，默认串行。显存足够时可在 `eval` 命令末尾加 `--jobs 4` 或 `--jobs 8`。中断后用原命令恢复。换权重或配置请用新的 `--run` 目录。

```bash
./nav python scripts/room_suite.py eval band
./nav python scripts/room_suite.py eval band-bc
./nav python scripts/summarize_room.py --trials band band-bc
```

结果保存在 `$NAV_ROOT/runs/room/{band,band-bc}/eval/`。`episode_results.jsonl` 逐拍记录姿态、指令、航点、各面最小测距和终止原因。`episode_reach.jsonl` 是离线停车诊断。**只有主动停车并通过原语义判定才算成功**，途经目标区、碰撞或超时均不算。汇总文件默认为 `$NAV_ROOT/runs/room.json`。可给 `room_suite.py` 的任一命令追加 `--dry-run` 查看完整参数。

[对照表](reports/room.md)列出了全部试验名。按上述方法分别跑 `splat`、`splat-bc`、`aligned`、`aligned-bc` 后，用以下命令检查测距和重建首页的三条轨迹。

```bash
./nav python scripts/check_clearance.py
./nav python scripts/replay_room.py
```

## 4. 训练与导出

先按[准备手册第 3 节](docs/setup.md)生成 650 个示教房间的训练与验证缓存。四种训练配方各自训练 3 个种子。基础上层由 `band` 与 `band-bc` 训练，其它单步实验复用同一份权重。`rate` 和 `rate-bc` 额外随机组合相邻动作，每段训练窗口随机使用一步或两步的转移。

```bash
export NAV_GPU=0
for trial in band band-bc rate rate-bc; do
  ./nav torch scripts/room_suite.py train "$trial"
  ./nav torch scripts/room_suite.py export "$trial"
done
./nav torch scripts/room_training.py --exports /nav/runs/dec21/export --output /nav/runs/my-training.json
```

训练快照在 `runs/dec21/upper`，部署模型在 `runs/dec21/export`。复飞新权重时给服务和评测两边都加 `--trained`，评测再加 `--run retrained`。`room_training.py` 的校验默认绑定发布权重，重训资料的使用方法见[实验说明](reports/room.md)。低层可先直接用发布权重，重新训练按[四向 ToF 手册](docs/tof_forks.md)准备动作分支与 500 Hz 飞行状态。

## 5. 模型输入与适用范围

- 上层用冻结的 SigLIP 和 DINOv2 图像塔、SigLIP 文本塔。训练借鉴 [Open Solved JEPA](https://github.com/vanwayplus/open_solved_jepa/tree/83d3af6bd679f65f5573591074dbd1e550533523)，学习给定动作后的表征变化，另有逆动力学、航点与停车损失。两组均训练 8 轮，每轮 472 步，初值、批次及验证准则匹配。每份上层训练网络 13,733,510 参数，部署保留 5,305,204，冻结视觉塔另计。
- 推理只保留上一拍未融合视觉编码，与当前编码等权平均。另用相对里程计维护起飞朝向和局部目标位置。初始航点限制在起飞前方 ±0.65 rad、至少 1.75 m 的示教范围。位移至少 1 m 后才允许停车，需连续两拍确认。这些先验适用于初始视野可见的短程任务。
- 这里固定高度约 0.35 m。RGB 始终来自 3DGS。`band` 测量的是飞机中心到已计入机体半径的可飞区域边界的距离。它借助仿真几何，不能直接当成真实 L5 传感器精度。控制器只见测距、相对航点、跟踪命令和上一拍命令，拿不到网格、真值目标或语义标签。
- 2,460 条训练示教来自 618 个房间，140 条验证示教来自另外 32 个房间。测试的 45 个房间与两者互斥。本分支多次查看过同一批测试结果，所有差值均属探索性比较。三个种子共享 157 条任务。跨版本的浮点舍入可能影响临界停车或碰撞。

本分支保留复现当前结果所需的程序、部署模型、文字缓存和逐场统计。原始场景、训练中间文件与 TensorBoard 目录留在数据盘。早期 ScaleNav 5B、目标图和 UMT5 对照可查阅[历史版本 a52c70f](https://github.com/superboySB/crazyflow/tree/a52c70f63cec3c08e4ee2dd5032440aad5f935f5)。
