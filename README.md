# ScaleNav · 让 Crazyflie 看懂指令，绕过眼前的障碍

[**观看五段绕障 MP4（720p，49 秒）**](reports/detours.mp4) · [离线播放器](reports/flight.html) · [重飞五个场景](docs/detours.md) · [筛选与训练](docs/short.md) · [钻缝分支](https://github.com/superboySB/crazyflow/tree/dani-jepa)

[![Crazyflie 在五个房间辨认目标并绕障。左侧为 3DGS 前视画面，下方是四向净空，右侧叠加关闭避障后的碰撞位置。](reports/flight.gif)](reports/detours.mp4)

**第一段从卡丁车赛道起飞。** 右前方就是红色卡丁车，直飞会碰到赛道边界。相同的航点网络和起飞姿态，关闭四向避障时 1.52 秒发生碰撞，打开后飞机向侧面绕行，5.50 秒主动停车。视频还展示了柜子、站立的人、婚纱和花束。下载仓库后直接打开 `reports/flight.html` 即可按章节跳转，请保留同目录的 `detours.mp4`。

飞机每 250 ms 接收一幅 3DGS 前视 RGB 和四面各 8×8 的模拟测距。上层根据指令和画面给出局部航点及停车概率，下层从 11 条候选命令中选择动作。Crazyflow 以 500 Hz 积分。俯视图中的青线和橙线分别来自开启、关闭避障的两次闭环飞行。五段均选自成功绕行且关闭避障会碰撞的样例。

## 结果速览

短程训练从 2,460 条示教中保留 1,164 条。按路程、转角、初始水平视场和终点持续离开视野的时间过滤，尽量减少长程记忆需求。验证集和测试房间保持不变。每个起点配对三个训练种子，以下两列共用四向避障，碰撞均为零。

| 评测 | 短程 JEPA | 短程 BC | 关闭避障后的短程 JEPA |
|---|---:|---:|---:|
| 原基准，45 个房间、157 条指令 | **398/471（84.50%）** | 381/471（80.89%） | 未测 |
| 新绕障起点中，首帧目标可辨的 25 例 | **42/75（56.00%）** | 42/75（56.00%） | 9/75 成功，50 次碰撞 |
| 新绕障起点全部 71 例，含上述 25 例 | **86/213（40.38%）** | 79/213（37.09%） | 30/213 成功，118 次碰撞 |

在原基准上，短程 JEPA 相对短程 BC 提高 **3.61 个百分点**，按房间配对的 95% 区间为 [+0.78, +6.67]。全量训练的 JEPA 在这里成功 397/471，在首帧可辨组成功 47/75。缩短示教后，原验证集的加权航点误差从 0.6654 m 升至 0.8276 m。**新起点上的主要收益来自避障**，短程 JEPA 与 BC 在首帧可辨组打平。[逐拍复核](docs/detours.md)显示，短程 JEPA 的 33 次失败中，仅 1 次曾在决策时刻进入可成功停车的位置。

新起点复用测试房间、目标和指令，参考最短路均不超过 4.76 m。换位置后可能有遮挡或方位歧义，所以分别报告[首帧复核](assets/detours/visibility.json)与全部压力测试。可见性复核和回放选择都未用于训练。这里的净空按判碰网格模拟，无法据此推断实体传感器上的表现。

[准备数据](docs/setup.md) · [1,704 次绕障飞行](docs/detours.md) · [短程训练及原基准结果](docs/short.md) · [全量训练与测距对照](reports/room.md) · [避障训练](docs/tof_forks.md) · [独立避障报告](reports/tof_forks.md)

## 1. 离线复核结果

在 Linux 上用 Git 和 Docker 运行。将仓库和 `NAV_ROOT` 置于数据盘。有兼容镜像时按[环境说明](docs/setup.md)设置镜像名并跳过构建。以下检查只读取发布文件，无需场景和 GPU。

```bash
git clone --branch scale-nav https://github.com/superboySB/crazyflow.git
cd crazyflow
export NAV_ROOT=/diff/dzp_is_sb/tencent-231/scale-nav
./nav build
./nav python scripts/summarize_detours.py --verify
./nav python scripts/detour_reach.py --verify
./nav python scripts/summarize_short.py --verify
./nav python scripts/summarize_room.py --verify
./nav python scripts/room_training.py
./nav python scripts/summarize_tof_forks.py --verify
```

## 2. 在五个房间复飞

先按[准备手册第 1、2 节](docs/setup.md)取得固定版本源码、冻结视觉塔和获授权场景，恢复 SigLIP 文本缓存。两个终端使用同一 `NAV_ROOT`。终端 A 启动短程 JEPA 服务，等三个端口均显示 ready。

```bash
NAV_GPU=0 ./nav torch scripts/detour_suite.py serve short-jepa
```

在终端 B 执行以下命令。输出在 `$NAV_ROOT/runs/detours/media`。完整复飞四组和只用已发布记录重新渲染的方法见[绕障实验手册](docs/detours.md)。

```bash
export NAV_ROOT=/diff/dzp_is_sb/tencent-231/scale-nav
NAV_GPU=1 ./nav python scripts/detour_suite.py fly short-jepa --demo
NAV_GPU=1 ./nav python scripts/render_detours.py --flights /nav/runs/detours/flights
./nav python scripts/detour_movie.py
```

## 3. 在原始 45 个房间对比 BC

**短程模型**的完整复飞、训练 ID 与权重校验见[短程实验手册](docs/short.md)。以下为**全量训练**的历史基线，用于隔离测距方式和避障底座的影响。先在终端 A 停掉短程服务，运行 `NAV_GPU=0 ./nav torch scripts/room_suite.py serve band`。在 B 设置 `export NAV_GPU=1`，执行第一行。随后在 A 按 Ctrl+C 改用 `serve band-bc`，再在 B 执行余下两行。默认串行运行八个分片，显存足够时可以在 `eval` 末尾加 `--jobs 4`。更换权重时使用新的 `--run` 目录。

```bash
./nav python scripts/room_suite.py eval band
./nav python scripts/room_suite.py eval band-bc
./nav python scripts/summarize_room.py --trials band band-bc
```

结果保存在 `$NAV_ROOT/runs/room/{band,band-bc}/eval/`。`episode_results.jsonl` 逐拍记录姿态、指令、航点、各面最小测距和终止原因。`episode_reach.jsonl` 是离线停车诊断。**只有主动停车并通过原语义判定才算成功**，途经目标区、碰撞或超时均不算。汇总文件默认为 `$NAV_ROOT/runs/room.json`。可给 `room_suite.py` 的任一命令追加 `--dry-run` 查看完整参数。

[对照表](reports/room.md)列出了全部试验名。按上述方法分别跑 `splat`、`splat-bc`、`aligned`、`aligned-bc` 后，用以下命令检查测距并重建 0058_839911 房间的三条历史对照轨迹。

```bash
./nav python scripts/check_clearance.py
./nav python scripts/replay_room.py
```

## 4. 训练与导出

视频中的模型按[短程重训步骤](docs/short.md)重新构建训练窗口，用 `--short-routes` 选出示教。以下命令用于全量对照。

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

- 上层用冻结的 SigLIP 和 DINOv2 图像塔、SigLIP 文本塔。训练借鉴 [Open Solved JEPA](https://github.com/vanwayplus/open_solved_jepa/tree/83d3af6bd679f65f5573591074dbd1e550533523)，学习给定动作后的表征变化，另有逆动力学、航点与停车损失。两组均训练 8 轮，全量每轮 472 步，短程每轮 199 步，初值、批次及验证准则匹配。每份上层训练网络 13,733,510 参数，部署保留 5,305,204，冻结视觉塔另计。
- 推理只保留上一拍未融合视觉编码，与当前编码等权平均。另用相对里程计维护起飞朝向和局部目标位置。初始航点限制在起飞前方 ±0.65 rad、至少 1.75 m 的示教范围。位移至少 1 m 后才允许停车，需连续两拍确认。这些先验适用于初始视野可见的短程任务。
- 这里固定高度约 0.35 m。RGB 始终来自 3DGS。`band` 测量的是飞机中心到已计入机体半径的可飞区域边界的距离。它借助仿真几何，不能直接当成真实 L5 传感器精度。控制器只见测距、相对航点、跟踪命令和上一拍命令，拿不到网格、真值目标或语义标签。
- 2,460 条训练示教来自 618 个房间，140 条验证示教来自另外 32 个房间。测试的 45 个房间与两者互斥。本分支多次查看过同一批测试结果，所有差值均属探索性比较。三个种子共享 157 条任务。跨版本的浮点舍入可能影响临界停车或碰撞。

本分支保留复现当前结果所需的程序、部署模型、文字缓存和逐场统计。原始场景、训练中间文件与 TensorBoard 目录留在数据盘。早期 ScaleNav 5B、目标图和 UMT5 对照可查阅[历史版本 a52c70f](https://github.com/superboySB/crazyflow/tree/a52c70f63cec3c08e4ee2dd5032440aad5f935f5)。
