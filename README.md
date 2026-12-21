# ScaleNav · 飞机绕过障碍后，还记得要找什么吗？

[**看四组并排飞行（31 秒）**](reports/refocus.mp4) · [交互回放 375 条轨迹](reports/refocus.html) · [重训、复飞和消融手册](docs/refocus.md) · [钻缝分支](https://github.com/superboySB/crazyflow/tree/dani-jepa)

**同一起点，目标是右前方的储物柜。** 旧策略在到达前就停下了。新版在转向避让时保留原来的目标，重新对准后再根据 RGB 更新航点。视频左右两边使用相同的四向 ToF 避障网络。下载仓库后双击 `reports/refocus.html`，选择第 2 例、种子 2，在两版策略间切换。拖动时间条能看到航点和机体如何移动。第 23 例种子 0 还可以看到飞机一直找不到出路的情形。

## 最新结果 · 短程指令导航

[Open Solved JEPA](https://github.com/vanwayplus/open_solved_jepa) 用于上层的动作条件转移训练。每个窗口四帧，连续递推三次，同时约束不同观测下预测的终点。飞行时只融合相邻两拍的视觉表征，使用里程计把航点保持在起飞坐标系中。绕开障碍后，**方向跟随新画面快速修正，剩余距离缓慢更新**。BC 使用同样的视觉塔、几何监督、航点规则、四向 ToF 权重和动力学。

| 三种子成功次数 | 旧短程 JEPA | 新 JEPA `guj` | 同设置 BC `gub` | JEPA 相对 BC |
|---|---:|---:|---:|---:|
| 71 个直线受阻起点 | 86/213 | **131/213** | 125/213 | +2.82 个百分点 |
| 其中首帧可辨的 25 个 | 42/75 | **62/75** | 58/75 | +5.33 个百分点 |
| 原基准 157 条指令 | 398/471 | **405/471** | 389/471 | +3.40 个百分点 |
| 另抽 29 个受阻起点 | 10/87 | **20/87** | 19/87 | +1.15 个百分点 |

表内均零碰撞。旧 JEPA 只改跟踪策略就可达到 126/213。**大部分收益来自航点更新和脱困。** 对比先固定的新版，分开更新后，在双方都越过阻挡末端投影且都有航点的 158 对里，平均平面误差从 1.210 m 降至 1.078 m。原基准 SPL 从旧版 0.791 降到 0.774。71 例中对 BC 的成功率差 95% 区间为 [−2.26, +8.85] 个百分点，仍不能断言稳定领先。

训练、验证、测试房间互斥。绕障起点沿用测试房间和指令，71 例多次参与调参。先固定的 `gsj` 在 71 例比同设置 BC 多成功 13 次，在追加的 29 例反而少 3 次。`guj` 是看过这批结果后追加的实验。新起点的独立首帧复核只有 4/29 能确认目标。全部数据及负结果见[11,726 次飞行](docs/refocus.md)、[转移训练](docs/consistent.md)、[视角偏移训练](docs/offset.md)和[失败分析](docs/reacquisition.md)。

**想复飞新版**，先按[准备手册](docs/setup.md)完成前两节，两个终端设置同一数据盘 `NAV_ROOT`，按下列命令运行。先等 A 的六个端口就绪。BC 用 `assets/consistent/bc` 与 `gsb=slide gub=bearingfree` 替换两端对应参数。训练和汇总见[完整步骤](docs/refocus.md#复现)。

```bash
# 终端 A
NAV_GPU=0 ./nav torch scripts/refocus_suite.py serve \
  --checkpoints assets/consistent/jepa --trials gsj=slide guj=bearingfree

# 终端 B
NAV_GPU=1 ./nav python scripts/refocus_suite.py fly \
  --checkpoints assets/consistent/jepa --trials gsj=slide guj=bearingfree --jobs 4
```

## 旧版演示 · 关闭四向避障会发生什么？

[**观看五段绕障 MP4（720p，49 秒）**](reports/detours.mp4) · [离线播放器](reports/flight.html) · [重飞五个场景](docs/detours.md) · [筛选与训练](docs/short.md) · [钻缝分支](https://github.com/superboySB/crazyflow/tree/dani-jepa)

[![Crazyflie 在五个房间辨认目标并绕障。左侧为 3DGS 前视画面，下方是四向净空，右侧叠加关闭避障后的碰撞位置。](reports/flight.gif)](reports/detours.mp4)

**第一段从卡丁车赛道起飞。** 右前方就是红色卡丁车，直飞会碰到赛道边界。相同的航点网络和起飞姿态，关闭四向避障时 1.52 秒发生碰撞，打开后飞机向侧面绕行，5.50 秒主动停车。视频还展示了柜子、站立的人、婚纱和花束。下载仓库后直接打开 `reports/flight.html` 即可按章节跳转，请保留同目录的 `detours.mp4`。

飞机每 250 ms 接收一幅 3DGS 前视 RGB 和四面各 8×8 的模拟测距。上层根据指令和画面给出局部航点及停车概率，下层从 11 条候选命令中选择动作。Crazyflow 以 500 Hz 积分。俯视图中的青线和橙线分别来自开启、关闭避障的两次闭环飞行。五段均选自成功绕行且关闭避障会碰撞的样例。

### 旧短程基线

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
./nav python scripts/summarize_refocus.py --verify
./nav python scripts/summarize_consistent.py --verify
./nav python scripts/summarize_offset.py --verify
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

旧版五段视频中的模型按[短程重训步骤](docs/short.md)重新构建训练窗口，用 `--short-routes` 选出示教。以下命令用于全量对照。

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

## 6. TODO 机载模型轻量化

**当前 `guj` 在线推理需要 185.03M 参数，对小型无人机仍然偏大。** 两个冻结的视觉编码器合计 179.46M，占在线参数的 **97.0%**。建议先精简视觉输入，保留现有 JEPA 转移训练和四向 ToF 避障策略，便于判断轻量化对绕障后目标定位的影响。

### 单个策略的参数量

按[推理服务](scripts/serve_metric.py)加载的 PyTorch 模块逐项统计，1M 为 100 万个参数。三个种子分别评测，单次飞行只用其中一个。`guj` 和同设置 BC `gub` 的部署参数量相同。

| 模块 | 参数量 | 使用方式 |
|---|---:|---|
| [SigLIP Base 视觉编码器](scale_nav/visual_features.py) | 92,884,224 | 冻结，每拍提取 RGB 特征 |
| [DINOv2 Base 视觉编码器](scale_nav/visual_features.py) | 86,580,480 | 冻结，每拍提取 RGB 特征 |
| [JEPA 航点与停车网络](assets/consistent/jepa/wp-0/selected.json) | 5,305,204 | 融合视觉、指令与航向，预测航点和停车概率 |
| [四向 ToF 避障网络](scale_nav/tof_transition.py) | 261,318 | 独立训练，飞行时冻结 |
| **在线推理合计** | **185,031,226** | **按 FP16 估算，仅权重约 353 MiB** |
| [SigLIP 文本编码器](scripts/cache_language.py) | 110,271,744 | 冻结，当前评测预先缓存每条指令的 768 维特征 |
| **连同文本编码器合计** | **295,302,970** | **按 FP16 估算，仅权重约 563 MiB** |

[上层训练网络](scripts/train_consistent.py)共 13,733,510 个参数。[导出时](scale_nav/metric_transition.py)移除转移预测器、逆动力学等训练专用模块，保留上表中的 5,305,204 个参数。原图和水平镜像共享权重，但都会增加推理计算量。表中容量不含激活值、缓存和运行时开销，实际峰值内存需在目标硬件上测量。

### 建议的实验顺序

- [ ] **先测单视觉编码器。** 分别只用 SigLIP、只用 DINOv2。将训练和推理的特征选择同步改为单路，空间编码器输入从 1,536 维改为 768 维，重新训练航点网络。保持镜像推理、文本特征、`bearingfree` 航点更新和 ToF 权重一致，单独比较两个视觉编码器的贡献。
- [ ] **再训练轻量学生模型。** 用双视觉编码器的 `guj` 作为教师，尝试 DINOv2 Small 或 MobileNetV3。先蒸馏视觉状态、航点和停车概率，再单独加入动作条件下的三步潜状态蒸馏。保留真实动作和示教监督。可将整套在线网络 **10M 参数以内** 作为探索目标，当前尚未验证。
- [ ] **最后验证机载开销和导航效果。** 在同一设备上分别测试关闭镜像推理、FP16 和 INT8，记录峰值内存及从传感器输入到控制输出的 P95 延迟，对照 4 Hz 的 250 ms 控制周期。按[复飞手册](docs/refocus.md)固定三个种子和同一批起点，比较成功率、SPL、碰撞、误停及共同过障样本的航点误差。用验证集选型，再用未参与调参的新场景复核。
