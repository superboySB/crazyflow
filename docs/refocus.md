# 短程 VLN · 绕完障碍，怎么找回指令里的目标？

[四段前后对照视频](../reports/refocus.mp4) · [离线三路回放](../reports/refocus.html) · [逐航次结局](../reports/refocus.json) · [过障配对](../reports/refocus_pairs.json) · [上层训练](consistent.md) · [偏移视角训练](offset.md)

**建议先看储物柜。** 两次从相同位置起飞，四面测距与底层权重一致。左边保留旧版目标跟踪，右边在避让时降低视觉更新强度，重新对准后加快修正。另三段的目标是按摩椅、卡丁车和立式空调。四段从旧版失败、新版成功的种子 0 日志中挑出，两段为误停，两段为超时。超时录像截到新版停机时，评分使用完整 25 秒。

视频右侧用 `gsj`。打开本地 `reports/refocus.html` 可在固定方案和追加的分开更新方案之间切换。按起点和种子同步三个策略，左右键每次移动 250 ms，点时间条可跳到某次干预。第 12 例种子 0 只有固定方案的 JEPA 成功，第 23 例种子 0 的两种固定方案均超时。页面包含 25 个可辨起点 × 3 个种子 × 5 个不同策略的 **375 条轨迹**，失败样本全部保留。◇ 表示融合后的语言目标估计。侧移时飞机临时跟踪另一个局部点。橙色段表示 ToF 对当时基础指令的水平修正超过 1 cm，未计入侧移动作本身。

## 先看结论

| 任务 | 旧 JEPA / BC | 固定方案 JEPA / BC | 分开更新 JEPA / BC |
|---|---:|---:|---:|
| 71 个绕障起点，26 个房间 | 86 / 79 | **129 / 116** | **131 / 125**，各 213 次 |
| 其中 25 个首帧可辨起点，12 个房间 | 42 / 42 | **61 / 54** | **62 / 58**，各 75 次 |
| 原 157 条任务，45 个房间 | 398 / 381 | 402 / 395 | 405 / 389，各 471 次 |
| 追加 29 个起点，16 个房间 | 10 / 10 | 18 / 21 | 20 / 19，各 87 次 |

- **实际增益的来源。** 旧 JEPA 原样换跟踪策略就从 86 升到 126。相同跟踪器配合重新训练的跨步 JEPA 后为 129。新增训练目标单独带来的闭环改善尚不稳定。旧版首帧可辨组 33 次失败中只有 1 次越过阻挡末端投影，详见[失败定位](reacquisition.md)。
- **和 BC 公平比较。** 固定方案 `gsj` 对 `gsb` 为 60.56% 对 54.46%，仅前者成功 21 次，仅后者成功 8 次，相差 +6.10 个百分点，按房间重采样的 95% 区间 [+2.12, +10.95]。可辨组 81.33% 对 72.00%，9 胜 2 负，差值区间 [0, +18.06]。分开更新后两组都进步，`guj` 对 `gub` 为 61.50% 对 58.69%，差值区间 [−2.26, +8.85]。
- **新起点检查。** 先固定 `gsj/gsb` 与旧权重和旧规则，再用新随机种子生成[另一批位置](../assets/detours/resampled.json)。固定方案相对旧 JEPA 多成功 8 次，没丢掉旧版的成功例。和同设置 BC 比少成功 3 次，95% 区间 [−11.77, +3.57] 个百分点。新清单复用测试房间，20 条原任务，直线阻挡仍至少 0.55 m，可行最短路 2.77–4.71 m。每个起点与原清单里同一房间的所有起点至少相隔 0.50 m。[只看首帧和指令的独立复核](../assets/detours/resampled_visibility.json)仅确认 4 个可辨起点，其中 `gsj/gsb` 同为 3/12。这个子集太小，不能据此解释其余 25 个起点的失败。
- **代价和适用范围。** 原基准固定方案对 BC 的成功率差是 +1.49 个百分点 [−2.02, +4.92]。从旧 JEPA 到固定方案，原基准 SPL 从 0.791 降至 0.766，超时由 2 增至 10。分开更新后为 405/471、SPL 0.774、7 次超时，对同设置 BC 多成功 16 次，差值 +3.40 个百分点 [+0.23, +6.47]。在追加起点相对 BC 仅多一次，差值 +1.15 个百分点 [−6.17, +9.68]。 这些都是仿真结果。测距与判碰共享导航网格，没有模拟透明材质、真实传感器噪声或飞行器外形的全部细节。

## 如何更新目标

使用 [Open Solved JEPA](https://github.com/vanwayplus/open_solved_jepa) 的动作条件转移、逆动力学、居中语义切向量、CKA 和防坍缩正则，在本项目加入三步递推与跨视角航点一致性。冻结 SigLIP 图文塔和 DINOv2。每个短窗口有四帧和三个真实动作。三步递推将上一步预测的潜状态传给下一步，未来目标停止梯度。真实动作在 5,194 个验证窗口上的三步 MSE 为 0.1084，打乱动作 0.2656，复制起始状态 0.2234。具体上游版本、改动、损失和梯度核验见[训练说明](consistent.md)。

飞行时每 250 ms 输入 RGB、原指令、相对起飞的航向、里程计、四面 8×8 模拟净空和上一拍控制量。视觉只融合当前和前一拍，跨拍保留二维位置和目标、少数计数器与临时点。训练专用的转移预测器已移除。BC 和 JEPA 的部署头均为 5,305,204 个参数。两者共享 [ToF 底座](../assets/tof/transition-progress-static.pt)、同一停车条件、镜像推理和相同控制预算。判碰与动力学为 500 Hz。参考终点、受阻位置、真实语义区域和回放标注仅用于模拟与评分。

1. **触发。** 上一拍执行平移和基础平移相差超过 1 cm，且当时离起点小于 1.75 m，触发绕行模式。将起飞坐标系中的估计目标半径下限从 1.75 m 提到 3.4 m，将允许停车的最小起飞位移由 1 m 提到 2.55 m。3.4 m 来自短程训练示教起终点直距中位数的取整。半径从起点算，和飞机到目标的剩余距离不同。
2. **修正。** 常规视觉融合权重 0.08。绕行时降为 0.025，防止机头转向侧面时覆盖旧目标。连续两拍未被干预，估计目标在机头前方且前向分量超过横向绝对值的 1.5 倍时，升到 0.30。
3. **脱困。** 受干预且朝目标推进不足 4.5 cm 时计数加一，其他拍减二，最低为零。达到 6、距估计目标仍超过 0.85 m 且当前没有侧移动作时，读左右 ToF 中间两行中位数，向更空的一侧设置临时点，前移 0.22 m、侧移 0.95 m。保留语言目标，最多执行 8 拍，距临时点 0.25 m 内提前交还控制。侧移中禁止停车。
4. **分开更新。** `bearing` 在重新正对且视角稳定时，取快速融合向量的方向，剩余距离按旧值 92% 和新视觉距离 8% 单独更新。`bearingfree` 再解除 3.4 m 的目标半径约束。当没有临时点、连续两拍无干预、离起点至少 1.60 m 且前向分量超过横向绝对值的 0.9 倍时恢复原 1.75 m 下限，保留 2.55 m 停车门槛。该方案在看过 29 个新起点的固定方案成绩后追加，单列报告。
5. **评分。** 允许停车后，靠近估计目标 0.65 m 内时给停车概率 1，否则使用网络输出。连续两次至少 0.5 执行 STOP。按原任务语义标准评分，视频里的物体任务要求主动停机且机体距目标占地轮廓至多 1.25 m，无末帧朝向要求。走过目标、贴近参考点或耗尽 100 步均不能单独算成功。

## 过障后定位和停车分开统计

按机体沿起点至参考点连线方向的投影，记录首次越过直线上最后受阻位置且还有动作的时刻。表中只比较双方都有该时刻的相同起点和训练种子。两侧路径和观测可以不同。这个投影是事后分析指标，不保证绕行已经结束。每行按左方法 / 右方法排列。

| 比较 | 共同样本 | 方位绝对误差 ° | 距离绝对误差 m | 平面航点误差 m |
|---|---:|---:|---:|---:|
| 固定 / 旧 JEPA，全部 | 105 | 38.86 / 40.17 | 0.568 / 0.506 | 1.330 / 1.260 |
| 固定 JEPA / 固定 BC，可辨 | 51 | 23.87 / 26.76 | 0.577 / 0.594 | 0.900 / 0.995 |
| 固定 / 关闭动态视觉增益，可辨 | 53 | 23.40 / 27.16 | 0.576 / 0.492 | 0.891 / 0.844 |
| 分开更新 / 固定，全部 | 158 | 36.40 / 37.99 | 0.482 / 0.557 | **1.078 / 1.210** |
| 分开更新 / 固定，可辨 | 55 | 20.52 / 23.52 | 0.477 / 0.558 | **0.718 / 0.881** |
| 分开更新 / 旧 JEPA，全部 | 105 | 38.19 / 40.17 | 0.477 / 0.506 | 1.202 / 1.260 |
| 分开更新 / 旧 JEPA，可辨 | 30 | 23.10 / 24.13 | 0.526 / 0.376 | 0.792 / 0.718 |
| 分开更新 JEPA / 同设置 BC，全部 | 147 | 36.65 / 38.01 | 0.495 / 0.479 | 1.098 / 1.123 |

分开更新相对固定方案的平面误差差值区间为 [−0.202, −0.060] m，可辨组 [−0.291, −0.047] m。相对旧 JEPA 的全部 105 对为 [−0.137, +0.022] m。可辨组中旧 JEPA 有 43 次进入语义成功区域，固定方案 62 次，分开更新 63 次。三者成功停车 42、61、62 次。主要进展是让更多航次到达可停车区域。相对旧版，双方都能过障的少数简单场景仍有距离估计偏差。完整的配对数、进区、停滞和一秒后误差见[逐组诊断](../reports/refocus_pairs.json)。

## 对照实验

从 2,460 条示教按[短程条件](short.md)保留 1,164 条，覆盖 513 个房间、38,173 个四帧窗口。原验证 140 条保持不变，用于独立选轮。所有测试房间均与训练及验证房间互斥。完成 5 组从头训练 × 3 种子 × 8 轮和 7 组偏移微调 × 3 种子 × 4 轮。BC 保留同样的跨视角几何监督，去掉整套转移辅助损失，因此 JEPA 对 BC 同时改变多个训练目标。

所有表格按起点、训练种子和仿真种子配对。共 **11,726 次新飞行**，含初筛 710、主清单 36 × 213、原基准 6 × 471、追加起点 6 × 87。旧版结果从发布报告读取，没有把旧飞行重复计数。25 个可辨起点是 71 个的子集。评测复用房间和目标，71 例被多次用于选择规则。额外 29 个起点只对事先固定的方案起到位置复查作用。95% 区间按房间有放回抽样 10,000 次，同房间所有起点及三个种子一起抽取。区间未校正多重比较，结果用于探索，仍需要新场景验证。

### 第一轮仅用旧 JEPA 的种子 0

每个方法飞相同的 71 个起点，括号内是其中 25 个可辨起点的成功数。原跟踪 31（13）。只延后停车 `brake` 37（16），只增加目标半径下限 `range` 33（14），同时调整 `reach` 39（17），仅首帧和里程计 `hold` 28（14），`slow` 34（16），`fast` 38（15），`align` 38（15），`median` 41（18），`fixed` 31（10），`relock` 38（15）。`fixed` 使用正前方 3.4 m 的航点，仍使用模型停车。具体参数见[规则表](../scale_nav/refocus.py)。所有初筛均无碰撞。

### 同一跟踪规则下换权重

以下全部使用 `slide`。每行按 71 × 3 计分，括号内为可辨组成功数。各行没有碰撞。

| 权重来源 | JEPA | BC | JEPA SPL |
|---|---:|---:|---:|
| 旧短程 `ssj/ssb` | 126（58） | 118（55） | 0.496 |
| 本轮单步基准 `baj` | 131（57） | — | 0.509 |
| 增加几何一致性 `cxj` | 126（57） | — | 0.500 |
| 增加三步递推 `trj` | 127（55） | — | 0.499 |
| 几何一致性和三步递推 `gsj/gsb` | 129（61） | 116（54） | 0.508 |
| 偏移监督和配对一致性 `osj/osb` | 121（54） | 112（54） | 0.492 |
| 偏移监督再加远端权重 `fsj/fsb` | 130（61） | 116（56） | 0.512 |

固定方案相对 `baj` 的成功率差为 −0.94 个百分点 [−4.38, +2.83]，相对 `ssj` 为 +1.41 [−0.51, +3.59]。偏移训练的短程验证远端误差从 0.583 m 降到 0.555 m。相应闭环结果接近固定方案。权重训练和单帧定位消融见[偏移视角实验](offset.md)。

### 同一批重新训练的权重下换航点规则

| 规则和标签 | JEPA 全部（可辨） | BC 全部（可辨） | JEPA 误停 / 超时 / 碰撞 | JEPA SPL |
|---|---:|---:|---:|---:|
| 原跟踪 `gj/gb` | 90（46） | 85（41） | 118 / 5 / 0 | 0.379 |
| 全程 3 m 下限、2.15 m 才可停车 `grj/grb` | 113（51） | 111（49） | 87 / 13 / 0 | 0.475 |
| 仅干预后延伸 `gej/geb` | 118（54） | 118（53） | 81 / 14 / 0 | 0.488 |
| 再动态修正 `gfj/gfb` | 122（53） | 114（48） | 75 / 16 / 0 | 0.494 |
| 延伸和侧移，固定增益 `gxj` | 123（60） | — | 82 / 8 / 0 | 0.494 |
| 延伸、动态修正和侧移 `gsj/gsb` | 129（61） | 116（54） | 76 / 8 / 0 | 0.508 |
| 过障后解除下限 `glj/glb` | 125（57） | 115（54） | 75 / 13 / 0 | 0.491 |
| 切回未延伸的估计 `ghj/ghb` | 120（56） | 109（50） | 71 / 20 / **2** | 0.473 |
| 分开更新，保留下限 `gdj/gdb` | 131（62） | 124（58） | 74 / 8 / 0 | 0.523 |
| 分开更新，解除下限 `guj/gub` | 131（62） | 125（58） | 74 / 8 / 0 | 0.524 |

单纯延后停车也值得对照。在旧短程权重上，`reach` 得到 112 / 113，`median` 得到 123 / 118，后者在原基准达到 412 / 403，JEPA 的 SPL 只有 0.744。偏移权重使用原跟踪和 `reach` 分别为 78 / 70、115 / 101。全部种子和配对结果在 [refocus.json](../reports/refocus.json)。`handoff` 曾发生碰撞，只保留作消融。

## 复现

### 1. 无需 GPU 的复核

先按[环境说明](setup.md)准备镜像和数据盘上的 `NAV_ROOT`。下面的检查直接核对已发布的两组推理权重、训练摘要、初始姿态配对摘要、成功和 SPL 序列以及房间区间。过障定位的精确复算需要复飞后保留逐步日志。

```bash
./nav python scripts/summarize_consistent.py --verify
./nav python scripts/summarize_offset.py --verify
./nav python scripts/summarize_refocus.py --verify
./nav tests
```

### 2. 用发布模型复飞

先完成[数据准备第 1、2 节](setup.md)，恢复评测文本缓存和冻结视觉塔，准备 45 个测试场景。`./nav` 中的 `/nav` 指向宿主机 `$NAV_ROOT`。两个终端均从仓库根目录运行并设置相同的 `NAV_ROOT`。计分记录保存在 `$NAV_ROOT/runs/refocus/replay`。

终端 A 为每个种子同时提供两种规则，按种子、规则顺序占用 6 个连续端口。等待全部显示 ready。

```bash
NAV_GPU=0 ./nav torch scripts/refocus_suite.py serve \
  --checkpoints assets/consistent/jepa --trials gsj=slide guj=bearingfree
```

终端 B 依次跑 71 个起点、29 个追加起点和原基准。`--jobs` 控制同卡并行分片，显存不足时改为 1。每条路径中的试验名必须和服务一致。

```bash
export NAV_GPU=1
params=(--checkpoints assets/consistent/jepa --trials gsj=slide guj=bearingfree)
./nav python scripts/refocus_suite.py fly "${params[@]}" --jobs 4
./nav python scripts/refocus_suite.py fly "${params[@]}" --jobs 4 --resampled
./nav python scripts/refocus_suite.py fly "${params[@]}" --jobs 4 --standard
```

停止 A 的服务后，两个终端同时换成 `--checkpoints assets/consistent/bc --trials gsb=slide gub=bearingfree`，重复上述步骤。也可在终端 C、D 分别使用 `NAV_GPU=2` 和 `NAV_GPU=3`，为 BC 两端都添加 `--port 25400`。汇总时只会读取已完成的目录。使用新的 `--root` 可隔离不同次复飞。脚本检查种子是否齐全、各方法的起点是否一致以及是否有重复日志。若要和旧 JEPA 比较追加起点，请再按下表复飞 `oldj`。

```bash
unset NAV_GPU
./nav python scripts/summarize_refocus.py --replay /nav/runs/refocus/replay \
  --pair guj gsj --output /nav/runs/refocus/replayed.json
./nav python scripts/summarize_refocus.py --verify /nav/runs/refocus/replayed.json
./nav python scripts/analyze_reacquisition.py \
  --flights /nav/runs/refocus/replay/detours/{gsj-guj,gsb-gub} \
  --pair guj gsj --pair guj gub --pair gsj gsb --data /nav/data/interior \
  --output /nav/runs/refocus/localization.json
```

### 3. 重新训练与回放

按[数据准备第 3 节](setup.md)生成特征。运行[五组跨步消融](consistent.md#复现)或[七组偏移微调](offset.md#在容器中复现)，服务端和复飞端均可直接用新导出的 `wp-0`、`wp-1`、`wp-2` 的父目录。表内 C 表示 `/nav/runs/refocus/consistent/export`，O 表示 `/nav/runs/refocus/recovery/export`。将简称换成对应容器绝对路径。每行是两个终端共同使用的 `--checkpoints` 和 `--trials`。可分批，避免在同一输出根目录重复同名策略。

| 目录 | 标签和规则 | 任务 |
|---|---|---|
| `assets/consistent/jepa` 或 `C/jepa` | `gsj=slide guj=bearingfree` | 三套 |
| `assets/consistent/bc` 或 `C/bc` | `gsb=slide gub=bearingfree` | 三套 |
| `C/jepa` | `gj=legacy grj=reach gej=event gfj=refresh gxj=slideonly glj=release ghj=handoff gdj=bearing` | 71 |
| `C/bc` | `gb=legacy grb=reach geb=event gfb=refresh glb=release ghb=handoff gdb=bearing` | 71 |
| `C/base`、`C/geometry`、`C/rollout` | 依次为 `baj=slide`、`cxj=slide`、`trj=slide` | 71 |
| `assets/short/jepa` | `srj=reach ssj=slide` | 71 |
| `assets/short/bc` | `srb=reach ssb=slide` | 71 |
| `assets/short/jepa`、`assets/short/bc` | 分别为 `smj=median`、`smb=median` | 71 和原基准 |
| `assets/short/jepa`、`assets/short/bc` | 分别为 `oldj=legacy`、`oldb=legacy` | 29 |
| `O/jepa` | `oj=legacy orj=reach osj=slide` | 71 |
| `O/bc` | `ob=legacy orb=reach osb=slide` | 71 |
| `O/far`、`O/far-bc` | 分别为 `fsj=slide`、`fsb=slide` | 71 |
| `assets/short/jepa` | 两端加 `--pilot`。分两批运行 `brake=brake range=range reach=reach hold=hold slow=slow` 和 `fast=fast align=align median=median fixed=fixed relock=relock` | 71，种子 0 |

重新生成追加起点时只需导航网格和场景标签。初筛和可见性判断都不参与网络训练。第一条命令生成的清单应与 `assets/detours/resampled.json` 一致。第二条命令生成起飞画面，供独立核对。视频直接从发布的[逐拍控制记录](../assets/refocus_clips/commands.json)重新积分，无需策略服务。第 4 条在旧仿真镜像中可加 `--fonts /nav/cache` 指向含 Noto Sans CJK 字体的目录。

```bash
./nav python scripts/detour_cases.py --resample --out /nav/runs/refocus/resampled.json
NAV_GPU=0 ./nav python scripts/render_detours.py --survey \
  --cases assets/detours/resampled.json --output /nav/runs/refocus/survey
NAV_GPU=0 ./nav python scripts/refocus_movie.py render
./nav python scripts/refocus_movie.py encode
```

重新生成离线交互页还需按[旧版复飞说明](detours.md)生成短程 JEPA 的三种子日志。下面的命令使用第 2 节的两组目录名。视频与网页默认写入 `$NAV_ROOT/runs/refocus`。

```bash
./nav python scripts/refocus_view.py --source /nav/refs/ScaleNav \
  --flights /nav/runs/detours/repro/short-jepa \
  /nav/runs/refocus/replay/detours/{gsj-guj,gsb-gub} --alternate guj gub
```
