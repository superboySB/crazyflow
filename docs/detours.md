# 短程 VLN · 同一起点，打开和关闭四向避障

[五段 MP4](../reports/detours.mp4) · [离线播放器](../reports/flight.html) · [逐航次结局](../reports/detours.json) · [五组原始控制记录](../reports/detours) · [短程训练](short.md)

**先看第 2 段。** 右前方的白柜在第一帧里可见。关闭避障，飞机在 1.76 s 撞到可飞区域边界。打开避障，它横移绕开，飞行 3.67 m 后主动停车。俯视图上青色为真实执行轨迹，橙色为另一次关闭避障的飞行，叉号是首次碰撞。黄色圆点标出基准参考位置，虚线连接实际起点与实际停车点。

## 录像中的五场

双击同一目录下的 `reports/flight.html`，播放器从 `detours.mp4` 读取画面，无需网络、GPU 或场景。各段开头和结尾有短暂停帧，表中秒数按模拟物理时间计算。右图与测距面板仅用于回看。

| 视频起点 | 目标 | 参考最短路 | 实飞 | 起停连线穿过禁区 | 最大偏离连线 | 关闭避障后碰撞 |
|---:|---|---:|---:|---:|---:|---:|
| 0.00 s | 右前方卡丁车 | 2.49 m | 2.63 m | 0.53 m | 0.51 m | 1.52 s |
| 7.30 s | 右前方柜子 | 2.69 m | 3.67 m | 0.65 m | 0.53 m | 1.76 s |
| 16.10 s | 站立的人 | 2.76 m | 2.75 m | 0.49 m | 0.42 m | 1.50 s |
| 23.15 s | 婚纱 | 3.84 m | 5.75 m | 0.86 m | 0.57 m | 4.00 s |
| 35.95 s | 左前方花束 | 3.94 m | 6.22 m | 3.61 m | 0.80 m | 1.74 s |

五段都用短程 JEPA 种子 0。它们从已完成的评测中选出，要求起飞画面里的目标可辨、开避障主动停车成功、关避障发生碰撞，且飞行起停连线穿过禁区的长度和实际轨迹的最大横向偏离都至少 0.35 m。恰有五例满足这些条件。短程按到参考点的可行最短路定义。语义停车区允许提前停下，绕远也可能使实际路程超过 5 m。

## 怎么生成和复核起点

1. [起点生成程序](../scripts/detour_cases.py)沿用 HabitatGS-LN 的房间、指令、目标、相机和评分，只更改起飞位置与朝向。用房间与原任务 ID 的摘要作随机种子，每条抽 768 个候选。候选距原起点小于 2.65 m，离不可飞边界大于 0.45 m。同一指令最多保留 3 个相距至少 0.65 m 的位置。生成时不读取任何飞行结果。
2. 起点到**参考点**的直线有至少 0.55 m 落在禁区，每 2 cm 采样的最大侵入深度至少 0.17 m。可行最短路不超过 4.95 m，相对直线的最大偏离为 0.30–1.05 m。实际生成 [71 个起点](../assets/detours/cases.json)，覆盖原测试集的 26 个房间、47 个目标任务，最短路 2.49–4.75 m。目标区可能很宽，直线到参考点受阻仍可能在近侧成功停车。因此另算到**实际停车点**的连线，并单独复飞关闭避障的对照。
3. 重新起飞可能改变可见性。用独立的视觉复核只看首帧和原指令，检查目标类别、是否可辨认与左右方位，歧义或遮挡均按未确认处理。复核时不读取飞行结局和视频名单。[逐例判断与理由](../assets/detours/visibility.json)记录了 25 个通过的起点，涉及 12 个房间、18 个原任务。其余 46 个用于压力测试。该标注属于飞行后的单次主观复核，未核对每个实例的像素级真值。两组都复用了原测试房间，不能当作全新场景上的盲测。

## 结果与失败原因

每条跑上层种子 0、1、2，开关避障各一次。共 71 × 3 × 4 × 2 = **1,704 次**闭环飞行。首帧可辨组包含在总数中。两种上层共享 `band`、相同跟踪器和固定的 [ToF 权重](../assets/tof/transition-progress-static.pt)。关闭避障时仍然计算传感器和策略，直接执行跟踪器的原始命令，保留限幅、动力学和停车规则。两条轨迹分开闭环，偏离后各自观察新的画面。

| 任务 | 上层 | 开启成功 | SPL | 误停 / 超时 | 关闭成功 | 关闭碰撞 | 关闭碰撞且开启成功 |
|---|---|---:|---:|---:|---:|---:|---:|
| 首帧可辨 | 短程 JEPA | 42/75 | 0.5032 | 24 / 9 | 9 | 50 | 32 |
| 首帧可辨 | 短程 BC | 42/75 | 0.4982 | 28 / 5 | 9 | 50 | 32 |
| 首帧可辨 | 全量 JEPA | 47/75 | 0.5488 | 22 / 6 | 7 | 53 | 42 |
| 首帧可辨 | 全量 BC | 45/75 | 0.5238 | 23 / 7 | 2 | 55 | 40 |
| 全部起点 | 短程 JEPA | 86/213 | 0.3658 | 118 / 9 | 30 | 118 | 58 |
| 全部起点 | 短程 BC | 79/213 | 0.3337 | 129 / 5 | 23 | 118 | 56 |
| 全部起点 | 全量 JEPA | 94/213 | 0.3927 | 113 / 6 | 25 | 119 | 71 |
| 全部起点 | 全量 BC | 91/213 | 0.3827 | 114 / 8 | 19 | 118 | 69 |

开启避障的 852 次飞行均未碰撞。成功要求主动停车并通过原语义判定，连续两拍停车概率 ≥0.5 才停车，100 步超时。短程 JEPA 在首帧可辨组失败 33 次，其中 24 次误停，剩下 9 次超时。位置判断和停车仍然是主要问题。四面 8×8 测距由同一张导航网格模拟，数值表示按机身半径收缩后的净空，尚未在实体 L5 上验证。

按房间配对重采样 10,000 次，保留同房间所有起点和种子。首帧可辨组的短程 JEPA 开启避障比关闭提高 **44.00 个百分点**，95% 区间 [+27.27, +61.54]。开启时短程 JEPA 相对短程 BC 的差为 **0.00** [−7.02, +5.95]，全部起点为 **+3.29** [−1.04, +6.99]。短程训练的更新次数也更少，详见[训练对照](short.md)。这里没有证据说明缩短训练或引入转移损失能稳定提高绕障成功率。

### 只改停车时机会挽回多少失败

对开启避障的 852 条轨迹，在每个真实决策时刻用原语义合同询问“如果这一拍停车，能通过吗”。所有初态均在成功区外。这里排除了起飞帧以及超时后不再询问模型的末帧。只复核 4 Hz 的离散观测，不插值、不修改实际成功率，不把真值送入策略。

| 首帧可辨组 | 失败总数 | 曾有机会成功停车 | 决策时始终在区外 |
|---|---:|---:|---:|
| 短程 JEPA | 33 | 1 | 32 |
| 短程 BC | 33 | 1 | 32 |
| 全量 JEPA | 28 | 2 | 26 |
| 全量 BC | 30 | 2 | 28 |

按[逐拍诊断](../reports/detours-reach.json)，即使在既有轨迹上选到最好的停车时刻，短程 JEPA 也只能从 42/75 提到 43/75。全部 71 例中，127 次失败里只有 5 次经过可停车的位置。下一步应检查绕障后的航点是否仍指向目标。过早停车也可能截断后续飞行，继续飞行的效果需要另作闭环测试。

## 从发布文件重建

设置数据盘上的 `NAV_ROOT`，按[环境说明](setup.md)准备容器。仅复算统计时无需场景和 GPU。

```bash
./nav python scripts/summarize_detours.py --verify
./nav python scripts/detour_reach.py --verify
```

校验 12 份上层权重、ToF 权重、起点清单、可见性标注、各组结局和十份展示记录。`reports/detours.json` 按清单顺序展开，每个起点依次是种子 0、1、2。每条由结局、SPL、起停连线在禁区内的长度和相对连线的最大偏移组成。S、C、F、T 分别表示成功、碰撞、误停和超时。汇总保留配对摘要，完整逐拍命令只附展示用的十条。

实际复飞需完成[准备手册前两节](setup.md)。两个终端的 `NAV_ROOT` 应相同。先在终端 A 启动模型，等到三个端口均 ready。

```bash
NAV_GPU=0 ./nav torch scripts/detour_suite.py serve short-jepa
```

终端 B 重飞五对、重新渲染和合成。重放时按 500 Hz 积分，逐次核对执行位姿、四向最小测距、关闭避障的首次碰撞位置及时间。每 25 个物理步渲染一次图像。

```bash
NAV_GPU=1 ./nav python scripts/detour_suite.py fly short-jepa --demo
NAV_GPU=1 ./nav python scripts/render_detours.py --flights /nav/runs/detours/flights
./nav python scripts/detour_movie.py
```

结果在 `$NAV_ROOT/runs/detours/media`。若直接使用发布的逐拍命令，跳过模型服务和第一条复飞命令，第二条省略 `--flights` 参数。打包程序依赖 `fonts-noto-cjk`，新仿真镜像已列为依赖。复用旧镜像时可用 `--fonts /nav/cache` 指向容器内含 `NotoSansCJK-Regular.ttc` 和 `NotoSansCJK-Bold.ttc` 的目录。

### 四组全量复飞

四组在 A 和 B 中使用相同的方法名，依次运行 `short-jepa`、`short-bc`、`full-jepa`、`full-bc`。每组在 B 执行下方第一行。完成后用 Ctrl+C 结束 A 的服务，再切换下一组。默认端口 24900–24902，支持两端同时指定 `--port`。默认串行，显存充足时可给 `fly` 加 `--jobs 4`。相同配置可断点继续。

```bash
NAV_GPU=1 ./nav python scripts/detour_suite.py fly short-jepa

# 四组完成后，只运行一次
./nav python scripts/summarize_detours.py --flights \
  /nav/runs/detours/repro/short-jepa /nav/runs/detours/repro/short-bc \
  /nav/runs/detours/repro/full-jepa /nav/runs/detours/repro/full-bc
./nav python scripts/summarize_detours.py --verify /nav/runs/detours/summary.json
```

继续复算每条开启避障轨迹首次能够成功停车的决策步。`null` 表示没有这样的决策步。该命令读取复飞生成的原始位姿、场景标签和同一轮汇总，保持与主报告相同的起点和种子顺序。

```bash
./nav python scripts/detour_reach.py --report /nav/runs/detours/summary.json --flights \
  /nav/runs/detours/repro/short-jepa /nav/runs/detours/repro/short-bc \
  /nav/runs/detours/repro/full-jepa /nav/runs/detours/repro/full-bc
./nav python scripts/detour_reach.py --report /nav/runs/detours/summary.json \
  --verify /nav/runs/detours/reach.json
```

如下可独立重建候选清单并导出所有起点首帧。原始场景和标注需要对应版本。首帧输出在 `$NAV_ROOT/runs/detours/survey`，可与可见性标注逐项对照。

```bash
./nav python scripts/detour_cases.py
cmp assets/detours/cases.json "$NAV_ROOT/runs/detours/cases.json"
NAV_GPU=1 ./nav python scripts/render_detours.py --survey --output /nav/runs/detours/survey
```
