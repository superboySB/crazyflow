# ScaleNav × Crazyflow

用语言指令或一张固定目标图，结合前视 RGB 控制固定高度的 CF21B，任务限定在起点可见的短程目标。仓库包含 Crazyflow 的动力学与相机代码、ScaleNav 数据桥接、3DGS 回放、教师服务客户端和闭环评测。场景、外部预训练模型、缓存和训练记录留在数据盘。仓库内附可直接推理的航点与低层权重、小型报告和完整复现入口。

**[短程 JEPA 航点与四向 ToF 实验](reports/updates.md)** · [离线交互比较](reports/updates.html) · [训练与部署](docs/updates.md) · [避障对照](reports/tof_guard.md) · [同预算飞行](reports/tof_matched.md)

短程 VLN 的上层使用 RGB、指令和相对起飞朝向，训练时学习动作条件潜变量转移，输出相对航点和停车概率。下层依据四向 8×8 测距、相对航点和上一条命令选择绕行动作。两层通过航点连接。目标实例的轮廓和真值坐标只供评测使用。

**两拍航点**　推荐先试 `copy-static-sig-export`。训练时学习真实动作条件下的状态转移，执行时只保存上一拍原始视觉向量并与当前编码平均。文字使用冻结的 SigLIP，四向 ToF 按当前风险打分。对应的 `copy-static-sig` 三个种子在 Crazyflow + 3DGS 中共成功 **389/471（82.59%）**，碰撞 20 次，SPL 0.7795。同配置监督上层成功 374 次，碰撞 16 次。

换成 UMT5 文字的 `copy-static` 同样成功 389 次，碰撞 21 次。`copy` 还用下一步风险调整动作，成功 388 次，碰撞 22 次。这 1 次差异不足以区分两种底层。用实测动作预测上一拍视觉状态再融合的 `forecast` 成功 381 次，碰撞 19 次。

**单帧航点**　`sig-static` 使用[冻结的 SigLIP 文字与双塔视觉](assets/metric-siglip)，[四向 ToF 底层](assets/tof/transition-progress-static.pt)仍按 JEPA 训练，执行时只对当前风险打分。无需 UMT5。三个种子各成功 128/157，合计 **384/471（81.53%）**，碰撞 20 次。底层再用下一拍风险调整动作的 `sig-progress` 成功 379 次，碰撞 21 次。上一轮 `recovery` 成功 357 次，碰撞 28 次。

**如何解读**　两拍 SigLIP 比同配置监督上层多成功 15 次，多碰撞 4 次。成功率差为 +3.18 个百分点，九项上层比较的 95% 同时区间为 [−0.96, +7.33]。把每个场景依次留出、只用其他场景选方案，汇总为 373/471。仍需新场景验证。

**发布权重复飞**　每个命令都运行验证集选定的单模型和三模型集成，每项 157 个任务。表内列出成功数。扰动仅影响送入控制器的测距和里程计，错配仅替换指令。

| 运行组 | 单模型 | 集成 | 扰动单模型 | 指令错配单模型 |
|---|---:|---:|---:|---:|
| `copy-static-sig-export`　两拍 SigLIP | 131 | 130 | 125 | 105 |
| `sig-static-export`　单帧 SigLIP | 128 | 129 | 125 | 102 |
| `copy-static-export`　两拍 UMT5 | 127 | 129 | 127 | 102 |
| `copy-export`　两拍 UMT5 加下一步风险 | 128 | 129 | 124 | 103 |

优先试单帧时，按[部署说明](docs/updates.md#最简单的单帧演示)运行 `sig-static-export`。要在这套上层下启用下一步风险，使用 `deploy-sig-progress`，复飞单模型和集成分别成功 126 和 127 次。

此设置使用由示教得到的起始距离和方向约束，不能直接推广到近距离和侧后方目标。单帧上层只看当前帧，两拍上层额外保存上一拍视觉向量。局部跟踪器保存相对位移和二维终点。45 个测试场景与示教分离，但经历了多轮复用，所有提升按探索性结果解读。没有实机验证。两拍 SigLIP 的 20 次网格碰撞中有 9 次在判碰点半米内没有占用体素，详见[几何重放](reports/updates.md#失效定位)。

在容器中运行 `python scripts/summarize_updates.py --verify` 校验新模型与报告。此前方案见[第一轮单帧航点](reports/metric.md)、[原复现流程](docs/metric.md)与[底层基线](reports/tof_transition.md)。

[上一轮单帧转移](reports/transition.md) · [上一版底层](reports/tof_foundation.md) · [首版航点对照](reports/waypoint.md)

**[全量语言实验](reports/full.md)** · [交互比较](reports/full.html) · [逐次成绩](reports/full.csv) · [无语言目标图实验](reports/image_goal.md)

全量实验覆盖 18,249 个互联网片段和 2,600 条模拟示教。见[数据、训练和对照设计](docs/full.md)、[原版模型参数拆分](reports/parameters.md)和[独立场景评测](docs/full_evaluation.md)。训练和验证分别包含 618 和 32 个场景，闭环测试另有 45 个不在学生训练和验证集中的场景。

早期公开子集的结果见[实测记录](reports/progress.md)。几何可达、专家动作跟踪、策略 STOP 和任务成功是四种不同的检查。未提供目标实例轮廓的物体任务只做轨迹诊断，不能以专家终点替代物体轮廓计算 SR。

另有[短程 VLN 学生训练](docs/student.md)，同时提供 BC 和基于 open_solved_jepa 的 NAV0。首轮在 36 个训练场景和 1 个留出场景上做了三次独立训练。两种学生在留出场景上仍有较大终点偏差，详见[实验与失效分析](reports/nav0.md)。

## 快速验证

使用 Linux x86_64、Docker、NVIDIA Container Toolkit。先将 `NAV_ROOT` 设为数据盘上的空闲目录。Docker 构建会使用本机 Docker 的存储目录。若服务器不能写系统盘，请直接复用已有镜像和数据盘依赖，见[运行环境](docs/runtime.md)。

```bash
export NAV_ROOT=/path/on/data-volume/scale-nav
export NAV_GPU=4
./nav fetch
./nav build
./nav assets public --scene 0007_840137 --scene 0047_839892 --scene 0088_839961
./nav assets navmeshes
./nav audit
./nav tests
./nav camera
./nav flight --video
./nav render
./nav replay --available
```

`./nav fetch` 在 `$NAV_ROOT/refs/ScaleNav` 准备[固定提交](https://github.com/MachEmbodied/ScaleNav/tree/40b74e2e83948d76623d17067d7644a46a6d08dc)。`./nav` 只将所选一张 GPU 暴露给仿真容器，容器内看到的编号为 0。未设置 `NAV_GPU` 时可做 CPU 数据审计。启动器把宿主机的数据、日志目录分别映射到 `/nav/data` 与 `/nav/runs`。

| 命令 | 检查内容 | 主要产物 |
|---|---|---|
| `./nav audit` | 标注哈希、切分、相邻位姿复算动作、导航网格 | 标准输出 JSON |
| `./nav camera` | 光心、水平视场角、四元数、编译后的 FPV 外参 | `runs/camera.json` |
| `./nav flight --video` | 4 条官方 smoke 专家动作和 9 个方向用例 | `runs/flight/` |
| `./nav render` | 直接光心渲染与原生 FPV 的同帧差异 | `runs/render/pair_*.png` |
| `./nav replay --available` | 逐帧原始姿态重建 RGB，写官方训练索引 | `data/simulation/` |

### 检查闭环

先用 12 条固定命令检查时钟、视频和碰撞终止。再在留出场景上执行原始专家动作。两者均不计算模型成功率。

```bash
export CASE=0088_839961/base_mixed_v4__seg_00001
./nav evaluate --mode dynamics --policy probe --episode "$CASE" --output /nav/runs/probe
./nav diagnose --scene 0047_839892 --mode dynamics --policy expert --output /nav/runs/expert-val
```

按[教师说明](docs/teacher.md)在独立的 PyTorch 环境下载校验权重，并在同一主机启动 `scripts/serve_teacher.py`。服务只监听回环地址。一个服务有一份观测历史，串行运行各回合。

```bash
for mode in kinematic dynamics; do
    ./nav evaluate --mode "$mode" --policy teacher --episode "$CASE" \
      --output "/nav/runs/teacher-$mode"
done
```

省略 `--episode` 会遍历整个 HabitatGS-LN 清单，逐个校验可用场景。缺失资产记录到 `missing.json`。增加 `--allow-unscored` 可对缺少标签但具备场景与网格的任务进行无分数回放。输出包括同步视频、逐步原始动作、下发命令、实际位移、碰撞时刻、耗时、`episode_results.jsonl` 和 `summary.json`。统计时先看 requested、executed 和 scored 三个分母。测试场景不得用于训练或选择超参数。

### 扩展数据

- `./nav assets public` 下载与训练示教重合的 38 个公开视觉场景、6 个官方测试视觉场景及对应导航网格。重新运行 `./nav replay --available` 可增量补齐同一份索引。
- `./nav assets internet --smoke` 下载并核验 17 段互联网样例。省略 `--smoke` 准备完整互联网数据。此类视频没有专家动作。
- 完整 650 个训练和验证场景以及 45 个测试场景的实例标签需要 [InteriorGS 访问权限](https://huggingface.co/datasets/spatialverse/InteriorGS)。见[完整数据流程](docs/data.md)。使用独立目录，避免混用不同来源的点云。
- [缓存与训练器检查](docs/cache.md)把 Crazyflow 视频和互联网视频送进原版 Wan VAE，核验后训练数据。发布的最终教师用于推理。官方从头训练还需要原始 Wan 模型与各阶段训练状态。

## 实现边界

| 部分 | 实现 |
|---|---|
| 控制 | [Crazyflow research](https://github.com/superboySB/crazyflow/tree/595b4260cb8f7aa08e1bda85573639632e05de87) 的 CF21B、first principles、state control。每次 0.25 s 对应 25 次位置控制和 125 次物理更新，详见[动力学](docs/flight.md) |
| 视觉 | 512×288、4 Hz、稳定虚拟相机。场景保留 Habitat Y-up，机体使用 Z-up，渲染时转换光心和完整朝向，保留 Gaussian 协方差与球谐系数 |
| 策略 | 语言动作策略使用指令、RGB 和动作历史。航点策略额外使用相对里程计，避障组使用四向 8×8 ToF。目标图策略使用当前 RGB、固定目标图和上一动作。目标图由已知终点离线渲染，策略不直接接收位置、轮廓、地图或专家轨迹 |
| 通行性 | 对官方平面导航网格做连续线段检查，越界即终止。网格已包含地面半径。它不能验证飞行高度处的悬空障碍或三维碰撞响应 |
| 计分 | 复用上游 `prepare_episode`、`evaluate_semantic_goal`、`navigation_success`，必须由策略 STOP。门口按网格路径距离小于 1.25 m 判断，物体按轮廓规则。SPL 使用实际路径长度 |

官方 Habitat-GS 使用独立仿真器及吸附规则。本分支限制单步前向、右向、顺时针增量的绝对值为 0.18 m、0.065 m、0.26 rad，取训练集各轴最大值向上取整。动力学模式沿 500 Hz 实际轨迹累计平面路程，运动学模式直接更新 SE(2)。两种模式都对首次越界做二分定位。报告中的 CF 指标不能作为官方 Habitat-GS 跑分。Short-Horizon OVON 采用 HM3D 网格场景，本分支只审计其任务标注。

## 来源

版本清单见 [versions.lock.json](versions.lock.json)。`crazyflow/` 来源于上述 research 提交，保留 [MIT 许可](LICENSE)，仅将可选网页查看器改为按需导入。`scale_nav/` 和 `scripts/` 是本分支的适配与实验代码。ScaleNav 上游代码、标注、视频、模型和场景分别遵循其来源授权，参见[上游第三方声明](https://github.com/MachEmbodied/ScaleNav/blob/40b74e2e83948d76623d17067d7644a46a6d08dc/THIRD_PARTY_NOTICES.md)。本仓库不分发这些资产。
