# 多机协同搬运 · 官方 DGPPO 与 Physax

三到五架无人机各连接多边形载荷的一个顶点。它们根据雷达和邻机信息避开圆形障碍，把载荷移到目标位置并对正朝向。这里沿用 [JY-HIM4U/DGPPO_MRTransport](https://github.com/JY-HIM4U/DGPPO_MRTransport/tree/6eab9aebbbba55a125ea0ce661aa4005915fc047) 的平面动力学、弹性连接、图策略、DGPPO 与原版 Matplotlib 界面。**本分支使用上游的 27 g 平面飞机和 45 g 刚体载荷，未替换为 Crazyflow 的三维旋翼模型。** 所有成绩来自仿真。

[原版视频](docs/media/official.mp4) · [任务与物理细节](docs/task.md) · [实验报告](docs/experiments.md) · [权重与 TensorBoard](release) · [原版代码与许可](upstream)

[![同场四机搬运，左侧上游预训练，右侧验证选中的微调策略](docs/media/train.gif)](docs/media/train.mp4)

## 追加训练带来了什么

同一批 1,000 个独立世界，与官方训练分布一致。**安全到达**要求载荷中心至少一次进入目标 10 cm 范围，且所有飞机全程通过官方约束。稳定完成还要求最后 10 帧位置、姿态和速度同时达标。下表使用原始推理规则。微调结果取三个训练种子各自按验证分数选出的权重，± 表示种子间样本标准差。

| 策略 | 命中目标 | 全队无违规 | 安全到达 | 稳定完成 |
|---|---:|---:|---:|---:|
| [上游预训练](upstream/pretrained/VMASCollaborativeTransportLidar_dgppo_seed0) | 84.8% | 77.6% | 66.10% | 55.1% |
| [128 路微调](release/primary) | 84.3% | 79.1% | 67.03% ± 0.76 | 55.9% |
| [256 路微调](release/wide) | 85.0% | 79.0% | **67.77% ± 0.50** | 56.9% |

每个正式试验采 52,428,800 个世界步。256 路比 128 路每秒处理的训练世界步多约 18%，两组安全到达率相差 0.73 个百分点，配对区间包含零。**长期持续更新会退化**。128、256 路最后一轮验证安全到达率分别降到 33.85%、56.90%，因此发布验证选出的权重并保留完整曲线。

![调参与正式训练的验证曲线](docs/media/training.png)

效果更大的变化来自单独测试的[近距保护](docs/experiments.md#近距保护的独立对照)。在第二组独立世界里，仅用可见邻机和雷达回波修正行动，上游模型的安全到达率从 66.2% 提高到 78.5%，256 路微调模型从 68.43% 提高到 79.07%。上面的主结果均未启用这项修正。保护仍有失效案例，且[雷达约束可能漏检擦碰](docs/task.md#雷达与真实轮廓有多大差距)。

## 先核对原版推理

宿主机使用已有的 Linux、Bash 和 Docker Engine。首次构建需联网下载镜像与锁定依赖，耗时随网络变化。运行时使用只读源码与容器系统，结果保存在 `outputs/`，没有宿主 Python、CUDA Toolkit、FFmpeg 或图形桌面依赖。没有 Git 可从 [分支 ZIP](https://github.com/superboySB/crazyflow/archive/refs/heads/official-dgppo.zip) 解压，在项目目录执行 `chmod +x dgp`，跳过前两行。

```bash
git clone --single-branch --branch official-dgppo https://github.com/superboySB/crazyflow.git
cd crazyflow
./dgp setup
./dgp original --no-video
./dgp original --epi 1
./dgp test
```

`original` 每次把原始模型复制到一个新的 `outputs/original/dgp-*/`，然后执行 [未经修改的 test.py](upstream/test.py)。第一次用种子 1234 跑五个回合，第二次把首个回合录到该次目录的 `videos/200000/`。移除 `--epi 1` 录制全部五段。容器内沿用官方离屏 Matplotlib，宿主不需要窗口系统。只有原模型使用 pickle 与原配套 YAML 加载器，请保持 [上游文件校验清单](upstream.sha256) 与固定版本一致，也只用可信来源的检查点。

| 原版回合 | 飞机数 | 回报 | 最大代价 | 到目标最近距离 | 进入 10 cm |
|---:|---:|---:|---:|---:|---|
| 0 | 3 | −7.780 | −0.508 | 2.8 cm | 是 |
| 1 | 4 | −5.675 | −0.549 | 0.3 cm | 是 |
| 2 | 5 | −8.802 | −0.530 | 1.9 cm | 是 |
| 3 | 4 | −14.965 | −0.518 | 1.8 cm | 是 |
| 4 | 4 | −15.522 | −0.575 | 45.5 cm | 否 |

[原版 CSV](release/reference/official.csv) 无表头，列顺序见 [test.py](upstream/test.py#L136)。五回合全程无违规，四回合命中目标。首两例与上游安装示例一致。测试还核对本分支批量推理在同样键下的五个结果。**这五例只作安装检查**。后面的统计使用另外的场景。

## 使用发布权重复测

```bash
./dgp evaluate --groups official primary --seeds 31 --scenarios train
./dgp video --cases three
./dgp contact
./dgp figures
./dgp tensorboard
```

- 第一条在 CPU 上以同一组 1,000 个新世界比较上游模型与 128 并行世界、种子 31 的验证冠军。检查 `outputs/report/results.csv` 和逐回合 `.npz`。快速试跑加 `--count 20 --parallel 20`。指定 `--output` 可隔离不同实验。
- 第二条重新运行动力学，在 `outputs/movies/` 写原版画面、配对录像与 `videos.json`。第三条对[载荷擦碰案例](docs/task.md#雷达与真实轮廓有多大差距)重跑原版，在 `outputs/contact/` 生成局部放大图和测量值。
- 第四条从 `release/` 的原始数组和日志重建 `outputs/plots/`。默认不覆盖发布内容。
- 第五条持续运行 [本地 TensorBoard](http://127.0.0.1:6006)，重点看 `val/score`、`val/delivered`、`val/settled`、`train_safe` 和 `train_reward`。另开终端运行其它命令。按 Ctrl+C 结束，可用 `TB_PORT=6007 ./dgp tensorboard outputs` 查看自己的训练。

## 同场视频与逐帧检查

每组左右两次飞行使用相同的初始状态、目标、障碍、刚度和步骤噪声。前八组对照上游模型和 128 并行试验种子 31 的第 60 轮模型，最后一组只对同一模型开关近距保护。右侧图像的原始 GUI 录像单独保留。对照画面使用原始坐标轴内的视频，叠加轨迹、10 cm 目标虚线圈、距离曲线、偏航误差和到当前时刻为止的最坏代价。原始调试栏在圆障碍场景会显示 `dist_obs=N/A`，几何间距以逐回合数组为准。

| 对照案例 | 世界编号 | 原始 GUI |
|---|---|---|
| [四机在同一条路线分流](docs/media/train.mp4) | train 193 | [MP4](docs/media/train-gui.mp4) |
| [三机三角载荷](docs/media/three.mp4) | three 644 | [MP4](docs/media/three-gui.mp4) |
| [五机五边形载荷](docs/media/five.mp4) | five 420 | [MP4](docs/media/five-gui.mp4) |
| [六机迁移](docs/media/six.mp4) | six 165 | [MP4](docs/media/six-gui.mp4) |
| [微调后未能送达](docs/media/failure.mp4) | train 347 | [MP4](docs/media/failure-gui.mp4) |
| [刚度超出训练范围](docs/media/stiff.mp4) | stiff 233 | [MP4](docs/media/stiff-gui.mp4) |
| [八个障碍](docs/media/dense.mp4) | dense 482 | [MP4](docs/media/dense-gui.mp4) |
| [撞障但仍命中目标](docs/media/collision.mp4) | dense 875 | [MP4](docs/media/collision-gui.mp4) |
| [六机的局部保护实验](docs/media/guard.mp4) | 第二套 six 489 | [MP4](docs/media/guard-gui.mp4) |

**[离线交互回放](docs/media/explorer.html)** 可下载或在克隆目录内直接用浏览器打开。切换案例、拖动进度条、点击距离曲线或跳转到第一次违规。页面嵌入两次飞行的状态序列，无网络请求。模拟时间步为 0.1 s，交互页默认 10 fps，MP4 沿用官方 30 fps，256 帧播放约 8.5 s。GIF 仅作快速预览。

[![同一微调策略关闭和开启保护时的六机表现](docs/media/guard.gif)](docs/media/guard.mp4)

案例来自测试集，特意涵盖改进、退化和失效。[录像清单](release/report/videos.json) 给出每段的模型标识、样本键和实际指标。总体效果应以全部场景的统计为准。

## 原版模型与新增训练

![官方训练、部署与验收信息流](docs/architecture.svg)

[上游发布模型](upstream/pretrained/VMASCollaborativeTransportLidar_dgppo_seed0) 已训练到第 200,000 轮。这里从所给演员、任务价值网络和约束价值网络的参数出发，重置优化器，运行三次调参和六次配对追加训练，另做一次降低学习率的稳定性实验。这里的轮次从加载后重新计数，未重跑上游的 200,000 轮。每一轮调用上游 `collect` 与 `update`，各采一批随机和确定性策略轨迹，每个世界 256 步。

- 调参用种子 31 比较三套配置，每套 60 轮。按固定验证分数，[focus](config/focus.yaml) 以 1.83424 入选。[warm](config/warm.yaml) 为 1.83132，[direct](config/direct.yaml) 为 1.82863。差距很小，排名不代表参数全局最优。
- 正式试验每次都重新载入同一上游模型。128 世界 × 800 轮与 256 世界 × 400 轮分别用 31、73、211，故每次都采 **52,428,800 个世界步**。每轮两批轨迹都计入，验证另计。两组各做 1,600 次小批次更新、41 次模型验证，包含第 0 轮。
- `focus` 调整上游暴露的训练奖励系数及学习率、熵、屏障约束权重和 PPO 裁剪。所有验证、测试和视频重新使用原始奖励。默认测试脚本和随模型发布的训练配置使用不同的弹性刚度、顶点偏移限制，分别报告为 `demo`、`train`。[参数表与八类场景](docs/task.md#原版推理和训练的区别) 列出具体差异。

[Dockerfile](Dockerfile) 使用 Python 3.12。主要依赖见 [requirements.in](requirements.in)。实际构建使用完整 [CPU 锁](requirements-cpu.lock) 或 [GPU 锁](requirements-gpu.lock)，含 JAX 0.6.2、Flax 0.10.7、TensorBoard 2.20.0。GPU 额外使用 CUDA 12 插件及运行库。原项目 LiDAR 模块导入时会设置 CPU 环境变量，[入口脚本](transport/runtime.py) 根据容器的显式设备设置恢复 CUDA 并检查实际后端。原版脚本与本地视频仍用 CPU。

## 从配置开始训练

CPU 也能训练，完整规模建议使用已支持 NVIDIA Docker 运行时的机器。发布训练使用一张 72 GB 卡。256 路连续训练时进程显存抽查为 49,748 MiB，明显高于训练日志里 JAX 记录的活动分配峰值。显存较小时可先跑下方 4 路冒烟检查。以下示例指定一张 GPU，用户有多个设备时可自行换编号。默认关闭 XLA 显存预分配。运行时容器网络关闭，TensorBoard 仅绑定本机端口。

```bash
export DGP_DEVICE=gpu
export DGP_GPUS=device=0
./dgp setup
./dgp train --seeds 31 --root outputs/smoke --worlds 4 --minibatch 1024 --updates 2 --check-every 1 --validation 8
```

`setup` 检查设备、JAX 和 Flax。最后一行可选，CPU 冒烟检查也可直接在 `DGP_DEVICE=cpu` 下运行。每个训练目录必须是新目录，以免混入之前的 TensorBoard 日志。可指定新的 `--root`。每批必须含完整回合，`--minibatch` 是 256 的整数倍且整除 `worlds × 256`。

**重做三组参数试验**可依次执行下列命令。只复现正式训练时可跳过，直接使用发布配置。

```bash
./dgp train --config config/warm.yaml --root outputs/tuning/pilot --seeds 31 --updates 60 --check-every 10
./dgp train --config config/focus.yaml --root outputs/tuning/focus-pilot --seeds 31 --updates 60 --check-every 10
./dgp train --config config/direct.yaml --root outputs/tuning/direct-pilot --seeds 31 --updates 60 --check-every 10
./dgp select --root outputs/tuning
```

`select` 从验证表生成 `outputs/tuning/selection.json`，打印本次的入选路径。浮点归约可能使相近试验交换名次。下列命令固定使用本次发布的 `focus.yaml`。如要采用新试验的冠军，应同时替换前两行配置。

```bash
./dgp train --config config/focus.yaml --root outputs/primary --worlds 128 --updates 800 --check-every 20
./dgp train --config config/focus.yaml --root outputs/wide --worlds 256 --updates 400 --check-every 10
./dgp benchmark
```

`benchmark` 使用原版模型，测 32 至 4,096 个并行世界完整推理的吞吐。显存受限可指定 `--sizes 32 128 256` 先验证。完整训练、不同规模的显存与耗时应参考[实验报告](docs/experiments.md)，不能把单纯的推理吞吐当成 RL 更新吞吐。

### 单种子稳定性实验

主配置的验证峰值较早出现。为检查长期更新的敏感性，另将演员和两个价值网络的学习率同时缩为原先的 1/8，其它条件与主组相同。这个附加实验只用种子 31，单独报告。为复绘包含该实验的曲线，先在 GPU 下运行第一条，再用 CPU 执行第二条。

```bash
DGP_DEVICE=gpu ./dgp train --config config/lower.yaml --root outputs/lower --seeds 31
DGP_DEVICE=cpu ./dgp evaluate --groups lower --seeds 31 --root outputs --output outputs/report/lower
```

附加实验运行 800 轮，以第 560 轮的综合验证分数最高。原学习率和低学习率在第 800 轮的验证安全到达率分别是 30.08%、65.23%。独立测试中，两组的验证冠军安全到达率分别为 67.9%、67.8%，接近持平。这是观察到退化后追加的单种子试验，不能替代前文三种子的主结果。[完整验证曲线与独立测试](docs/experiments.md#验证峰值和学习率) 同时保留峰值与后期表现。

只想读取 [已经训练好的低学习率模型](release/lower/31) 时可省略训练，执行 `DGP_DEVICE=cpu ./dgp evaluate --groups lower --seeds 31 --output outputs/report/lower`。

## 重做全部评测

```bash
export DGP_DEVICE=cpu
./dgp evaluate
./dgp guard
./dgp evaluate --feedback raw --scenarios train stiff six dense
./dgp evaluate --feedback guard --scenarios train stiff six dense
./dgp video
./dgp figures
```

以上命令读取发布权重。第一条生成主测试数组，第二条只用上游的原版模型在新验证集上调试可选反馈。随后两条在**第二套独立测试键**上比较关闭和开启反馈，默认读取发布的 [保护参数](release/tuning/guard.json)。`video` 默认按 [案例表](config/videos.yaml) 生成全部配对录像，`figures` 默认直接复绘 [发布数据](release/report)。

若已按前文完成两组正式训练和 `benchmark`，在评测后用下列命令检查自己的模型。所有输入均取自 `outputs/`。只跑一组时可在 `evaluate` 后指定 `--groups official primary --seeds 31` 查看局部结果。最后一行复绘自己的完整曲线需要三组短训、两组正式训练、吞吐测量和全套测试结果。若还完成了低学习率训练与测试，将额外生成稳定性对比图。

```bash
export DGP_DEVICE=cpu
./dgp guard
./dgp evaluate --root outputs
./dgp evaluate --root outputs --feedback raw --scenarios train stiff six dense
./dgp evaluate --root outputs --feedback guard --scenarios train stiff six dense
./dgp video --root outputs
./dgp figures --root outputs
```

## Crazyflie 参数辨识参考

需要辨识真实 Crazyflie 的质量、惯量、电机转速或阻力时，可独立参考 [SimpleFlight × Crazyflow 分支的 cf21B_500 参数辨识教程](https://github.com/superboySB/crazyflow/blob/501f76dee47ab8256aae6e9238802f994d10c8dc/docs/identification.md)。请在[该教程对应的代码版本](https://github.com/superboySB/crazyflow/tree/501f76dee47ab8256aae6e9238802f994d10c8dc)里运行其 Docker 命令。这里的 DGPPO 保留官方 Physax 平面动力学，所有训练、测试和视频都使用上游机体与载荷参数，不读取跨分支辨识结果。

## 相关工作和许可

本分支复现 [Choi 等人的协同搬运项目](https://github.com/JY-HIM4U/DGPPO_MRTransport) 的仿真任务和已发布模型，相关论文为 [Safe and Scalable Multi-Drone Payload Transport via CBF-Based Reinforcement Learning With Zero-Shot Sim-to-Real Transfer](https://doi.org/10.1109/LRA.2026.3715346)。算法来自 [MIT-REALM/DGPPO](https://github.com/MIT-REALM/dgppo)。请保留 [原始 MIT 声明](upstream/LICENSE)，引用原项目与 DGPPO 论文。
