# Crazyflow 钻缝 · dani-zuanfeng

**推荐 [robustgru.npz](assets/rgb2/robustgru.npz)**。策略只接收 48 × 36 RGB、roll 和 pitch，无需 VIO。场景为暗室中的单个青色发光框，机体以约 2 m/s 进入任务，控制频率为 25 Hz。这个 GRU 学生从全状态教师在线蒸馏，再通过 Crazyflow 的动力学和可微 RGB 相机微调。推理时教师、位置、速度、航向、参考轨迹、门姿和深度均不参与计算。策略自己维护上一条控制指令和循环记忆，底层姿态环仍使用陀螺仪角速度反馈。

| 相机与策略 | 11 cm | 8 cm | 11 cm + 1.5 倍扰动 | 8 cm + 1.5 倍扰动 |
|---|---:|---:|---:|---:|
| JAX · 原 RGB | 7919/8192 (96.67%) | 4936/8192 (60.25%) | 6286/8192 (76.73%) | 2783/8192 (33.97%) |
| JAX · **robustgru** | 8177/8192 (99.82%) | 7956/8192 (97.12%) | 7942/8192 (96.95%) | 6811/8192 (83.14%) |
| MuJoCo · 原 RGB | 931/1024 (90.92%) | 408/1024 (39.84%) | 708/1024 (69.14%) | 225/1024 (21.97%) |
| MuJoCo · **robustgru** | 993/1024 (96.97%) | 876/1024 (85.55%) | 930/1024 (90.82%) | 694/1024 (67.77%) |

[第二批独立测试](docs/rgb2/fresh.csv)使用 8192 个新场景，标准门通过 8180/8192，8 cm 门通过 7989/8192。两批黑屏对照均为 0/8192。[相机对照](docs/rgb2/camera.csv)使用 4 个种子各 256 次，由 MuJoCo 逐帧生成 8 位 RGB 像素，再交给同一策略重算动作。两组相机都用 Crazyflow 原生动力学和相同的 150 Hz 有向盒碰撞判据。**结果仅代表仿真**。标准门是 40 × 11 cm、门角在 ±30° 内的静态门。1.5 倍扰动同时加大风、推力效率损失和控制器参数误差。

在 JAX 的联合压力测试中，[`precise`](assets/rgb2/precise.npz) 达到 7088/8192（86.52%）。它换到 MuJoCo 开发集后标准门通过 231/256，低于 `robustgru` 的 251/256。推荐模型按[两种相机的验证分数](docs/rgb2/selection.json)各占一半选定。

[![视觉训练曲线与双相机对照](docs/rgb2/curves.png)](docs/rgb2/README.md)

[12 组训练与复核](docs/rgb2/README.md) · [独立 NumPy 推理](docs/deploy.md) · [蒸馏方法](docs/dagger.md) · [TensorBoard](docs/tensorboard.md) · [MuJoCo 交互](docs/gui.md) · [视觉前端](docs/vision.md) · [轨迹优化](docs/reference.md) · [算法与动力学](docs/methods.md)

[![推荐模型回放与同步 RGB](assets/rgb2/preview.png)](assets/rgb2/demo.mp4)

## 1．构建 Docker

分支从 `dani-crazyrl` 的 `ad34cee` 建立，沿用 Crazyflow 的姿态环，项目无需 Isaac Lab、ROS 或深度相机。从仓库根目录执行。宿主只用现有 Docker，GPU 训练需要驱动和 NVIDIA Container Toolkit。依赖安装在镜像里。脚本默认使用 CPU，`GPU=0` 指定本机第 0 号卡，`GPU=7` 指定服务器第 7 号卡，每个容器仅见一张卡。

```bash
./gap build
./gap python -c 'import jax, mujoco; print(jax.devices(), mujoco.__version__)'
GPU=0 ./gap python -c 'import jax; print(jax.devices())'
```

默认镜像为 `crazyflow:dani-zuanfeng`，可用 `GAP_IMAGE` 改名。工作树只读挂载，运行输出写到 `outputs/`。切换分支或修改源码后使用当前工作树。依赖改变需重建镜像。

## 2．运行推荐策略

```bash
./gap evaluate --checkpoint assets/rgb2/robustgru.npz
./gap tensorboard --logdir docs/rgb2/tensorboard
```

TensorBoard 在 [127.0.0.1:6006](http://127.0.0.1:6006/) 监听。选择 `dagger`、`recurrent` 和 `robustgru`，查看 `validation/success`、`validation/narrow`、`validation/gust`、`validation/combined`。每段步数独立计数。按 Ctrl+C 退出。交互回放与三段连续种子的[示例视频](assets/rgb2/demo.mp4)可使用下面的命令重建。

```bash
./gap play --checkpoint assets/rgb2/robustgru.npz --seed 33
./gap play --checkpoint assets/rgb2/robustgru.npz --roll -25 --height .08 --domain 1.5
```

需要 Linux X11 或 XWayland。按 R 重新抽样，A/D 调门角，W/S 调门高，I/J/K/L 移动起点，Space 暂停，G 跳到门面，B 显示碰撞盒，C 换相机。鼠标可移动视角和拖动时间轴。修改场景会按当前权重重新计算整段闭环。

没有显示器时可导出截图和视频。

```bash
./gap play --checkpoint assets/rgb2/robustgru.npz --seed 33 --roll -25 \
  --at .59 --record outputs/preview.png
./gap play --checkpoint assets/rgb2/robustgru.npz --seed 33 --episodes 3 \
  --fps 25 --record outputs/demo.mp4
```

## 3．测试和复核

```bash
./gap python scripts/verify_rgb.py
GPU=0 ./gap compare --output outputs/rgb-test --episodes 8192 --seed 714203 --batch 512 \
  assets/policies/rgb.npz assets/rgb2/*.npz
./gap python scripts/verify_rgb.py --episodes outputs/rgb-test
./gap python -m zuanfeng.camera_check --checkpoint assets/policies/rgb.npz assets/rgb2/robustgru.npz \
  --episodes 256 --seeds 77431 81137 94207 94651 --suite --output outputs/rgb-camera.json
```

[详细实验记录](docs/rgb2/README.md)包含新种子复测、姿态噪声、权重来源和完整曲线。下方保留第一轮 20 个模型的复现入口。

### 第一轮测试

单个模型的默认快速评测为 4096 个回合。下方显式指定本次正式评测的种子、批量和样本数。保持 batch 不变才能复用同一组随机场景。新输出目录需尚不存在。

```bash
GPU=0 ./gap evaluate --checkpoint assets/policies/refine.npz \
  --episodes 8192 --seed 714203 --batch 512 --height .08 --domain 1.5
GPU=0 ./gap evaluate --checkpoint assets/policies/rgb.npz \
  --episodes 8192 --seed 714203 --batch 512 --blind
GPU=0 ./gap compare --output outputs/heldout
./gap python scripts/verify.py
./gap python scripts/verify.py --episodes outputs/heldout
```

`compare` 比较附带的 20 个模型、PD 和外扰观测器，另给所有视觉策略做黑屏对照。输出 `summary.csv`、`summary.json` 和逐回合 NPZ。`verify.py` 核验附带权重和报告。附加 `--episodes` 时复查逐回合数据与本次报告的一致性，并列出相对归档的成功数变化。加 `--strict` 要求指标完全匹配。临界样本有跨硬件差异，同一 RGB 权重在本机 4070 Ti SUPER 上复测为 7921/8192，服务器为 7919/8192。全部 94 项[本地复测](docs/results/local-4070.csv)与服务器每项成功数最多相差 6 个。单独运行 `--checkpoint observer` 或 `--checkpoint pd` 可测试无训练基线。

用独立的 MuJoCo 机载相机生成每步像素，再交给同一个 RGB 策略。这里仍用 Crazyflow 推进动力学。GUI 中旁路显示的相机预览不会替代这项测试。

```bash
./gap python -m zuanfeng.camera_check --checkpoint assets/policies/rgb.npz \
  --episodes 256 --seed 77431 --output outputs/camera.json
./gap test -q
./gap env MUJOCO_GL=glfw xvfb-run -a python -m pytest -p no:cacheprovider \
  -q tests/test_play.py -m 'render or not render'
```

## 4．训练

推荐路线从仓库的 `refine.npz` 教师开始。每条命令单独运行，选择尚未存在的输出目录。`smoke` 每段只走一次更新，用于测试链路。`all` 包含这次 12 项实验和失败对照。训练实时写入 TensorBoard，可在另一终端用 `./gap tensorboard --logdir outputs/winner` 查看。

```bash
GPU=0 scripts/rgb.sh outputs/smoke smoke
GPU=0 scripts/rgb.sh outputs/winner
GPU=0 scripts/rgb.sh outputs/all-rgb all
```

[脚本](scripts/rgb.sh)包含每步参数和各阶段选用的检查点。推荐路线完成后可直接运行 `./gap play --checkpoint outputs/winner/policies/robustgru.npz`。从零重训状态教师的命令见下方的 `pipeline.sh`。

### 第一轮训练

先从短训看 `curve.jsonl`，再决定要不要增加预算。每轮每个环境飞 32 个决策步。下方从零训练状态策略，再用它蒸馏一个视觉学生。

```bash
GPU=0 ./gap train --method bptt --batch 1024 --steps 512 --interval 64 \
  --output outputs/my-state
GPU=0 ./gap train --method bptt --obs rgb --teacher outputs/my-state/last.npz \
  --distill .08 --focus .55 --augment --batch 384 --steps 1280 --interval 128 \
  --output outputs/my-student
./gap play --checkpoint outputs/my-student/best.npz
```

只复跑第一轮两个方案的最后一个训练阶段，可以直接用仓库中的上游权重。

```bash
GPU=0 ./gap train --method bptt --init assets/policies/robust.npz \
  --batch 1024 --steps 1024 --interval 128 --lr .0003 --domain 1.6 \
  --focus 1 --clearance .25 --output outputs/my-refine
GPU=0 ./gap train --method bptt --obs rgb --init assets/policies/aug.npz \
  --batch 384 --steps 1600 --interval 100 --lr .00022 --domain 1.2 \
  --focus .75 --clearance .055 --augment --output outputs/my-rgb
```

以下两条是独立入口。第一条依次运行 PPO、BPTT、SuperMimic、SuperTrack，各 3 个种子。第二条包含第一条，还会从头跑 8 个追加实验、配对测试和 MuJoCo 相机检验。完整配方见 [pipeline.sh](scripts/pipeline.sh)。

```bash
GPU=0 scripts/state.sh outputs/four 42 43 44
GPU=0 scripts/pipeline.sh outputs/reproduce
```

每次训练保存 `config.json`、`curve.jsonl`、`last.npz`、`best.npz` 和 `best.json`。验证固定使用独立种子 40001 的 1024 个标准场景，按成功率、再按较低代价选择 best。四法比较始终使用 last。只导出推理 actor，`--init` 从权重开始新优化阶段，不恢复优化器、critic 或世界模型。各阶段默认 seed=42，重复采样可能重用部分初态。不同 GPU 或 XLA 编译结果不保证逐位相同。

## 5．同步到云端

本次工作目录为 `tencent-231:~/projects/dani-zuanfeng`。同步脚本通过 SSH 和 rsync 仅传仓库需要的文件，不带 `.git`、凭据或宿主环境。push 同名源文件会被覆盖，不清空远端目录。pull 将训练产物回收到本地 `outputs/zuanfeng/`。可用 `GAP_SERVER` 和 `GAP_DIR` 切换主机及相对家目录。已有训练目录请换新名字。

```bash
scripts/cloud.sh push
ssh tencent-231 'cd projects/dani-zuanfeng && ./gap build'
ssh tencent-231 'cd projects/dani-zuanfeng && GPU=7 ./gap python -c "import jax; print(jax.devices())"'
ssh tencent-231 'cd projects/dani-zuanfeng && GPU=7 scripts/rgb.sh outputs/winner'
scripts/cloud.sh pull
```

本次服务器访问 Docker Hub 超时，已用机器上已有的 JAX/CUDA 依赖离线重建同名镜像。若常规构建也遇到这个问题且已有相容镜像，可将上面的 build 命令替换为下方命令。离线脚本在新镜像层中移除旧项目代码并安装当前项目，保留已有依赖，执行 `pip check`。本地完整锁文件构建和云端离线构建均已试过。宿主 NVML 报过版本不匹配，容器内 JAX 和 7 号卡均正常。

```bash
ssh tencent-231 'cd projects/dani-zuanfeng && GAP_BASE=crazyflow:dani-crazyrl scripts/offline.sh'
```

## 6．第一轮实验与全状态基线

标准场景为 40 × 11 cm 静态门，roll 在 ±30° 内均匀采样，起点约在门前 1.5 m，初速约 2 m/s。压力测试缩短净高至 8 cm 或将推力效率损失、控制器参数误差和风强度同时放大到 1.5 倍。每个条件使用同一批 8192 个场景。碰撞盒取 [MuJoCo 机型](assets/drones/cf21B_500.xml) 的 140 × 140 × 40 mm 有向盒，每 1/150 秒检查门板重叠与净空。所有失败均在分母内。

下表为同一基础配方下 3 个训练种子（42、43、44）的均值 ± 样本标准差，单位为百分比。四法均在腾讯 7 号卡 RTX PRO 5000 72GB 上运行，每次 16,777,216 个物理决策样本。BPTT 的标准门短轴平均绝对误差最低，为 2.95 mm。PPO 的标准成功率略高。SuperTrack 在联合压力下的种子间差异最大。

| 状态策略 | 标准 | 8 cm | 1.5 倍扰动 | 8 cm + 1.5 倍扰动 |
|---|---:|---:|---:|---:|
| PPO | 99.94 ± 0.01 | 91.40 ± 0.22 | 95.16 ± 0.41 | 57.64 ± 1.18 |
| BPTT | 99.92 ± 0.03 | 92.83 ± 1.15 | 94.89 ± 0.50 | 59.29 ± 2.29 |
| SuperMimic | 97.99 ± 0.98 | 70.69 ± 5.92 | 77.71 ± 5.20 | 34.12 ± 4.23 |
| SuperTrack | 99.78 ± 0.12 | 90.34 ± 4.38 | 91.55 ± 3.77 | 56.06 ± 10.02 |

下面列出控制基线及追加训练的单个检查点。训练步数、传感器输入和目标不同。8 cm 门也出现在后期视觉随机化和净空损失里，所以压力测试衡量的是新场景上的表现。

| 方法 | 标准 | 8 cm | 1.5 倍扰动 | 两者叠加 |
|---|---:|---:|---:|---:|
| 轨迹前馈 + PD | 32.10% | 12.37% | 16.35% | 5.08% |
| 加外扰观测器 | 99.90% | 96.18% | 96.79% | 77.23% |
| BPTT 强扰动训练 `robust` | 100% | 99.50% | 99.71% | 91.10% |
| **BPTT 加净空代价 `refine`** | **100%** | **99.94%** | **99.91%** | **96.39%** |
| RGB PPO | 54.82% | 16.16% | 29.76% | 7.29% |
| RGB 教师蒸馏 + BPTT | 86.82% | 43.13% | 53.54% | 19.14% |
| RGB 直接 BPTT | 74.15% | 18.71% | 42.46% | 7.73% |
| RGB 加过门目标 `focus` | 93.41% | 40.34% | 64.38% | 17.48% |
| RGB 加光学随机化 `aug` | 95.06% | 53.89% | 66.97% | 24.95% |
| **RGB 加净空代价 `rgb`** | **96.67%** | **60.25%** | **76.73%** | **33.97%** |

标准门上，将第一轮 `rgb.npz` 策略的输入画面置黑后，只剩 1/8192 成功。另用种子 77431 在 256 个场景上逐帧切换到独立 MuJoCo 渲染，解析相机成功 243 次，MuJoCo 成功 232 次。两者都用理想 roll/pitch 和同一物理模型，不代表实飞，也没有验证动态门或 90° 大角度翻滚。

[逐模型结果 CSV](docs/results/summary.csv) · [JSON](docs/results/summary.json) · [训练设置、曲线和哈希](docs/results/training.json) · [独立相机对照](docs/results/camera-rgb.json)

20 份归档训练共执行 481,001,472 个决策样本。4 个阶段在本机 RTX 4070 Ti SUPER 的 Docker 中补跑，其余在腾讯 7 号卡。部分实验有同卡并发和编译缓存，曲线中的用时不能直接比较算法速度。早期 `direct`、`focus`、`rgb-ppo`、`robust` 训练曲线的验证使用较小的 110 × 110 × 36 mm 盒，这四份均取末轮权重，训练损失当时未使用盒尺寸。上表全部按原生盒重新评测。完整复跑统一使用原生盒，精调阶段从本次重跑的上游权重开始，可能与归档的先导训练有所差别。

[博客](https://github.com/zita-ch/techblogs/blob/main/2026-12-07-Agentic%20trajectory%20synthesis%20rather%20than%20capture.md)的轨迹优化思路用于每回合生成参考。[高飞团队论文](https://doi.org/10.1126/scirobotics.aeb0180)和 [UZH 实现](https://github.com/uzh-rpg/agile_narrow_gap_diffsim)提供了视觉与训练设计参考。这里采用适合单亮框的解析可微 RGB 渲染，没有直接移植 splax、GCOPTER 或 DiffDreamer。各项取舍见[方法说明](docs/methods.md)。Crazyflow 核心沿用 [MIT](LICENSE)。
