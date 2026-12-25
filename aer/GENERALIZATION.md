# 换了障碍布局，还能找到门吗？

[12 组完整飞行](assets/generalization.mp4) · [六组失败回放](assets/failures.mp4) · [离线 JEPA 与 BC 对照](../reports/generalization.html) · [成绩、场景指纹和训练来源](assets/generalization.json)

[![居中窄柱、错位孤岛、偏置门隙、双侧收窄、三道折返和门后分流](assets/generalization.gif)](assets/generalization.mp4)

## 先看三道折返

主视频按固定顺序展示每类的第 0、1 间，红门与蓝门从相同初态起飞。跳到约 **32 秒**看第 5 组。蓝门任务成功，红门任务过了第三道柜子后继续向错误一侧飞，在 7.25 秒时撞墙。另一个视频从各布局的第 2 间起取第一间至少一条指令失败的房间，按片中顺序是 3、90、57、9、2、48。两段视频合计 18 间不同房间、36 次飞行。失败集是为了定位问题，不能从它估算失败概率。

视频记录的是已发布纠偏 JEPA 种子 0 的正常观测轨迹，按真实控制位姿高清重渲染，速度为仿真原速。策略只接收 96 × 64 前视 RGB、机载状态、上次控制与指令，拿不到中间的地图。下载仓库后用浏览器打开 `reports/generalization.html` 可以逐帧看两种策略如何分开。交互页的统计使用种子 0、正常观测、12 秒时限，展示的样例和总体分母分别标注。

## 如何判断有没有记住训练房间

用[此前发布的权重记录](https://github.com/superboySB/crazyflow/blob/54224a826fd6c98062f049fa0228cb82241f54d1/aer/assets/challenge.json)锁定纠偏 JEPA 和匹配 BC 的种子 0、1、2。每份权重在推理前进行 SHA-256 比对。本次没有重新训练、微调或选择种子。每间房都跑红、蓝两条指令，每条各跑正常与扰动两种观测。主时限固定为 8.5 秒，延长至 12 秒的分数由同一轨迹计算。每组都使用同一个留出句式 `please fly up to the {red/blue} door`，没有新增任务词汇。

| 8.5 秒时限 | 每个方法的飞行次数 | JEPA 成功 | BC 成功 |
|---|---:|---:|---:|
| 训练文件中的单柜、交错双柜 | 12,288 | 12,271（99.86%） | 12,280（99.93%） |
| 同一生成规则的新单柜、交错双柜 | 12,288 | 12,263（99.80%） | 12,279（99.93%） |
| 六种新布局 | 36,864 | 32,460（88.05%） | 30,573（82.93%） |

[记忆对照](memory.py)从训练档案核对场景、起始状态和两条示教指令，保留两条示教都存在且有障碍的前 512 间单柜和 512 间双柜。第二行使用相同几何生成规则、独立随机流和相同指令，按顺序取有障碍的房间，不看策略结果。训练组要求两条示教都保留，新房间没有这项筛选。两组不是完全相同的难度配对。训练房间只出现在第一行的单独诊断里。

同类新房间只少成功 8 次，未发现明显的逐房记忆优势。新布局的成功率却下降 11.74 个百分点。**模型对房间参数变化较稳定，对障碍的摆法仍然敏感。** 这些环境仍共享程序化渲染器、门色、机型和观测模型。不能由此排除模型依赖纹理、相机或生成规则，也不能外推到实际建筑、3DGS 或真机。今后如果用这些成绩调整策略，应换一批独立结构做最终复核。

## 新布局如何查重

1. 沿六个最终检查点的初始化关系回溯三个训练阶段。实际读取 `reach`、`double`、`routes`、`paired/loft`、`exitbank` 的 68 个训练文件，以及配套验证与动作分支文件。去重后有 **30,718 个训练房间和 1,792 个验证房间**。核对 425,982 对训练分支的场景均属于对应训练档案。`training_chains` 给出各阶段权重哈希和来源。
2. [新采样器](holdout.py)按固定种子 71839031 抽取六类共 3,072 间房。每间保留全部指令和结果。对房间数组逐项查重，训练和验证交集都是零。每组的完整场景、初态、目标与指令都有 SHA-256 指纹，运行时再次比对。
3. [几何审计](novelty.py)还去掉外观、门色、房间尺寸和柜高，只保留每个柜子在地面投影的四条边。允许所有柜子排列和整体左右镜像。取各边坐标最大差值，再对所有可能匹配取最小值。六类中没有一间能与训练或验证中的同柜数布局在全部边上相差 20 cm 以内。三柜在训练中从未出现。此距离度量布局差异，与机身净距无关。
4. [可行性控制器](reference.py)读取真实几何和目标，单独在相同物理模型验证 6,144 条起点与目标组合。全部在 8.5 秒内无碰撞且连续悬停 10 帧。这个参考不需要学习停止信号，不参与策略推理、成绩排名或样本筛选。

| 新布局 | 对应训练布局最小边差 | JEPA 成功 | BC 成功 | JEPA 碰撞 | BC 碰撞 |
|---|---:|---:|---:|---:|---:|
| 居中窄柱 `pillar` | 40.4 cm | 83.85% | 81.32% | 16.08% | 18.47% |
| 错位孤岛 `islands` | 120.4 cm | 95.75% | 86.54% | 4.00% | 6.48% |
| 偏置门隙 `gate` | 142.8 cm | 92.99% | 85.25% | 2.02% | 7.55% |
| 双侧收窄 `funnel` | 55.9 cm | 91.50% | 85.55% | 7.19% | 9.77% |
| 三道折返 `switchback` | 没有三柜 | 69.03% | 62.97% | 21.81% | 12.52% |
| 门后分流 `splitter` | 没有三柜 | 95.20% | 95.98% | 3.48% | 1.50% |

每行 512 间房、6,144 次飞行，8.5 秒时限。`single`、`double` 是额外的熟悉布局难例对照，允许几何近邻，未计入六类。训练与推理配置见[双柜手册](CHALLENGE.md)。

## 区分成功率和碰撞率

| 六类合计 | JEPA 成功 | BC 成功 | JEPA 碰撞 | BC 碰撞 |
|---|---:|---:|---:|---:|
| 8.5 秒，正常 | 91.32% | 86.79% | 6.90% | 6.30% |
| 8.5 秒，延迟和噪声 | 84.79% | 79.08% | 11.30% | 12.46% |
| 8.5 秒，合计 | 88.05% | 82.93% | 9.10% | 9.38% |
| 12 秒，合计 | 90.57% | 84.90% | 9.12% | 9.38% |

JEPA 在 8.5 秒内多成功 1,887 次，误停 110 次，BC 误停 2,102 次。三个训练种子各自多成功 615、1,244、28 次，优势大小随种子变化明显。按布局分层、按房间重采样 10,000 次，固定三个训练种子并保留同房间的两条指令和两种观测，成功率差为 +5.12 个百分点，95% 区间 +4.61 到 +5.63。碰撞率差为 −0.28 个百分点，区间 −0.72 到 +0.15。不能认定 JEPA 更安全。

对主视频所用种子和条件的六类全部 6,144 条轨迹，重新积分控制量，500 Hz 接触检查与原记录一致，最大状态误差为零。三道折返的 255 次碰撞里，254 次已通过最后一个柜子并撞上目标反侧的墙，1 次撞柜。居中窄柱的 74 次碰撞全部为地面或天花板接触。这是两类不同的故障，分别需要检查出弯后重新定位和垂向控制。

## 复现

按 [SETUP.md](SETUP.md) 前三节安装环境和固定依赖。当前仓库已包含六份权重和指令缓存，运行以下命令无需下载 SigLIP。命令均从项目根目录运行。

```bash
export G="$AER/runs/generalization"
mkdir -p "$G"
python -m aer.fly --checkpoint aer/assets/slalom-exit.pt --text aer/assets/prompts.pt \
  --split holdout --layout switchback --room 0 --instruction 'please fly up to the red door'

python -m aer.generalize --out "$G" --seeds 0 1 2
python -m aer.reference --out "$G/reference.json"
python -m aer.holdout_stats --root "$G" --seeds 0 1 2 --physics --out "$G/results.json"
python -m aer.gallery --root "$G/seed0" --out "$G/generalization.html"
python -m aer.movie --suite "$G/seed0" --rooms 0 1 --device cuda --out "$G/generalization.mp4"
python -m aer.movie --suite "$G/seed0" --first-failure 2 --device cuda --out "$G/failures.mp4"
```

只复现视频时，第二个 Python 命令改用 `python -m aer.generalize --out "$G" --seeds 0 --modes normal`，再执行最后三条即可。程序在发送任何策略动作前比对发布的权重和场景指纹。`generalize` 和 `holdout_stats` 都默认使用发布的[查重结果](assets/generalization.json)。若 CPU 仿真与 CUDA 环境分开，在 CPU 侧运行 `python -m aer.bridge --port 28204`，在飞行与批评测命令加 `--port 28204`。

### 从实际训练数据重新查重

使用保留的训练目录，或者按[训练手册](CHALLENGE.md)的 `data`、`screen` 和 `exits` 命令重新生成示教。无需重新训练。以下命令假设已完成上面的全量评测。`memory` 额外读取示教记录，输出单独目录。只需新布局测试时可省略这一段。

```bash
export CHALLENGE="${CHALLENGE:-$AER/runs/challenge}"
python -m aer.novelty --data "$CHALLENGE" --out "$G/audit.json"
python -m aer.memory --data "$CHALLENGE" --out "$G/memory"
python -m aer.generalize --memory --audit "$G/memory/membership.json" \
  --out "$G/memory" --seeds 0 1 2
python -m aer.holdout_stats --root "$G" --seeds 0 1 2 --memory --physics \
  --out "$G/results-with-controls.json"
python -m pytest -q -p no:cacheprovider aer/tests
```

重新查重读取所有训练批次，缺文件或出现近重复时直接报错。新生成的示教与原档案可能存在浮点和筛选差异，可在 `audit.sources` 比较房间计数和场景数组哈希。已发布成绩来自原训练档案。
