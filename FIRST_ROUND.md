# 第一轮 · JEPA 表征与飞行任务对照实验

本页保留首次对照的范围和结论。第二轮增加了已知丢帧时的冻结专家补偿，并直接调用作者的训练模块。[分支首页](https://github.com/superboySB/crazyflow/tree/dani-jepa) 提供更新后的建议和命令。

## 结论与选择

**在这五个分支和已测预算下，建议保留原有控制或规划方法。** 有些物理量更容易从隐层读出，额外的表征损失却未能稳定提高任务成功率。最明确的可用改动是给 YOPO 做深度缺测微调。后续加上 JEPA 没有多通过一张地图。

下面的成功数左侧为同预算对照，右侧为在同一任务损失上加表征预测。百分点差使用未四舍五入的原始计数。每行都在闭环仿真中计分。

| 分支 | 配对任务结果 | 如何使用这个结果 |
|---|---|---|
| [dani](experiments/balloon/README.md) | 气球接触，追加 18 对短训，7,187 → 6,882 / 9,216（λ=4） | 原动作头 -3.31 个百分点。冻结编码器、统一重训动作头后为 +0.05 个百分点。保留长训 BPTT |
| [dani-zuanfeng](experiments/gap/README.md) | 65°–70° 穿缝，11,887 → 11,875 / 20,480（λ=10） | 五个种子的短轴位置解码误差都降低，平均改善 0.063 mm。穿越率降 0.06 个百分点。保留 GRU 和 BPTT |
| [dani-crazyrl](experiments/tof/README.md) | PPO 蒸馏，22,569 → 22,560 / 24,576 | 初测 +0.52 个百分点，12 个训练种子复核 −0.04，重采样 95% 区间 [−0.67, +0.60]。保留纯行为克隆 |
| [dani-appo](experiments/tof/README.md) | APPO 蒸馏，5,630 → 5,605 / 6,144 | 速度、净空、距离三项 R² 均提高，成功率却降 0.41 个百分点。保留纯行为克隆 |
| [dani-yopo](experiments/yopo/README.md) | 50% 深度块缺失，102 → 102 / 108 | 原策略在 36 张新地图上成功 30 次。单独缺测微调和加 JEPA 均为每种子 34 次，三组逐场成败一致。需要抵抗缺测时可先做任务微调 |

**孙俊涵的两项方法。** 在最适合做动作条件比较的 ToF 上，另测了 INTACT 双意图头及 SADL 约束。小权重、统一上一动作尺度后，初筛有微弱优势。固定条件换六个训练种子及评测池，PPO 普通蒸馏、加 INTACT、再加 SADL 依次为 11,291、11,227、11,198 次成功，分母均为 12,288。这里测试的是辅助训练的贡献。没有目标图像的任务未采用原版 INTACT Direct 推理。

**为什么会出现分歧。** 线性探针只检查固定轨迹里某个量能否从隐层读出。接触和穿缝还取决于时机、速度和执行延迟。已有多帧历史的策略能利用相邻窗口重叠去预测下一拍，预测变准未必改变实际动作。学生一旦偏离教师轨迹，后续接收的观测也会改变。因此这里同时报告物理量探针、原动作头闭环和能做的冻结编码器对照。

## 先选任务

每一行都链接到一份可以单独运行的指南。先按下节创建实验目录，再在该目录根部执行任务指南里的命令。四份指南分别给出 Docker、数据与训练、检查点、推理、评测、状态切片、动作单位、损失和终止条件。所有成绩来自仿真。

| 固定分支 | 本次实验的基线 | 输入 → 输出 | 训练与计分 | 复现入口 |
|---|---|---|---|---|
| [dani](https://github.com/superboySB/crazyflow/tree/7285978c51ff9bb16c3796e8ea6fb4beef07c5ea) | 气球接触，完整动力学 BPTT | 检测框、姿态、角速度和历史共 65 维 → 3 个姿态角及总推力 | 10 项可微代价 → 首次接触 | [气球指南](experiments/balloon/README.md) |
| [dani-zuanfeng](https://github.com/superboySB/crazyflow/tree/150ad40cd309af839dcd0a4a8bbf14efb53291f0) | 大倾角穿缝，GRU + BPTT | RGB 图像矩 8、姿态 2、前动作 4、记忆 96 → roll、pitch、yaw 角速度和推力比例 | 穿越、净空、跟踪、恢复代价 → 碰撞盒完全通过 | [钻缝指南](experiments/gap/README.md) |
| [dani-crazyrl](https://github.com/superboySB/crazyflow/tree/ad34cee78518bf2395556d6dc6588fb704ee8f9e) | PPO 教师的行为克隆学生 | 10×28 历史和 8×8 深度 → 4 个动作均值 | 教师 5 项奖励，学生动作 MSE → 连续到达并悬停 | [ToF 指南](experiments/tof/README.md) |
| [dani-appo](https://github.com/superboySB/crazyflow/tree/8863ec443359dc3050727edb5781a36c899d1c6b) | APPO 教师的行为克隆学生 | 同一 344 → 4 接口，独立权重、归一化器和训练数据 | 同上，每个教师单独做对照 | [ToF 指南](experiments/tof/README.md) |
| [dani-yopo](https://github.com/superboySB/crazyflow/tree/ea52563a30898d1b1f95d9245ff143dcbc96e00f) | 深度块缺测下微调 YOPO 视觉编码器 | 96×160 深度及 9 维运动与目标 → 15×10 候选，执行 9 维终点状态 | 4 项代价及代价回归 → 球包络无接触到达 | [YOPO 指南](experiments/yopo/README.md) |

评测启动后，`dani-yopo` 更新至 [73fa0f4](https://github.com/superboySB/crazyflow/tree/73fa0f4af64036534280d314284c3356c15aaa8e)，新增吞吐量报告和文档。再次核对了 [实验输入哈希](experiments/yopo/inputs.sha256)，均与 ea52563 一致。

分支的任务、传感器和碰撞条件都不同。只做每行内的配对比较。气球测试从随机初始化开始，钻缝与 YOPO 从发布权重微调，ToF 测的是小网络模仿发布策略。没有用这些短试验替代原版全程训练的成绩。

## 复现准备

在 dani-jepa 仓库根目录运行以下命令。若已经按分支首页创建了 ToF 工作树，在该工作树直接按各任务的指南运行。

```bash
bash experiments/prepare "$PWD" ../crazyflow-study
cd ../crazyflow-study
```

脚本校验五个固定提交是否可用，缺少时从原仓库的 origin 获取。实验以 `ad34cee` 为基底，原 PPO 文档保留在 `README-ppo.md`。不同分支的 Python 模块、容器和资产存在差异。气球与钻缝分别从原提交解包，YOPO 用独立工作树，ToF 共享两分支相同的仿真环境。各自的启动命令请在新的终端中从实验根目录开始执行，勿在同一个解包目录重复写入输出。

## 为什么这样测试

资料为本地《CleanJepa_复现与具身表征分析.pdf》16 页，SHA-256 为 `bb7e82cf2a3329723c1f5a8cbf3bcd2a28c9293081e4aa214b1403ca502cf0f1`，以及 [CleanJepa 702caae](https://github.com/HappyFox001/CleanJepa/tree/702caae54ec954b1df6d635d77154886d43d86bc)。PDF 第 4–5 页中，同一份 PushT 权重的成功数因上一动作接口改变而从 219/300 变为 263/300。第 8 页的 SADL 小实验中，编码器激发容量增加，位置解码 R² 却下降。这里沿用三个独立检查。

1. **输入是否因果**。策略只看当下可用的传感器和历史。未来帧只构造训练目标。固定控制接口、初值与部署网络，保留回合边界，避免把额外观测、不同动作尺度或规划器替换算作表征收益。
2. **表征学到了什么**。冻结网络，在同一批数据上比较物理量的线性解码，并单列容量、预测误差或动作误差。预测下一拍优于复制只说明预测任务有进展。
3. **飞机是否完成任务**。用未参与训练的场景做闭环。看相同训练预算的主指标，记录每个训练种子及负结果。若初筛有收益，换种子或地图复核。对多次复用的场景，不将所有重复回合视作独立样本。

孙俊涵作为第一作者的 [INTACT](https://github.com/zju3dv/INTACT-JEPA/tree/f090746) 在同一动作头联合学习实际局部转移与未来目标意图。[SADL](https://github.com/zju3dv/SADL/tree/45dc31a) 约束投影前编码器的容量，防止只看投影输出而遗漏退化。CleanJepa 的 [#78](https://github.com/HappyFox001/CleanJepa/pull/78) 和 [#77](https://github.com/HappyFox001/CleanJepa/pull/77) 是 HappyFox001 提交的第三方实现。本实验没有把它们直接等同于官方模型。

飞行任务通常只有目标方向、框或门像素，没有唯一的目标视图。两张外观相近的图像也可能对应不同速度与姿态。ToF 有完整动作日志，适合对照双意图和 SADL。另两条 BPTT 路线保留可微控制目标，直接预测下时刻的策略表征。YOPO 训练样本是独立视角，改测遮挡后的干净视觉特征预测。所有辅助头都只在训练时使用。

## 怎样核对原始结果

- 气球指南提供逐场 CSV、权重和重拟合动作头的验证。先比较同预算的原 BPTT，再看长期发布权重作为参照。
- 钻缝的 [逐种子统计](experiments/gap/paired.json) 包含配对独赢、独输与短轴误差。[间歇丢帧](experiments/gap/dropout.json) 单列，不混进正常通过率。
- ToF 的 [逐模型记录](experiments/tof/evidence/runs.csv)、[全窗探针](experiments/tof/evidence/full-probe.csv) 和 [逐场记录](experiments/tof/evidence/episodes.npz) 可以按模型名关联。原始教师、短预算、动作尺度消融均有单独标识。
- YOPO 重点看球包络无接触成功。中心未发生碰撞仍可能有机臂或桨触碰。原始策略、任务微调、附加 JEPA 使用相同的地图和缺测随机流。复查时将六份外置权重复制到从固定提交解包的新目录，重新推理 8301 号无缺测场景。输出轨迹的 SHA-256 与批量评测一致。

这些实验没有涉及实飞，不能证明真机鲁棒性。可复现的是锁定的代码、配置、种子和评分协议。不同 GPU、编译器与算子版本可能引起数值差异。

## 只核对数据或直接加载模型

在实验根目录运行下列命令，不需要训练。第一行用 Python 3.10+ 标准库从存档逐项核查气球、钻缝、YOPO 和 ToF 成功数，输出每组的配对差。第二行核算气球各阶段的探针和配对区间。ToF 按训练种子和地图重采样的区间见其单独指南。

```bash
python3 experiments/verify_results.py
python3 experiments/balloon/compare.py
```

第一轮本地存档另有约 289 MiB 的可选 `jepa-weights` 目录。Git 分支包含复现脚本和气球权重，其他旧模型可按任务指南重训。使用模型前先按相应指南准备仿真环境。

| 目录 | 如何加载 |
|---|---|
| `jepa-weights/tof/<组名>` | 复制到实验工作树的 `outputs/<组名>`，用 `infer.py --checkpoint` 选择文件。模型全名和 SHA-256 见 `runs.csv` |
| `jepa-weights/yopo` | 六份微调权重。复制到 YOPO 工作树 `outputs/jepa-adapt/`，按 YOPO 指南做单次推理。重跑探针另需采集数据 |
| `jepa-weights/gap` | 15 个单专家及 config.json。复制到钻缝临时工作树的 `outputs/paired/`，通过 `--checkpoint` 重新评测 |
| `experiments/balloon/results` | 不同训练条件的权重与跟踪数据，按气球指南的直接验证命令调用 |

若使用同级权重目录，执行 `python3 experiments/verify_results.py --weights ../jepa-weights` 可一并核对 ToF 和 YOPO 权重与实测记录的哈希。运行 `(cd ../jepa-weights && sha256sum -c --quiet SHA256SUMS)` 可以检查全部 247 份外置权重。
