# 四向 ToF 的动作条件转移与避障

[独立闭环结果与统计区间](../reports/tof_transition.md) · [逐条结局与权重摘要](../reports/tof_transition.json) · [基础跟踪器与惯性](tof_foundation.md)

## 使用冻结模型

```python
from scale_nav.tof_transition import TransitionPlanner

planner = TransitionPlanner("assets/tof/transition-recovery.pt")
command = planner(ranges, waypoint, base, previous)
```

与 `FoundationPlanner` 同接口。4 Hz 更新，`ranges` 为前、右、后、左四张 8×8 欧氏测距图，单位米，未命中为 4。`waypoint` 是相对机体的前、右位移，单位米。`base` 与 `previous` 都是前移米数、右移米数、顺时针转弧度，分别为上层跟踪器建议和上一条实际下发命令，首步 `previous` 置零。CPU 推理只依赖当前测距和这三个向量，不保留跨步状态。上层仍负责停车。开阔区域最小量程达到 1.6 m，或基础平移不超过 0.02 m 时，直接传递限幅后的基础命令。

| 资产文件 | 训练 | 高代价惩罚权重 | 保持侧向及抑制后退 |
| --- | --- | ---: | --- |
| `transition.pt` | 转移 | 0 | 关 |
| `transition-risk.pt` | 转移 | 8 | 关 |
| `transition-recovery.pt` | 转移 | 8 | 开 |
| `supervised-risk.pt` | 同结构监督 | 12 | 关 |
| `supervised-recovery.pt` | 同结构监督 | 12 | 开 |

## 数据、优化和选择

1. 对有网格的 37 个训练场景按场景名排序，序号从零计，4 的倍数为内部开发集 10 个，其余 27 个仅作训练。另 1 个示教验证场景以及正式 45 个场景均不参与学习或选择。训练随示教位姿扰动位置和偏航，从对应 3DGS 体素重测。固定高度下用 2.5 cm 净空栅格为 11 个候选打分，包含原始动作和左右各 5 个动作。评分看 5 步近似惯性运动，每段 3 个采样点，同时考虑越界、余量、进度及动作连续性。
2. 为学动作条件转移，55% 概率按 8.5 cm 余量教师选动作，其余均匀抽样。执行近似首步位移 `0.29 u + 0.74 v`，其中 `v` 是旋到当前机体系的上一命令，再从新位姿重新测距。学习排序时按 10 cm 余量重算目标。训练 4,194,304 对、内部开发 131,072 对。每次更新各取 2,048 个场景样本和在线合成样本，合成样本加入漏检、表面偏移等扰动。**训练转移使用近似动力学**，实际 500 Hz 飞行用于独立评估。
3. 261,318 参数网络将测距编码为 96 维 `z`。给定 `z`、航点和命令预测所需变化 `m`，共享逆模型从 `z,m,z⊙m` 和控制上下文判别 11 个动作。基础损失为动作分类、0.38 倍期望相对代价、0.20 倍高代价二分类。高代价标签为候选总代价超过 2，亦受进度等因素影响，不能解读为碰撞概率。
4. 转移模型在此基础上加入动作条件增量预测 `0.35 MSE`、`0.20` 倍逆动作分类及 `0.10` 倍 [Open Solved JEPA](https://github.com/vanwayplus/open_solved_jepa) 的 `tangent_hybrid_loss`。前向头输入当前状态、实际动作和上一命令。增量目标为 `stopgrad(z_next − z)`，意图只在执行了最优动作的有效转移上对齐该目标。逆模型也对有效的真实观测差分反推执行动作。监督对照关闭上述三项，保留同一结构、样本、种子与优化过程。部署用意图和逆模型一次输出，前向头只供训练和诊断。
5. 种子 701，AdamW 训练 6,000 步，每 1,500 步按 8,192 个合成闭环得分减去 0.12 倍开发集排序遗憾选模。监督取 6,000 步，转移取 4,500 步。固定参数后，从 `0,1,2,4,6,8,12` 中选择 λ，以 `logit − λ sigmoid(danger)` 排序。选择分为 60% 开发场景 77 条路线各 24 个扰动起点的闭环得分和 40% 合成闭环得分。
6. 为减少左右摇摆，另在同一 10 个开发场景每场重采 128 个通畅和 128 个有阻挡的目标对。上一步侧向绝对位移超过 0.051 m 且前移小于 0.13 m 时，对反向侧移的绕行动作扣分，基础动作可随时恢复。另给后退动作扣分。扫描 5 个换向代价、3 个转角混合系数、2 个后退代价，在碰撞率相对原风险版增加不超过 1 个百分点的条件下最大化 `到达率 − 0.5 × 超时率 − 0.6 × 碰撞率`。两组都选出 `(4,1,1)`，即换向扣 4，保持原候选转角，后退扣 1。此处校准用近似惯性和开发场景，不做在线搜索。

## 复现

以下命令在项目 Docker 容器中运行，工作目录为 `/nav/src`，`/nav` 指向数据盘。Torch 环境需 PyTorch、Triton、SciPy、Shapely 2、plyfile，及 Open Solved JEPA 的 `src/cka_losses.py`，本次文件 SHA-256 为 `80a694482d4e26804597579f030f698fa2bde1a438b1adc6d04d5c04089bb685`。物理仿真命令在另一 Crazyflow/JAX 容器中运行，两个容器共用数据盘和 Unix 套接字。请使用新的输出目录，避免复用其他划分留下的缓存。

```sh
export PYTHONPATH="/nav/src:/nav/refs/open_solved_jepa/src:$PYTHONPATH"
o=/nav/runs/dec20/tof
s=/nav/data/interior/scenes
m=/nav/data/navmeshes
python scripts/cache_tof_rooms.py --source /nav/refs/ScaleNav --meshes "$m" --scenes "$s" --output "$o/rooms"
python scripts/tof_pairs.py --rooms "$o/rooms" --output "$o/pairs"
python scripts/train_tof_foundation.py --steps 6000 --batch 4096 --interval 2000 --validation-size 8192 --output "$o/large"
python scripts/train_tof_transition.py --pairs "$o/pairs" --output "$o/jepa"
python scripts/train_tof_transition.py --pairs "$o/pairs" --output "$o/bc" --supervised
for p in jepa bc
do
  python scripts/calibrate_tof_risk.py --rooms "$o/rooms" --checkpoint "$o/$p/best.pt" --output "$o/risk-$p"
  python scripts/sweep_tof_recovery.py --rooms "$o/rooms" --meshes "$m" --checkpoint "$o/risk-$p/best.pt" --output "$o/escape-risk-$p"
done
```

旧模型复现见[基础控制器](tof_foundation.md)。进入评测前冻结所有配置。仅为独立几何测试，在 45 个新场景最大连通区域内采样 1.6–5 m 的起终点。起终点距可行走边缘至少 0.18 m，初始航向朝向目标再叠加 ±0.45 rad，高度为离地 0.35 m。按场景名排序，种子为 20261221 加场景序号。每场 16 条直线可达、16 条直线受阻，全部策略使用同一批起终点。无需读取正式评测指令、轨迹或目标。批量运行将同一 `Flight._advance` 以 JAX `vmap` 展开，用 Detour 多边形检查整段 125 个物理步及命令起点。

```sh
# Torch
h=/nav/data/interior/navmeshes
python scripts/tof_holdout.py --rooms "$o/rooms" --meshes "$h" --scenes "$s" --output "$o/holdout"

# Crazyflow，先比较串行和批量轨迹，再启动服务
o=/nav/runs/dec20/tof
python scripts/tof_batch_dynamics.py
python scripts/tof_batch_dynamics.py --socket "$o/flight.sock"

# Torch，服务 Ready 后运行
python scripts/check_tof_rooms.py --rooms "$o/holdout" --meshes "$h" --socket "$o/flight.sock" --output "$o/escape-test" --policies \
  direct=direct old=/nav/runs/vla/tof/best.pt large="$o/large/best.pt" \
  bc="$o/bc/best.pt" jepa="$o/jepa/best.pt" risk-bc="$o/risk-bc/best.pt" risk-jepa="$o/risk-jepa/best.pt" \
  escape-bc="$o/escape-risk-bc/best.pt" escape-jepa="$o/escape-risk-jepa/best.pt"
```

另用 38 个示教场景的 280 条轨迹作回归检查。依次对下表参数运行一次 Torch 服务及一次串行仿真，两个容器都设置相同的 `out`、`model`、`kind`。直接跟踪与原基础权重沿用[旧评测](../reports/tof_foundation.md)中 `/nav/runs/vla/lowlevel` 的 `direct` 和 `foundation` 两组。

| kind | model | out |
| --- | --- | --- |
| foundation | large | pure |
| transition | bc / jepa | bc-eval / jepa-eval |
| transition | risk-bc / risk-jepa | risk-bc-eval / risk-jepa-eval |
| transition | escape-risk-bc / escape-risk-jepa | escape-bc-eval / escape-jepa-eval |

```sh
# 示例，两个容器分别设置
o=/nav/runs/dec20/tof
kind=transition
model=escape-risk-jepa
out=escape-jepa-eval

# Torch
python scripts/check_tof_foundation.py --policy "$kind" --checkpoint "$o/$model/best.pt" --output "$o/$out" --serve

# Crazyflow
python scripts/check_tof_foundation.py --policy "$kind" --checkpoint "$o/$model/best.pt" --output "$o/$out" \
  --source /nav/refs/ScaleNav --meshes /nav/data/navmeshes --scenes /nav/data/interior/scenes
```

校验仓库内随附的结局、分组、区间和五个权重可直接运行 `python scripts/summarize_tof_transition.py --verify`，仅需 NumPy。若完全重训，请将五个对应权重按上表命名到单独目录，再使用 `python scripts/summarize_tof_transition.py --root "$o" --old /nav/runs/vla/lowlevel --assets "$o/assets" --output "$o/report.json"` 读取两套原始评测。不同机器重训的权重字节及浮点边界可能有差异。
