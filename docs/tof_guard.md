# 四向测距避障与一步风险预测

[闭环对照](../reports/tof_guard.md) · [同预算对照](../reports/tof_matched.md) · [逐条结果](../reports/tof_guard.json) · [第一轮转移模型](tof_transition.md)

## 接口和选择

```python
from scale_nav.tof_transition import TransitionPlanner

avoid = TransitionPlanner("assets/tof/transition-guard.pt")
command = avoid(ranges, waypoint, base, previous)
```

保持原接口。输入为当前前、右、后、左四张 8×8 ToF 图（米）、机体系前右航点（米）、跟踪器命令和上一条下发命令（前右米数、顺时针转角弧度）。每个回合首次调用时上一命令为零。上层负责停车。选用监督模型时可替换为 `assets/tof/supervised-guard.pt`，两者都可用 `--tof-transition --tof-checkpoint` 接入。旧 `tof-transition-v1` 权重仍按原逻辑处理。

本轮将前向预测器用于动作选择。11 个候选由基础跟踪器和左右各 5 个动作构成。对每个动作 `u`，从当前测距编码 `z` 和上次动作 `p` 预测 `Δz = f(z,u,p)`，再将 `z + Δz` 归一化。用 `0.29 u + 0.74 v` 近似一步平移，`v` 为转到当前机体系的上一条位移。模拟航点向下一步移动和旋转，计算该处基础命令。用同一个高代价分类头估计下一步继续直行跟踪和任意可选动作中的最低风险。风险标签沿用总代价大于 2 的判定，无法直接当作碰撞概率。

| 选出的参数 | JEPA | 同结构监督 |
| --- | ---: | ---: |
| 训练余量 | 0.16 m | 0.16 m |
| 训练步数上限 / 选中步 | 6,000 / 1,500 | 6,000 / 6,000 |
| 当前动作高代价权重 | 96 | 64 |
| 反向侧移 / 后退扣分 | 2 / 1.5 | 5 / 1.5 |
| 侧移中提前恢复直行的最高扣分 | 2 | 2 |
| 下一步直行 / 最低风险权重 | 12 / 0 | 关闭 |
| 候选转角附加量 | 每侧移 1 m 加 1 rad | 0 |

惩罚在动作分类分数上相减。若上一命令侧移绝对值大于 0.051 m 且前进小于 0.13 m，则进入侧移保持状态，提前恢复直行扣分为 `2 × min(1,5 × 当前直行高代价分数)`。两份最终权重均未启用镜像平均或前向减速。JEPA 在选择动作后才调整侧移转角并限幅至 ±0.26 rad，预测阶段使用原候选动作，存在小幅近似误差。基础命令平移不超过 0.02 m 或最短量程达到 1.6 m 时原样传递限幅后的命令。网络无跨步缓存，无地图查询。单线程 CPU 预热 50 次、测量 450 次，JEPA 中位 / 95 分位为 0.774 / 0.792 ms，监督为 0.554 / 0.568 ms，均不含测距或通信。


### 次要到达分析

开发集仅按到达数排序时，`transition-progress.pt` 对应 `horizon-base`，沿用第一轮种子 701 和 0.10 m 余量的权重。当前高代价权重为 32，换向、后退和过早恢复直行的最高扣分依次为 5、1.5、2。下一步基础跟踪的预测代价权重为 12，不改候选转角。此分析追加于综合规则冻结和独立测试之后。两个规则下的成功和碰撞权衡见[实测表](../reports/tof_guard.md)。

## 候选和冻结规则

沿用 27 个训练房间和 10 个开发房间。分类与 JEPA 模型共享 261,318 参数结构，监督模型关闭转移损失，不使用未受训的前向头。分别比较三种来源。

- `base` 沿用[第一轮](tof_transition.md)的种子 701 和 0.10 m 余量。另保留第一轮 `escape-` 作为回归基线。
- `margin` 在原有 4,194,304 对近似转移和在线合成场景上重新训练，将余量增至 0.16 m，种子 1107。每 1,500 步用 `0.6 × 开发闭环分 + 0.4 × 合成闭环分 − 0.05 × 开发排序遗憾` 选模。相对 `base` 也改变了种子和选模方法，组间差异不能单归因于余量。
- `fit` 从两份 `base` 模型继续训练。先在 27 个训练场景采 8,640 个回合，最多 72 步，混合旧 JEPA 避障、直接跟踪和随机探索。每个实际动作经过 Crazyflow 的 125 个物理步并重采测距，得到 195,508 条转移。训练时按 2.5 cm 净空栅格近似判碰撞，2,293 个触碰步从转移损失剔除。11 个候选监督代价仍使用近似惯性。每个批次各取 512 个均匀飞行动作、净空小于 0.17 m 的飞行动作、原训练场景样本和合成样本。训练 2,400 步，每 600 步在内部开发集 2,560 条近似闭环选模。

`guard-` 变体固定网络，在开发集第一批 1,280 条随机路线扫描 192 个组合及对照，取前 8 个组合，与关闭镜像的对应组合和对照一起在第二批 3,840 条路线复核。扫描项包括当前代价、换向、后退、减速、侧向保持和转角，按 `到达率 − 0.6 × 碰撞率 + 0.12 × 平均路径效率` 评分。`horizon-` 仅对 JEPA 分别在另一批 1,920 条路线扫描 36 组当前与下一步权重，仍按此规则选择。`-static` 固定全部超参数，仅关闭一步预测，独立衡量推理时使用转移的收益。

上述校准用近似惯性。最终在 10 个开发房间重新采 1,920 条，实际运行 500 Hz 模拟，以 `到达率 − 0.6 × 碰撞率` 在 JEPA 和监督组内分别选择，保存 `freeze.json`。两者均选中 `margin`，故**最终部署网络在近似转移上训练**。`fit` 作为使用实际飞行转移的独立实验保留。随后只运行冻结对照，在训练和开发之外的 45 个场景使用全新随机目标对。测试没有参与冻结选择。

## 复现

环境及原缓存准备见[第一轮命令](tof_transition.md)。以下操作使用相同 Docker 容器和挂载的数据盘，分别在 Torch 与 Crazyflow/JAX 环境中执行。两个容器都设置以下路径，工作目录为 `/nav/src`。

```sh
base=/nav/runs/dec20/tof
out=/nav/runs/dec20/tof2
m=/nav/data/navmeshes
h=/nav/data/interior/navmeshes
mkdir -p "$out"
```

先用 Torch 训练两组较大净空余量模型。

```sh
export PYTHONPATH="/nav/src:/nav/refs/open_solved_jepa/src:$PYTHONPATH"
for k in jepa bc
do
  extra=""
  if [ "$k" = bc ]; then extra=--supervised; fi
  python scripts/train_tof_transition.py --pairs "$base/pairs" --rooms "$base/rooms" --steps 6000 \
    --interval 1500 --seed 1107 --margin .16 --output "$out/margin-$k" $extra
done
```

采集训练转移和两次批量闭环各需独立启动一个物理服务。先在 Crazyflow 容器执行下述命令，等待 Ready。`job` 按顺序取 `collect`、`selection`、`heldout`。每个服务会在对应的 Torch 客户端完成后退出。

```sh
job=collect
python scripts/tof_batch_dynamics.py --socket "$out/$job.sock"
```

Torch 采样、训练和校准如下。

```sh
python scripts/collect_tof_flight.py --rooms "$base/rooms" --meshes "$m" --checkpoint assets/tof/transition-recovery.pt \
  --output "$out/actual" --socket "$out/collect.sock"
for k in jepa bc
do
  python scripts/fit_tof_flight.py --rooms "$base/rooms" --meshes "$m" --pairs-root "$base/pairs" \
    --checkpoint "$base/$k/best.pt" --actual "$out/actual" --output "$out/fit-$k"
  python scripts/tune_tof_guard.py --rooms "$base/rooms" --meshes "$m" \
    --checkpoint "$base/escape-risk-$k/best.pt" --output "$out/guard-$k"
  for mode in margin fit
  do
    python scripts/tune_tof_guard.py --rooms "$base/rooms" --meshes "$m" \
      --checkpoint "$out/$mode-$k/best.pt" --output "$out/guard-$mode-$k"
  done
done
for mode in base margin fit
do
  input="$out/guard-$mode-jepa"
  if [ "$mode" = base ]; then input="$out/guard-jepa"; fi
  python scripts/tune_tof_horizon.py --rooms "$base/rooms" --meshes "$m" \
    --checkpoint "$input/best.pt" --output "$out/horizon-$mode"
done
```

然后在 Bash 中组装 14 个策略，给所有候选提供完全相同的起终点。分别启动 `selection` 和 `heldout` 服务后运行对应命令。

```sh
models=("escape-bc=$base/escape-risk-bc/best.pt" "escape-jepa=$base/escape-risk-jepa/best.pt")
for key in guard-{bc,jepa,margin-bc,margin-jepa,fit-bc,fit-jepa} horizon-{base,margin,fit}{-static,}
do
  models+=("$key=$out/$key/best.pt")
done
python scripts/check_tof_rooms.py --dev --resample 20340226 --pairs 96 --rooms "$base/rooms" --meshes "$m" \
  --output "$out/selection" --socket "$out/selection.sock" --policies "${models[@]}"
python scripts/summarize_tof_guard.py --root "$out" --freeze
python scripts/check_tof_rooms.py --resample 20270301 --pairs 32 --rooms "$base/holdout" --meshes "$h" \
  --output "$out/heldout" --socket "$out/heldout.sock" --policies "${models[@]}"
```

串行 280 条示教回归分别启动 Torch 服务和 Crazyflow 仿真。两个容器先设置一对匹配参数。两份主模型依次为 `model=horizon-margin` 配 `run=demo-jepa`、`model=guard-margin-bc` 配 `run=demo-bc`。次要分析使用 `model=horizon-base` 配 `run=demo-progress`。每组在服务就绪后运行对应客户端。

```sh
model=horizon-margin
run=demo-jepa

# Torch
python scripts/check_tof_foundation.py --policy transition --checkpoint "$out/$model/best.pt" --output "$out/$run" --serve

# Crazyflow
python scripts/check_tof_foundation.py --policy transition --checkpoint "$out/$model/best.pt" --output "$out/$run" \
  --source /nav/refs/ScaleNav --meshes "$m" --scenes /nav/data/interior/scenes
```

若仅校验仓库内冻结权重、逐条结果、分组和区间，在容器中执行 `python scripts/summarize_tof_guard.py --verify` 即可。

## 追加的短时脱困诊断

保持原冻结权重。在上一条动作显著侧移且前移较小时，将上一动作转换到当前机体系，投影到航点方向。估算进展低于 7.5 cm 时，按不足比例调整当前风险惩罚、侧向换向代价，以及朝侧方临时旋转的航点方向。每步重新计算，不存储额外动作或图像。这里估算的是命令进展，实际飞行的惯性可能使估算偏离真实位移。

仅在 10 个开发房间另外采样 1,280 和 2,560 条路线，分别筛选 48 组参数和复核前 11 组及基线。使用 `到达率 − 0.6 × (碰撞率 + 超时率) + 0.15 × 效率` 排序，复核时碰撞率增加不得超过 1.5 个百分点。最后用新种子另采 1,280 条，在 500 Hz 动力学检查每种控制器开启前后的变化。这份诊断不进入上文的 14 组冻结选择。脱困设置固定后，在原 45 个测试场景以新种子采集另 1,440 条路线，单独标为二次评估。两批结果分别记入报告的 `bypass`、`secondary`，规划器不读取路线类别。

```sh
variants=()
for key in base margin fit bc
do
  name="horizon-$key"
  if [ "$key" = bc ]; then name=guard-margin-bc; fi
  python scripts/tune_tof_bypass.py --rooms "$base/rooms" --meshes "$m" \
    --checkpoint "$out/$name/best.pt" --output "$out/bypass-$key"
  variants+=("$name=$out/$name/best.pt" "bypass-$key=$out/bypass-$key/best.pt")
done
# 在 Crazyflow 容器启动 job=bypass-audit 服务后运行
python scripts/check_tof_rooms.py --dev --resample 20370601 --pairs 64 --rooms "$base/rooms" --meshes "$m" \
  --output "$out/bypass-audit" --socket "$out/bypass-audit.sock" --policies "${variants[@]}"
# 重新启动 job=bypass-secondary 服务，所有动作参数保持冻结
python scripts/check_tof_rooms.py --resample 20271004 --pairs 16 --rooms "$base/holdout" --meshes "$h" \
  --output "$out/bypass-secondary" --socket "$out/bypass-secondary.sock" --policies "${variants[@]}"
```

本次冻结与追加分析文件如下。完全重训后若开发集排序有变化，应按实际排序更改源文件路径与上述串行回归模型。

```sh
mkdir -p "$out/assets"
cp "$out/horizon-margin/best.pt" "$out/assets/transition-guard.pt"
cp "$out/guard-margin-bc/best.pt" "$out/assets/supervised-guard.pt"
cp "$out/horizon-base/best.pt" "$out/assets/transition-progress.pt"
cp "$out/bypass-margin/best.pt" "$out/assets/transition-bypass.pt"
cp "$out/bypass-bc/best.pt" "$out/assets/supervised-bypass.pt"
cp "$out/bypass-base/best.pt" "$out/assets/transition-progress-bypass.pt"
cp "$out/bypass-fit/best.pt" "$out/assets/transition-flight-bypass.pt"
python scripts/summarize_tof_guard.py --root "$out" --old "$base" --assets "$out/assets" --output "$out/report.json"
```
