# 在同一批 500 Hz 轨迹上比较 JEPA 与监督避障

[场景结局、置信区间和冻结记录](tof_matched.json) · [前两批对照](tof_guard.md) · [训练方法](../docs/tof_guard.md)

上一批脱困实验中，飞行转移适配版比未适配的监督模型多到达 27 次。为检查训练预算的影响，本次给监督组补齐相同的飞行数据、训练步数上限和脱困校准。**本次 JEPA 到达 2,180/2,880，监督组到达 2,190/2,880，差异的置信区间跨零。** JEPA 少碰撞 48 次，多超时 58 次。对齐前向减速后，两者的碰撞数相同。不同测试批次的路线有变化，不能把组间差异的变化全部归因于训练预算。

## 配对设计

- 同一批 27 个训练场景和 10 个开发场景。两组初始训练均使用种子 701、0.10 m 教师余量和 6,000 步预算，以同一规则选出的初始权重分别位于第 4,500 和 6,000 步。两者使用相同的 195,508 条实际动力学转移、净空不足 0.17 m 的额外重采样、原训练数据和合成数据，再训练 2,400 步，均选择末步权重。训练步数上限一致，JEPA 额外的前向、逆向和意图损失会增加计算量。
- 两组均使用镜像平均、当前风险权重 32、侧向换向代价 5、后退代价 1.5，脱困校准均选中 `(0, 0.2, 0, 1)`。低进展时将风险惩罚降至最低 20%，未转动临时航点。开发集上，JEPA 选择了最高 25% 的前向减速和权重为 4 的一步预测，监督组未减速。监督组未学习前向头，不使用额外的预测权重扫描。额外对照分别关闭这两个操作或给监督加同样的减速。
- 在[上一轮研究](tof_guard.md)使用过的 45 个场景中重新采样，每场 32 个通畅和 32 个受阻目标，种子从 20271212 起。这是本轮**第三批几何评测**，房间与前两批相同，起终点独立重采。所有 9 个配置在执行本批测试前一并冻结。准确终点始终已知，4 Hz 出动作、500 Hz 动力学、0.75 m 到达半径、100 步上限。未使用语言或 RGB 航点。所有统计均在本批内配对。

## 闭环结果

| 配置 | 减速 | 前向预测 | 脱困 | 到达 | 碰撞 | 超时 | 受阻到达 / 1,440 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| guard-fit-bc | 无 | 无 | 无 | 2,140 | 261 | 479 | 757 |
| guard-fit-jepa | 有 | 无 | 无 | 2,112 | 233 | 535 | 733 |
| horizon-fit | 有 | 有 | 无 | 2,122 | 223 | 535 | 741 |
| **bypass-fit-bc** | 无 | 无 | 有 | **2,190** | **314** | **376** | **794** |
| **bypass-fit** | 有 | 有 | 有 | **2,180** | **266** | **434** | **785** |
| matched-static | 有 | 无 | 有 | 2,177 | 284 | 419 | 784 |
| matched-bc-slow | 有 | 无 | 有 | 2,171 | 271 | 438 | 782 |
| matched-fast | 无 | 有 | 有 | 2,202 | 314 | 364 | 810 |
| matched-fast-static | 无 | 无 | 有 | 2,188 | 332 | 360 | 795 |

以下差值均为百分点，括号为对场景整体进行 10,000 次配对重采样的 95% 区间。未针对多重比较校正，也未涵盖重新训练的波动。

| 对照 | 到达 | 碰撞 | 超时 |
| --- | ---: | ---: | ---: |
| 两组各自校准，JEPA 减监督 | −0.35 [−1.28, 0.59] | −1.67 [−2.50, −0.90] | +2.01 [1.28, 2.74] |
| 同上，仅计受阻 | −0.63 [−2.36, 1.18] | −3.19 [−4.86, −1.60] | +3.82 [2.43, 5.14] |
| 两组都减速、关闭前向，JEPA 减监督 | +0.21 [−0.42, 0.80] | +0.45 [−0.21, 1.11] | −0.66 [−1.42, 0.03] |
| 两组均不减速、关闭前向，JEPA 减监督 | −0.07 [−0.56, 0.42] | +0.63 [−0.10, 1.35] | −0.56 [−1.22, 0.10] |
| JEPA 增加一步预测，保留减速和脱困 | +0.10 [−0.35, 0.56] | −0.63 [−1.11, −0.14] | +0.52 [0.00, 1.04] |
| JEPA 增加减速，保留一步预测和脱困 | −0.76 [−1.46, −0.07] | −1.67 [−2.43, −0.90] | +2.43 [1.74, 3.13] |

固定同一模型逐项切换可以看到，一步预测在减速条件下少碰撞 18 次、多到达 3 次，减速在开启前向预测时少碰撞 48 次、少到达 22 次。两个效应来自不同对照，不能相加。脱困在 JEPA 上多到达 58 次、多碰撞 43 次、少超时 101 次，在监督组多到达 50 次、多碰撞 53 次、少超时 103 次。

## 复现

两份独立部署权重分别为 `assets/tof/transition-flight-bypass.pt` 和 `assets/tof/supervised-flight-bypass.pt`。直接核验仓库内记录可运行 `python scripts/summarize_tof_matched.py --verify`。完整复现先按[训练命令](../docs/tof_guard.md)构建 `guard-fit-bc`、`guard-fit-jepa`、`horizon-fit` 及 `bypass-fit`，在相同 Docker 环境和输出树追加以下命令。

```sh
base=/nav/runs/dec20/tof
out=/nav/runs/dec20/tof2
python scripts/tune_tof_bypass.py --rooms "$base/rooms" --meshes /nav/data/navmeshes \
  --checkpoint "$out/guard-fit-bc/best.pt" --output "$out/bypass-fit-bc"
python scripts/summarize_tof_matched.py --root "$out" --prepare

# Crazyflow 容器，使用同一 out 路径
python scripts/tof_batch_dynamics.py --socket "$out/matched.sock"

# Torch 容器内使用 Bash，等物理服务 Ready
policies=()
for key in guard-fit-bc guard-fit-jepa horizon-fit bypass-fit-bc bypass-fit \
           matched-static matched-bc-slow matched-fast matched-fast-static
do
  policies+=("$key=$out/$key/best.pt")
done
python scripts/check_tof_rooms.py --resample 20271212 --pairs 32 --rooms "$base/holdout" \
  --meshes /nav/data/interior/navmeshes --output "$out/matched" --socket "$out/matched.sock" \
  --policies "${policies[@]}"
mkdir -p "$out/assets"
cp "$out/bypass-fit/best.pt" "$out/assets/transition-flight-bypass.pt"
cp "$out/bypass-fit-bc/best.pt" "$out/assets/supervised-flight-bypass.pt"
python scripts/summarize_tof_matched.py --root "$out" --assets "$out/assets" --output "$out/matched-report.json"
```
