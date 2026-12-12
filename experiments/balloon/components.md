# 气球接触 · 预测和方差正则的分项消融

本轮沿用 [气球实验](README.md) 的训练种子 45、46、47，比较四种训练条件。两组新增策略只启用一个辅助项。其余两组复用确认 A 的原始 BPTT 和同种子的 λ=4 完整训练结果。统一预算为 200 次更新、每次 128 条带噪声轨迹，每条轨迹 150 拍。只评估第 200 次更新，无择优选模。

令 P 为预测下一拍隐层表征的均方差，V 为 `mean(relu(0.25 − sqrt(Var(z) + 0.0001)))`，其中方差按每个隐层通道跨时间和批次计算。V 对各通道标准差设下限，与 SADL 的供需桥接损失不同。

| 名称 | 总损失 | 权重和记录 |
|---|---|---|
| 基线 | L_task | [confirm](results/confirm/) 下的 `*-base` |
| 仅方差正则 | L_task + 4V | [components](results/components/) 下的 `*-spread` |
| 仅预测 | L_task + 4P | [components](results/components/) 下的 `*-prediction` |
| 两项合用 | L_task + 4(P + V) | [strong-a](results/strong-a/) 下的 `*-jepa` |

两项都只通过策略编码器回传辅助梯度，P 还训练预测器。各方案共用全局梯度裁剪，裁剪上限为 1。增加或移除预测器梯度也可能影响整体更新幅度。首批三种子的任务损失和预测均方差在四种条件间一致，核对 `L_两项 − L_仅预测 − L_仅方差 + L_基线` 的最大绝对误差为 9.54×10⁻⁷。这一等式只检查同一参数、同一轨迹的首批损失。训练后的成功率未必相加。

## 评测结果

**原动作头下两项合用的平均接触率最高，换成统一教师读出后优势消失。** 两个分项单独加入也没有稳定收益。各列依次给出种子 45、46、47 的接触数，单个数的分母为 512。差值以同一列的 BPTT 为参照，报告配对均值 ± 三个训练种子差值的样本标准差。

| 训练条件 | 原头接触数 | 原头接触率 | 差值（百分点） | 换头接触数 | 换头接触率 | 差值（百分点） |
|---|---|---:|---:|---|---:|---:|
| BPTT | 398 / 391 / 383 | 76.30% | — | 365 / 421 / 286 | 69.79% | — |
| 仅方差正则 | 324 / 440 / 426 | 77.47% | +1.17 ± 13.54 | 347 / 409 / 313 | 69.60% | −0.20 ± 4.77 |
| 仅预测 | 356 / 430 / 395 | 76.89% | +0.59 ± 8.06 | 362 / 417 / 245 | 66.67% | −3.13 ± 4.23 |
| 两项合用 | 375 / 430 / 429 | 80.34% | +4.04 ± 7.42 | 364 / 414 / 254 | 67.19% | −2.60 ± 3.21 |

| 训练条件 | 位置 R² | 速度 R² | 激发容量 | 换头动作 MSE |
|---|---:|---:|---:|---:|
| BPTT | 0.66791 | 0.45907 | 0.32290 | 0.009432 |
| 仅方差正则 | 0.67096 | 0.46064 | 0.32417 | 0.009572 |
| 仅预测 | 0.67759 | 0.46374 | 0.31850 | 0.009200 |
| 两项合用 | 0.67407 | 0.46384 | 0.32282 | 0.009315 |

原头条件下，相对基线的总接触数变化为仅方差正则 +18、仅预测 +9、合用 +62。三个条件在种子 45 下均下降。仅预测组有更高的平均位置 R² 和更低的换头动作 MSE，但换头后每个种子的接触数都下降。合用组换头同样逐种子下降。现有数据无法把原头的平均提升归因于某一个分项，也不支持按此读出规则迁移时存在稳定的控制收益。以上结论仅限 45–47 这三个训练种子。

## 训练中的约束强度

在 [分项日志](results/components/train.jsonl) 中，V 可从仅方差正则组的 `(total−task)/4` 读出。在 [合用日志](results/strong-train.jsonl) 中，用 `(total−task)/4−mse` 计算，取前三个训练种子。第 1 次更新的 V 依次约为 0.00788、0.00615、0.00835。第 60 至 200 次更新每 10 次记录一次，共 45 个记录点。合用组的 V 全部小于 10⁻⁶，单独使用方差正则时只有种子 47 第 100 次更新的 V 大于 10⁻⁶，约为 0.000144。该正则在抽查的后期更新中很少触发，早期更新仍可能改变后续参数和轨迹。日志未覆盖每次更新。

## 如何复现

先依照 [主指南](README.md) 的步骤解包 dani 固定提交、应用 `observations.patch`、构建镜像，继续在解包后的源码根目录执行。训练前在该临时目录中应用一次[训练器补丁](components.patch)。它只增加 `--components` 选项，原命令仍可用。若已应用可跳过第一行。

```bash
patch -p1 < experiments/balloon/components.patch
exp=experiments/balloon
"$exp/run.sh" "$exp/check_components.py"
"$exp/run.sh" "$exp/train.py" --components --seeds 45 46 47 \
  --weight 4 --batch 128 --iterations 200 --output /outputs/parts
"$exp/run.sh" "$exp/evaluate.py" --checkpoints /outputs/parts/200 \
  --probe-seeds 6907 6908 --eval-seeds 6905 6906 --output /outputs/eval-parts
"$exp/run.sh" "$exp/readout.py" --checkpoints /outputs/parts/200 \
  --fit-seed 6907 --test-seed 6908 --eval-seeds 6905 6906 --output /outputs/refit-parts
```

[梯度测试](check_components.py)验证 V 对预测器梯度为零、P 能更新预测器，以及两个分项的梯度和等于完整辅助梯度。在 GPU 上，默认矩阵精度下两条求和路径有约 1.26×10⁻⁶ 的舍入差。此代数测试用 `jax.default_matmul_precision("highest")` 并保留绝对容差 10⁻⁶。训练和评测仍用原精度。[六路训练日志](results/components/train.jsonl)按种子从小到大排列，同一种子先仅方差正则、再仅预测。在仅方差正则组，日志里的 `mse` 只用作诊断。仅方差正则组可用 `(total−task)/4` 复算 V。实测在共享 RTX 4070 Ti SUPER 上使用 3 核 CPU 配额，关闭 JAX 显存预分配，训练分配池比例为 0.10，六路并行 200 次更新共用 390.93 s，含训练步编译。复现可使用主指南提供的单卡启动器。

若只需核验随附权重，跳过训练，将两个 `--checkpoints` 参数改成 `experiments/balloon/results/components/policies`。下方命令核对随附的四组逐回合统计，并汇总各训练种子的配对差。

```bash
experiments/balloon/run.sh experiments/balloon/summarize_components.py
```

独立评测保留原动作头。换头实验冻结全部编码层，对 6907 的长训教师轨迹拟合相同的标准化岭回归读出，在 6908 教师轨迹上计算动作 MSE。换头权重另用 `--fit-only` 从同一拟合集重新导出，核对前两层权重与原头模型逐值一致。两个版本都在 6905、6906 各 256 场闭环运行。每个种子都使用相同的 512 个场景，三次训练合计 1536 场包含重复场景，按三个训练种子配对解读。原头和换头各使用各自的匹配基线。

[原头结果](results/components/summary.json) · [原头逐回合记录](results/components/episodes.csv) · [换头结果](results/components/readout/summary.json) · [换头逐回合记录](results/components/readout/episodes.csv) · [四组配对统计](results/components/comparison.json)
