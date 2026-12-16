# 从状态转移到局部航点

[实验结果](../reports/transition.md) · [复现入口](../scripts/transition.sh) · [模型](../scale_nav/transition.py) · [低层](tof_foundation.md) · [原始航点方案](waypoint.md)

## 每一层负责什么

沿用 [open_solved_jepa 的 platonic_intact 训练目标](https://github.com/vanwayplus/open_solved_jepa/blob/fe5a80305fbfded21a6a9d4c81e4aad59253b38d/src/train.py#L222-L311) 和[切向映射](https://github.com/vanwayplus/open_solved_jepa/blob/fe5a80305fbfded21a6a9d4c81e4aad59253b38d/src/models.py#L113-L217)。[VLA-AN](https://arxiv.org/abs/2512.15258) 及其 [T-RO 扩展工作 VLN-AR](https://doi.org/10.1109/TRO.2026.3754505) 只启发语义指引与局部避障的分工。这里的飞行控制、训练样本、图像输入和评测环境均有改动。

```text
训练
相邻 RGB → z_t, z_{t+1}       z_t + 示教动作 a_t → 预测 z_{t+1}
        ↓ 实际变化                        ↓ 预测损失
    z_{t+1} − z_t  ← 对齐 →  当前 z_t 与语言给出的变化 m̂_t
                                       ↓
                          航点监督 + STOP + 逆动力学

部署（4 Hz）
当前前视 RGB + 当前指令 → z_t, m̂_t
             z_t, m̂_t, 上一条已发动作 → 相对目标 [前,右] 米、STOP
                                  ↓
  可选的二维航点跟踪 → 基础命令 → 冻结避障网络 ← 前右后左四幅 8×8 ToF
                                  ↓
                       [前移,右移,顺时针旋转] → Crazyflow
```

新上层每次只编码一张图。它不读取起点图、累计偏航、历史图像、全局坐标、ToF 或地图。动作条件预测器与逆动力学头在训练时塑造状态表示。在线直接使用语言预测的状态变化出航点，无潜空间搜索。四向 ToF 网络只看当前距离、相对点、基础命令和上一条已发动作。首步的上一动作取物理零。没有在线目标图或示教终点。

**纯单帧模式**每次直接执行新航点。**二维跟踪模式**只在跟踪器保存一个相对点，按仿真实际执行的上一步机体位移与转角换坐标，沿用旧策略的 0.92 传播值与 0.08 当前预测值。两数递推包含更早观测的衰减影响，依赖无噪仿真里程计。这个点不会回传给上层。两种模式均沿用两次连续停车确认，单次触发条件为点距离 ≤ 0.65 m 或 STOP 概率 ≥ 0.5。

## 学到的转移如何约束动作和航点

- 全量示教按场景隔离。618 个训练场景、2,460 条示教产生 90,507 个连续四帧窗口。每窗有三个有效动作，最后一帧不需要动作。目标观察取窗口首帧后第 5 步，遇结尾截断。32 个验证场景的 140 条示教用于选模。45 个测试场景只用于闭环比较。
- 视觉用冻结的 SigLIP 图像塔，保留 4×4 局部特征与全局特征。复用[互联网预训练](full.md)的空间适配器与投影，将每帧压到 256 维。文本用冻结的 Wan UMT5，经训练侧既有投影变为 768 维。训练在官方 `goto` 和 `diverse` 两种表述间等概率抽样，验证固定用后者。基准评测编码前去除固定的 `visible in your initial view` 短语，服务仍按原文查表。测试标签未参与训练。
- 用上游 `TangentBundleMorphism` 将当前状态和文本变成预期状态变化。把操作任务的七个词轴换成两个有效导航分量，分别为接近目标和显式左右方向，余下分量置零。语言只有经过这个变化向量才能到达航点头。语义切向分支停止对输入状态的梯度，航点监督可更新共享视觉状态。
- 正向分支学 `F(z_t, a_t) → z_{t+1}`。局部切向量用真实差分，保留梯度。目标切向量用 `(sg(z_goal) − z_t) / 5`。反向分支从下一状态恢复上一步动作的机体系逆变换。语言切向分支用冻结目标的差分对齐，再通过共享动作头恢复标准化的真实动作。训练同时约束动作与表示，避免用图文相似度替代运动方向。
- 基础损失为 `forward + SADL/SIGReg + local + 0.6 goal + 0.4 reverse + tangent + coupling + 4 waypoint + STOP`。切向混合损失沿用上游余弦、L1、范数、CKA、配对差的权重 1、2、1、0.6、0.5。航点回归目标为最终示教机体位置在当前机体系的直线位移，不要求拟合避障绕行。STOP 标签取距离 ≤ 0.75 m，正式成功由基准按语义判定。
- 增量版预测 `z_t + 0.2 F(z_t, a_t)`，另加权重 2 的相邻航点一致性损失。用真实训练动作将预测点转换到下一帧坐标，对齐该帧独立预测，采用 Smooth L1，β 为 0.1 m。两项联合改动只增加训练约束。监督对照保留相同预训练、网络、数据、随机初始化和前向计算，仅让 `4 waypoint + STOP` 反传。
- 每个种子 6 轮，批量 128，4,248 次 AdamW 更新。从验证集中选取 `0.5 全帧误差 + 0.3 首帧误差 + 0.2 近目标误差` 最低的一轮。单步诊断对 5,474 对互不重复的相邻帧分别前向推理，对比真实动作、循环错配动作、训练均值动作和直接复制状态。不能只比较不同模型的绝对潜变量误差，因为各自表示的尺度可能不同。

## 复现

按[环境](runtime.md)、[特征和视频预训练](full.md)、[基准缓存](full_evaluation.md)、[原航点对照](waypoint.md)准备数据。依赖固定在 [versions.lock.json](../versions.lock.json)，PyTorch 镜像还需能导入 `timm` 和上游 `models`。以下命令在项目根目录运行，数据盘挂在 `/nav`，代码位于 `/nav/src`。可用 `NAV_ROOT` 改挂载根。通过外层 Docker 选择一张 GPU。可在两个容器设置相同的 `TRANSITION_OUT` 指向新的实验目录，默认 `/nav/runs/vla`。

在 PyTorch 容器执行。ToF 选模后固定，详见[避障训练](tof_foundation.md)。仅复用当前权重时可跳过已完成的训练和缓存。

```bash
bash scripts/transition.sh cache
bash scripts/transition.sh tof
for model in transition control residual; do
    bash scripts/transition.sh train "$model"
done
for model in transition residual; do
    bash scripts/transition.sh probe "$model"
done
```

`train` 后可再传种子 0、1 或 2，分别调度。在两个容器设相同的 `trial` 和 `PORT`。推理服务占用连续三个本机端口。每次换组先关闭已有服务，或使用另一段端口。

| trial | 上层 | ToF | 低层传播相对点 |
|---|---|---|---|
| legacy | 旧起点记忆 | 新 | 是 |
| original | 状态转移 | 旧 | 否 |
| transition | 状态转移 | 新 | 否 |
| control | 监督对照 | 新 | 否 |
| residual | 增量与一致性 | 新 | 否 |
| tracked | 状态转移 | 新 | 是 |
| matched | 监督对照 | 新 | 是 |
| combined | 增量与一致性 | 新 | 是 |

```bash
# PyTorch
export PORT=19740
trial=combined
bash scripts/transition.sh serve "$trial"
```

```bash
# 仿真容器
export PORT=19740
trial=combined
bash scripts/transition.sh eval "$trial"
bash scripts/transition.sh merge "$trial"
```

`eval` 后可再传 0 至 7 的分片号以并行回放。八片齐全后再运行 `merge`，它会复核权重哈希并重算合法决策点上的成功机会。所有组完成后在仿真容器执行 `bash scripts/transition.sh summary`，同时读取旧 `runs/waypoint/eval` 中的纯网络基线。可用 `REPORTS` 设输出目录。汇总检查每个种子、任务、起始航点、模型与控制器哈希、验证选模记录、训练损失和停车审计，并按场景配对估计区间。
