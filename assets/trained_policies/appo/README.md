# 单 GPU APPO 策略

2026-12-04 从配置、可选辨识、四组独立单卡完整训练、导出推理到 Isaac 配对评测重新验证后，**继续保留本目录原权重与 TensorBoard**。修复后的唯一候选与现有 APPO 在八张新保留地图均为 **246/256 成功、10 次碰撞**；冻结 Crazyflow PPO 为 244/256，官方 CrazyRL 为 254/256，均无数值异常或超时。候选逐图 2 胜、3 负、3 平，单侧 p=0.8125，未满足替换条件。

当前训练代码已修复最终 KL 超限仍发布与停止后学习率未降的问题，源码 SHA256 为 `602657b6623bc732699c45d0d928b09f611eaf8bc8351eba8f683b57704b68bf`，四组均完整完成 3250 次接受更新，含第 251 轮真实 SIGTERM/恢复。此代码验证来源与下文模型的历史训练来源分别保存；没有把旧模型改标为新训练。当前模型的新 Isaac GUI 60 次前向、同 Dec4 MuJoCo 60 帧/13 项控制检查均通过。完整过程见[最新验证报告](../../../docs/verification-20261204.md)与[四策略原始报告](evidence/evaluation-20261204-report.json)。

本模型从随机初始化训练同一个 ToF 避障任务；采样线程与 learner 在 **同一张 tencent-231 GPU4** 上运行。采用 V-trace λ=1、IMPACT surrogate、有界队列和不可变参数快照，默认保留一段轨迹。没有使用官方 baseline 或历史 PPO 权重初始化。

`policy.npz` 与 `policy.pt` 来自同次 iteration **3250** 导出，共享同一 actor 及其在线归一化；NPZ 保存 actor，PT 另含完整 critic 及其 privileged observation 归一化。真实采样为 **798,965,760 transitions / 390,120 策略步每环境**；其中一次拒绝计入采样，已接受新轨迹为 798,720,000 样本。重放不增加横轴。

训练分为 source-v1 的 0→3000 与 source-v2 的 3000→3250 两段，后一段使用当时的历史训练源码，SHA256 为 `0b32961b09eb83ec3d7387e73e6d4bab90a6571ab0ce593e1b2eef1cffcb88d9`。完整 learner/Adam、采样状态和物理表从已消费的 checkpoint 边界恢复；在途队列丢弃，不声明异步调度逐位恢复。

两段日志计时合计 **2552.64 秒（42.54 分钟）**；从初次容器启动到最终退出为 **2849.57 秒（47.49 分钟）**，包含初始化、续训启动和调度间隙。历史 PPO 的 10812.00 秒只提供日志计时；这些是所发布检查点的训练记录，不能直接当作两个算法达到相同 Isaac 质量的最短收敛时间。

动力学、MDP、15/150 Hz 时序与 domain randomization 保持不变；默认加载原生官方物理参数表，没有使用本次合成辨识检查的拟合结果。[一致性审计](evidence/invariants-audit.json)与[配对导出验证](evidence/model-validation.json)记录实际文件、归一化和源码哈希。

两个冻结参照分别是[官方 CrazyRL baseline](../baseline/README.md)与[历史本地 Crazyflow PPO](../crazyflow/README.md)。2026-12-03 的历史选型先用开发 seed42 冻结模型，再对三个模型重新评测 8 张共同地图、每图 32 个完整首回合。APPO **247/256（96.48%）**，历史 PPO **243/256（94.92%）**，官方 baseline **250/256（97.66%）**；三者均无数值异常或超时。APPO 在 14201–14203 三张保留地图为 **94/96**，PPO 为 91/96、官方为 95/96。42..46 是既有地图，seed42 参与选型，不能把全部八图称为独立留出集；只有一个训练 seed，不能推断跨训练 seed 优势。[完整三策略报告](evidence/isaac-comparison.json)、[配对审计](evidence/isaac-audit.json)与[完整回合数据](evidence/isaac-episodes.csv)。

同一模型通过真实 Isaac GUI 60 步与 MuJoCo GUI 60 帧自测，两者正常退出；MuJoCo 的 13 项控制检查通过。截图与[GUI 记录](evidence/gui-summary.json)随模型保留。MuJoCo self-test 刻意推进终止计数来检查 autoreset，画面中的诊断 timeout 不属于正式评测。

[TensorBoard](tensorboard/) 包含完整 v1 的精确纠正副本与 v2 原生事件，保留标量值和 wall time，统一使用每环境真实累计采样策略步。[axis.json](tensorboard/axis.json)保留换算与来源。原始 v1、历史 PPO 日志均未改动。训练池曲线不是 Isaac 分数。

两段重放的探索方案在单 GPU7 实际执行 132 次更新，观测显存约 17 GB，按预定显存条件停止，未采纳为默认；不据此推断其最终学习效果。[决策与退出证据](evidence/replay2-decision.json)。

历史逐 seed 原始文件可从 [lossless JSON](evidence/isaac-seed-evidence.json) 逐字节恢复；[训练源码](evidence/historical-training-sources.json)与[训练记录 ZIP](evidence/historical-training-records.zip)保留旧版本来源。本目录采样计数截至最后已接受轨迹的 sampler cut，包含此前拒绝，排除退出时未消费的队列和在途后缀；尾部计算仍计入运行耗时。
