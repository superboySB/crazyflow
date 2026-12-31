# 哪些分支可以直接比较团队学习？

本次查看了 origin 的 18 个分支。纳入条件是分支里已经有一项任务，至少两架独立决策的飞机共同影响同一个团队结果。把很多单机环境编成一批、让一架飞机跟随一个按脚本移动的目标，都只训练一个决策主体。

| 分支与报告 | 协作关系 | 本次学习的决策 | 主要评测 |
|---|---|---|---|
| [dani-pursuit](https://github.com/superboySB/crazyflow/blob/dani-pursuit/docs/marl.md) | 三机围捕同一个会反应的目标 | 每架追击机输出控制参考，跨机、跨时间传递团队梯度 | 全程无违规捕获率，另列普通捕获率 |
| [dani-hcsp](https://github.com/superboySB/crazyflow/blob/dani-hcsp/docs/comparison.md) | 三对三排球，蓝队一传、二传、扣球，橙队固定 | 蓝队三名队员各自的击球决策 | 团队分与真实仿真胜率，另测阵风和站位变化 |
| [swarm-diagonal-swap](README.md) | 四机同时换到对角位置 | 四机共享局部速度策略，替代原例中的集中规划 | 在规定时间内全部到达且无违规 |

其余 15 个分支保留原样。

- `main` 和 `research` 提供多机仿真、相互作用或演示能力。支持同时放置多架飞机，并不自动定义团队的训练目标和评判规则。
- `dani-juggle` 是一机颠球，`dani_aerial_cinematography` 由摄影机决策，拍摄目标按已有运动规则运行。
- `dani`、`dani-appo`、`dani-crazyrl`、`dani-jepa`、`dani-rgb-yopo`、`dani-yopo`、`dani-zuanfeng`、`aer-jepa`、`aer-pear`、`scale-nav`、`vs-ndm-gym` 的现有主任务没有多个策略执行者协作得分的规则。并行采样量和团队规模分别统计。

## 更新的对照实验

新实验直接比较原生 MAPPO、Crazyflow 物理反传、在线 SuperMimic 和 MA-BPTT，另列同一冻结模型上改变反传方式的对照。三个任务都报告了训练预算和额外采样或建模的开销。控制周期、样本量、策略和成功标准不同，各任务应分别解读。

- [三机追逃的长训练和回放](https://github.com/superboySB/crazyflow/blob/dani-pursuit/docs/extended.md)
- [三对三排球的长训练和回放](https://github.com/superboySB/crazyflow/blob/dani-hcsp/docs/bptt.md)
- [四机换位的长训练和回放](../super/README.md)

## 早期实验中的采样环境消融

[MA-BPTT](https://mabptt.github.io/) 先学习单个智能体的转移，再组合成可以对整个团队求导的模型。本次把这个想法移植到以上任务，保持各分支的 Crazyflow 底层。论文中的大规模人形机器人实验涉及不同的团队规模、碰撞和任务，下面的比较只回答这些无人机任务上的问题。

| 方法 | 策略训练在哪里采样 | 如何更新策略 |
|---|---|---|
| MAPPO | Crazyflow | 集中式价值网络估计优势，用裁剪的 PPO 目标更新 |
| MA-BPTT | 冻结的可微团队模型 | 对团队回报反向传播，包含队员之间的影响 |
| MAPPO-WM | 与 MA-BPTT 相同的冻结模型 | 沿用 MAPPO 的更新法 |

每个分支内用五组配对训练种子，按验证集选权重，再在独立测试场景中用 Crazyflow 复飞。主比较分别列出策略步数、模型数据成本和耗时。各分支的计时设备、控制周期、世界模型及成功条件不同。比较时只在同一任务内做差，不合并三项任务算总分。训练种子很少，共用同一个世界模型的几次训练也无法估计更换模型数据的影响。
