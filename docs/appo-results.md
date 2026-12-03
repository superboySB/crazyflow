# 历史 APPO 训练与评测记录（2026-12-03）

本页保留首次 APPO 检查点的历史结果；2026-12-04 的完整重训、KL/LR 缺陷修复及是否替换部署模型，见[最新复验记录](verification-20261204.md)。下文的 source-v1/v2、模型哈希和地图组均指这次历史试验。

最终交付为 GPU4 独立训练的 **APPO λ=1、K1、iteration 3250**。采样线程与 learner 共享同一张 GPU；GPU7 只承担独立候选试验。原生动力学、MDP、奖励、domain randomization 与辨识流程保留，核查见[逐文件审计](../assets/trained_policies/appo/evidence/invariants-audit.json)。[实现与 UniLab 来源](appo.md)、[模型与完整哈希](../assets/trained_policies/appo/source.json)随仓库提供。

三份模型本次均重新运行冻结 Isaac 任务，8 个 seed × 32 个环境，每个环境仅贡献首个完整回合；相同镜像、配置、初始场景与随机化，各用自身归一化和确定性动作均值：

| 策略 | 成功 | 成功率 | 碰撞 |
| --- | ---: | ---: | ---: |
| 官方 CrazyRL baseline | 250/256 | 97.66% | 6 |
| 原 Crazyflow 同步 PPO | 243/256 | 94.92% | 13 |
| 本分支 APPO | 247/256 | 96.48% | 9 |

三者均无数值异常或超时。APPO 在这次配对评测中比原 PPO 多成功 4 回合，比官方 baseline 少 3 回合。[原始回合](../assets/trained_policies/appo/evidence/isaac-episodes.csv)、[汇总](../assets/trained_policies/appo/evidence/isaac-comparison.json)与[审计](../assets/trained_policies/appo/evidence/isaac-audit.json)可逐项核对。平均回合时长分别为 9.380、7.319、7.199 秒；按回合时长加权的实际速度分别为 0.789、1.024、1.040 m/s，失败回合也计入。

42–46 是既有地图，seed42 用于开发选型；14201–14203 为保留地图组，官方/PPO/APPO 分别 **95/96、91/96、94/96**。八张地图不能整体称为独立留出集，256 个回合也不是 256 张独立地图；这里只测试了一个 APPO 训练 seed。[分组数据](../assets/trained_policies/appo/evidence/isaac-groups.json)保留这些边界。

训练从随机初始化开始，2048 环境 × 120 步，16 minibatches × 5 epochs。source-v1 完成 0→3000，历史 source-v2 在同一卡从完整 checkpoint 恢复并真实训练 3000→3250；不是只用旧模型验证新入口。两段日志计时合计 **2552.64 秒（42.54 分钟）**，初次启动至最终退出 **2849.57 秒（47.49 分钟）**。原 PPO 发布检查点为 12750 轮、日志 10812.00 秒（3.00 小时）。这些是实际发布检查点的时间，尚不能证明两个算法达到相同 Isaac 质量所需的最短时间比。

APPO 已接受新轨迹 798,720,000 样本；一次拒绝也消耗了采样，因此实际为 **798,965,760 样本 / 每环境 390,120 策略步**。TensorBoard 横轴含这次采样，不乘环境数，重放不增加步数。计数截至最终已提交 sampler cut，不含退出时未消费的队列与在途后缀。附带完整 v1 精确修复事件与 v2 原生事件，原日志未改。[横轴来源](../assets/trained_policies/appo/tensorboard/axis.json)及[查看方法](tensorboard.md)说明换算。

历史 source-v2 最后 100 轮的平均 rollout 为 **0.760 秒**，learner 为 **0.133 秒**，实际周期为 **0.760 秒**。同卡两段重叠，不能相加；这些是端到端等待计时，不是隔离 GPU kernel 的独占时间。[两组完整记录](../assets/trained_policies/appo/evidence/completed-controls-summary.json)保留 λ=0.95 对照。完整 v1 训练池窗口首次达到 90% 时，PPO/λ1/λ0.95 为 1575.27/899.08/743.45 秒；它们是训练池指标，不是 Isaac 分数。

![训练池成功率与真实累计采样](../assets/trained_policies/appo/evidence/training-success-vs-collected-steps.png)

K2 在单 GPU7 实际执行 132 次更新，包含 491520 样本的 learner batch。观测 GPU resident 显存 17057 MiB，超过现有 9728 MiB 启动保护条件，因此正常停止、保存并保留 K1 为默认。没有用这个短试验推断 K2 的最终学习效果。[决策与退出记录](../assets/trained_policies/appo/evidence/replay2-decision.json)保留实际证据。

同一份最终权重已通过真实 **Isaac GUI 60 步**和 **MuJoCo GUI 60 帧、13 项控制检查**，均正常退出；[GUI 记录](../assets/trained_policies/appo/evidence/gui-summary.json)与[Isaac 截图](../assets/trained_policies/appo/evidence/isaac-gui.png)、[MuJoCo 截图](../assets/trained_policies/appo/evidence/native-gui-window.png)随模型保存。MuJoCo self-test 刻意推进终止计数验证 autoreset，画面中的诊断 timeout 不属于上表评测。

直接运行 `./crazyrl play --device gpu` 加载默认 APPO；`./crazyrl sim2sim play --policy appo --gui --num-envs 8` 打开 Isaac。两个冻结 baseline 的权重、来源与原 TensorBoard 字节保持不变；APPO 模型、曲线、调用记录和评测证据位于独立的 `assets/trained_policies/appo/`。
