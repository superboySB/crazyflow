# 异步 PPO：实现与来源

本分支用 JAX APPO 训练同一个 ToF 避障任务。采样器持有策略副本，独立推进 Crazyflow；learner 接收轨迹并更新策略。APPO 的变化在采样与优化调度、策略滞后修正，不改变无人机模型或任务定义。本分支不提供同步 PPO 训练模式；已有 PPO 模型作为冻结 baseline 保留。

2026-12-04 的[完整复验](verification-20261204.md)修复了实际 KL/LR 缺陷，并在 GPU4–7 分别完成四组单卡 3250 轮，含真实终止/恢复。新候选与现有 APPO 在新保留集均为 246/256，未满足替换条件，继续发布原模型；实现修复与模型训练来源分别记录。

调研输入为本机 Downloads 中的《UniLab 强化学习框架源码调研》PDF 与 DOCX，两份均已全文读取，并逐项核对其引用的 **Motphys/UniLab `1e152dc6452af90b483265b833beef3b90c79adb`** 源码。文档 SHA256、固定源码链接和核查范围在 [unilab-provenance.json](unilab-provenance.json)。这里记录实现协议与出处；训练加速幅度、最终成功率和 Isaac 评测必须以实际运行产物为准，不能由调研结论推定。

## 采样器和 learner

UniLab APPO 启动一个 collector 子进程和一个 learner。Collector 在每段 rollout 开始时拉取 actor/critic 权重，在本地采样动作，保存行为策略的动作 logprob。4 槽共享 ring 把轨迹送给 learner；learner 的 staging pool 默认最多保留 3 段，把它们沿环境轴合并后训练。因此近期轨迹可能重复训练，collector 与 learner 可同时执行。来源：[runner.py:233–392](https://github.com/Motphys/UniLab/blob/1e152dc6452af90b483265b833beef3b90c79adb/src/unilab/rl/algos/appo/runner.py#L233-L392)、[worker.py:235–334](https://github.com/Motphys/UniLab/blob/1e152dc6452af90b483265b833beef3b90c79adb/src/unilab/rl/algos/appo/worker.py#L235-L334)、[staging.py](https://github.com/Motphys/UniLab/blob/1e152dc6452af90b483265b833beef3b90c79adb/src/unilab/rl/algos/appo/staging.py)。

本地每次试验**只用一张 GPU**：同一进程的一个采样线程和一个 learner 共享该 GPU，依靠 JAX 异步提交尝试重叠工作。tencent-231 的 GPU4 和 GPU7 分别运行独立候选配置，各自完成采样与学习，不跨卡传递轨迹或参数。使用有所有权的有界队列，初始容量为 1；队列满时采样端背压，避免无限积累旧轨迹。策略参数以不可变快照在 rollout 边界更新，正在采集的 rollout 不更换网络参数；共享参数不使用 donation。每个 packet 记录实际行为策略版本，learner 检查版本差并拒绝超过配置上限的旧数据。版本差只表示更新次数；还必须检查动作概率比率、KL 和 clipping，不能单靠小版本差推断数据接近 on-policy。

本地 staging 默认 `appo_replay_segments=1`，也可显式选择 `2`：保留最近两段仍满足版本上限的完整轨迹，沿环境轴合并；每条轨迹保留自身行为版本、logprob 和实际归一化输入。过旧或未来版本整段剔除，重复优化不重复更新 moments，也不增加采样横轴。该选项仍在同一张 GPU 内工作，会增大学习 batch 与内存需求。恢复训练时 staging 清空，属于从已消费 checkpoint 边界续训。

这是对 UniLab 架构的 JAX 实现，不是导入 UniLab 或 RSL-RL 训练器。线程数和队列容量是工程选择；同卡 GPU 调度能否有效重叠、是否提高端到端吞吐，必须实测，不能视为已经取得某个加速倍数。

本文采样数均截至最后已接受轨迹对应的 sampler cut，包含此前拒绝的轨迹；退出时未消费的队列与在途后缀不计入该计数或 TensorBoard 横轴，其计算开销仍计入运行耗时。

## 历史单 GPU 试验（2026-12-03）

Source-v1 的两条 K1 试验分别在 GPU4（λ=1）和 GPU7（λ=.95）完成 3000 次更新。随后两者各自在同一卡上，用实际源码 SHA256 `0b32961b09eb83ec3d7387e73e6d4bab90a6571ab0ce593e1b2eef1cffcb88d9` 的 source-v2 恢复至 3250 次更新并正常退出；该版本已实际通过 GPU 续训验证。记录见 [completed-controls-summary.json](../assets/trained_policies/appo/evidence/completed-controls-summary.json)。

当前冻结 [APPO 模型](../assets/trained_policies/appo/README.md)来自 GPU4 λ=1/K1，第 3250 次更新；PT SHA256 为 `0b7cd5b358aef3d914a5bd3dced27654d81a52127863d409ef410c1a4f007e82`。已接受新轨迹为 **798,720,000 条 / 390,000 步每环境**；包含一次拒绝的实际采样为 **798,965,760 条 / 390,120 步每环境**。两段训练日志计时合计 **2552.64 秒（42.54 分钟）**；初次容器启动到最终退出为 **2849.57 秒（47.49 分钟）**，包含初始化、续训启动与调度间隙。续训段耗时只是其中一部分。模型冻结依据见 [candidate-selection.json](../assets/trained_policies/appo/evidence/candidate-selection.json)。

完整 v1 训练池曲线以连续 20 次已接受更新、按完成回合数加权的成功率计算 milestones：

| 训练 | 首达 90% 的更新 | 已采样策略步/环境 | 日志耗时 |
| --- | ---: | ---: | ---: |
| 历史 Crazyflow PPO | 1839 | 220,680 | 1575.27 秒 |
| APPO v1 λ=1/K1 | 1116 | 134,040 | 899.08 秒 |
| APPO v1 λ=.95/K1 | 899 | 107,880 | 743.45 秒 |

[完整图表](../assets/trained_policies/appo/evidence/training-success-vs-collected-steps.png)、[milestones](../assets/trained_policies/appo/evidence/v1-training-milestones.csv)和[分析来源](../assets/trained_policies/appo/evidence/v1-training-analysis-provenance.json)保存实际采样轴和窗口定义。这些数值来自训练地图池；Isaac 使用下述独立三策略评测。

K2 在单张 GPU7 实际完成 132 次更新，完整 learner batch 达到 491,520 样本。NVML 观测 GPU resident 显存 **17,057 MiB**，超过预定 **9,728 MiB（9.5 GiB）** 显存条件，随后正常 SIGTERM 保存并停止，默认保留 K1。Resident 观测与 compute guard 的测量口径见 [replay2-decision.json](../assets/trained_policies/appo/evidence/replay2-decision.json)；该短试验用于显存决策，不提供 K2 最终学习效果的判断。

## V-trace 与 IMPACT surrogate

同一动作涉及行为策略 `mu`、本轮固定的目标 actor `pi_target`、随 minibatch 更新的 actor `pi_current`。行为 logprob 必须来自采样时的实际原始 Gaussian 动作；环境只执行一次 `tanh`。不能拿已 squash 的动作重新计算 Gaussian logprob。

UniLab 用当前 learner critic 计算 `V`，用目标 actor 重算历史动作 logprob，计算：

```text
rho = exp(logp_target - logp_behavior)
rho_bar = min(rho, vtrace_clip_rho)
c = min(rho, vtrace_clip_c)
delta[t] = rho_bar[t] * (reward[t] + gamma * next_value[t] - V[t])
correction[t] = delta[t] + gamma * continuation[t] * c[t] * correction[t+1]
vtrace[t] = V[t] + correction[t]
advantage[t] = rho_bar[t] * (reward[t] + gamma * next_vtrace[t] - V[t])
```

真正终止时不 bootstrap；回合边界切断后续轨迹传播。超时作为 truncation 保留它应有的 value 补偿，不能把 autoreset 后的新回合观测误当 terminal next observation。Rollout 最后一个非终止状态必须使用实际后继 critic 输入 bootstrap，不能用零数组、旧观测或另一段轨迹的首状态。

UniLab 默认 `vtrace_clip_rho=1`、`vtrace_clip_c=1`，优势包含裁剪后的 `rho`。其配置虽有 `lam=0.95`，该版本的 V-trace 函数**没有使用 lambda**，反向递推只含 `gamma` 和 `c`。本分支的 APPO 参数不能把这一遗留字段误称为已生效的 GAE。来源：[learner.py:83–140](https://github.com/Motphys/UniLab/blob/1e152dc6452af90b483265b833beef3b90c79adb/src/unilab/rl/algos/appo/learner.py#L83-L140)、[process_batch](https://github.com/Motphys/UniLab/blob/1e152dc6452af90b483265b833beef3b90c79adb/src/unilab/rl/algos/appo/learner.py#L365-L458)。

UniLab 的 PPO clipping 作用于下列完整修正比率：

```text
ratio = stop_gradient(min(exp(logp_behavior - logp_target), 1))
        * exp(logp_current - logp_behavior)
      = pi_current / max(mu, pi_target)
loss_policy = -mean(min(ratio * advantage,
                        clip(ratio, 1-epsilon, 1+epsilon) * advantage))
```

也可写成 `(pi_current/pi_target) * min(pi_target/mu, 1)`；两者代数等价。它不同于直接对 `pi_current/mu` 套普通 PPO clipping。默认 `epsilon=0.2`；V-trace 的两个裁剪、反向 IS 裁剪和 PPO clip 是不同计算。

目标 actor 在一个 learner batch 内固定；UniLab 默认每轮完成所有 minibatch 后硬复制当前 actor，即 `tau=1`、`target_update_freq=1`。本实现固定采用这一更新频率：每个 batch 的 target 就是开始时 learner 的不可变参数，在整个 batch 内保持；checkpoint 边界无需额外保存一份独立 target。慢 target 更新不是当前实现选项。来源：[surrogate 与 target 更新](https://github.com/Motphys/UniLab/blob/1e152dc6452af90b483265b833beef3b90c79adb/src/unilab/rl/algos/appo/learner.py#L283-L329)、[更新边界](https://github.com/Motphys/UniLab/blob/1e152dc6452af90b483265b833beef3b90c79adb/src/unilab/rl/algos/appo/learner.py#L570-L572)。理论来源：[IMPALA / V-trace](https://proceedings.mlr.press/v80/espeholt18a.html)、[IMPACT](https://arxiv.org/abs/1912.00167)。

## KL 发布预算与重试

每个 batch 开始时冻结 target actor。更新前的 minibatch KL 用于学习率调节与停止后续 Adam 步；触发停止时，已计算的学习率下降仍保留。首次尚未更新的 minibatch 和数值接近零的 KL 不触发升速。完成更新后，再用整个 batch 的真实 actor forward 检查 target→candidate 的平均 Gaussian KL；只有不超过 `appo_max_update_kl`（默认 0.1）且推理有限的候选才允许发布。

若最终 KL 超限，参数、Adam、PRNG、归一化和已提交学习率全部回滚，记录 `appo_dropped_update_kl`。Runtime 仅为后续尝试保留独立的学习率与增长上限，每次 KL 拒绝继续降速，直到下一次接受后才提交。普通 stale、logprob 或非有限拒绝不触发此降速；达到学习率下限仍反复失败时，既有连续拒绝上限会显式报错。终止发生在重试期间时，临时控制状态随未消费后缀丢弃，checkpoint 仍保存最后接受的 learner/sampler 边界。

该保护源于完整 3250 轮试验中发现的实际缺陷：旧实现只检查更新前 KL，并在停止时丢失降速，导致某次单步大幅更新后继续升速。原代码上的两个回归检查分别复现了“最终 KL 超限仍接受”和“停止后降速丢失”；失败试验保留在验证记录中，不能用另一随机种子的成功掩盖。

## 归一化、发布与保存

当前 ToF 的在线观测归一化属于实际策略的一部分。本实现由采样器按时间顺序更新自身 actor/critic moments，每条 transition 保存**行为策略真正使用过的归一化输入**及所需后继 critic 输入；learner 不对这些输入再次归一化，不因重放同一 packet 重复累计 moments。learner 采纳 packet 末尾的 moments 供部署导出。参数版本、行为 logprob、输入与 moments 的关联必须保留。

这保留本地训练原有在线语义。UniLab 的另一种选择是 learner 对 raw batch 集中更新 normalization，再同步给 target 和 collector；其基础配置实际关闭了观测归一化。不能将两种方法混用，或把别的 baseline 的 mean/variance 换给 APPO 模型。来源：[UniLab normalization 与目标 logprob](https://github.com/Motphys/UniLab/blob/1e152dc6452af90b483265b833beef3b90c79adb/src/unilab/rl/algos/appo/learner.py#L371-L417)、[基础配置](https://github.com/Motphys/UniLab/blob/1e152dc6452af90b483265b833beef3b90c79adb/src/unilab/conf/appo/config.yaml)。

本实现保存 actor、critic、优化器、自适应学习率、PRNG、版本/计数、moments、已消费 sampler 状态、环境配置及物理参数来源。Target 按上述 batch 边界从 learner 参数取得。部署 NPZ/PT 使用同一 actor 和自身 moments，并通过 JAX/Torch 配对导出校验。恢复保留 checkpoint 中已消费的 sampler 状态，清空在途 queue 和 staging；后续线程调度与参数发布时间仍可不同，因此不声明异步执行逐位恢复。

UniLab 该版本仅保存 actor、critic、optimizer；恢复后把 target 重置为恢复 actor，未保存 collector 环境、ring、target 更新计数与所有 RNG。因此其 checkpoint 是模型/优化器续训方案，不能作为本项目精确恢复的证据。来源：[checkpoint 内容](https://github.com/Motphys/UniLab/blob/1e152dc6452af90b483265b833beef3b90c79adb/src/unilab/rl/algos/appo/learner.py#L356-L363)、[resume](https://github.com/Motphys/UniLab/blob/1e152dc6452af90b483265b833beef3b90c79adb/src/unilab/rl/algos/appo/runner.py#L207-L215)。

## 没有照搬的实现细节

| UniLab 固定版本中的细节 | 本分支的处理 |
| --- | --- |
| worker 完成 rollout 后未写 ring 的 `last_obs/last_critic` 就发布 | 显式保存真实后继 critic 输入；验证非终止末步 bootstrap |
| ring 按容量覆盖，读写指针有锁，但没有 slot 读写所有权 | 有界队列转交完整不可变 packet；不覆盖 learner 正在读取的数据 |
| parent weight writer 有锁，collector attach 未传共享锁 | 不可变网络/归一化快照整体发布；不逐 leaf 并发覆盖模型 |
| 版本仅用于拉取最新权重，rollout 未记录行为版本 | packet 保存实际版本；显式上限、拒绝计数和 lag 指标 |
| CUDA learner 的 V-trace 反向扫描复制到 CPU | 使用 JAX scan 在 learner 设备计算 |
| normalization 可在重复 staging batch 上更新 | 在线 moments 由采样端对新观测只更新一次 |
| 模型/优化器 checkpoint 被用于恢复，target 重建 | 明确保存状态与采样重置边界，不声明未经验证的精确恢复 |

首行是源码中可直接核对的字段漏写；ring/weight 两项是根据缺少共同读写所有权推导出的并发风险，未在 UniLab 上执行竞态复现实验。来源：[ring 字段与指针](https://github.com/Motphys/UniLab/blob/1e152dc6452af90b483265b833beef3b90c79adb/src/unilab/rl/runtime/ipc/tensor_rollout_ring_buffer.py)、[worker attach 与发布](https://github.com/Motphys/UniLab/blob/1e152dc6452af90b483265b833beef3b90c79adb/src/unilab/rl/algos/appo/worker.py)、[weight sync](https://github.com/Motphys/UniLab/blob/1e152dc6452af90b483265b833beef3b90c79adb/src/unilab/rl/runtime/ipc/weight_sync.py)。

## 无人机与 MDP 保持项

当前任务采用 **15 Hz 决策 / 150 Hz 物理、10 帧历史、4 个物理步动作延迟**。Actor 344 维、critic 434 维，四维原始 Gaussian action 与单次 `tanh` 的位置保持。物理选择为原生 `cf21B_500`、first-principles RPM 动态、RK4、原生控制器；不能为了吞吐改成位置积分、直接 wrench、理想姿态或省略电机动态。

28 张固定混合密度地图、`navigation / esdf_speed_v1` 奖励、噪声、风、推力效率衰减、控制器质量估计扰动、reset/成功/失败/超时和无课程设置继续按当前环境配置执行。详细数值以 [任务设计](task-design.md) 和运行时保存的 environment 为准。`research:usage.md` 的通用 Gym 示例使用 50/500 Hz，并不是改动此 ToF 任务时序的依据。

Research 的基础设计继续保留：JAX 函数式仿真，`xyzw` 四元数、ENU/FLU 约定与外力/角速度坐标；实际电机/转子状态、参数加载与饱和；逐 world 的 domain randomization。Reset 随机化应基于 `default_data` 并服从 mask，避免连续 reset 累乘漂移；随机质量保持为正，惯量保持对称正定及物理一致，`J_inv` 同步更新。不得把本任务的控制器估计质量扰动称为真实机体质量随机化。

[参数辨识教程](identification.md)、原生物理表加载和独立验证流程继续适用。APPO 不会自动辨识或修改无人机物理参数；默认仍加载官方参数，只有显式 `model_params_path` 才使用已辨识物理表。实测、继承值与合成验证必须分开记录，简化闭环辨识结果不能直接当作第一性原理 RPM 参数表。

## 日志与统一评测

新日志横轴是**每环境累计采样策略步**，由当前 packet 的 `collected_batches×num_steps` 计算，不再乘 `num_envs`；此前被拒绝的轨迹计入采样，重复 learner 更新不新增交互。默认 3250 轮对应 798,720,000 条已接受新轨迹 / 390,000 策略步每环境；`max_transitions=3133440000` 保留可延长至历史 12,750 轮的名义已接受样本上限，实际采样数另计。总 transitions、采样/训练吞吐和真实 wall time 另记。历史 Crazyflow baseline 原始 TensorBoard 的 Step 是总交互样本，换算需要除以其 2048 个环境；早期 APPO v1 的横轴则按已接受轮数计算，存在拒绝时应按同次运行 JSONL 精确修复副本。附带 [APPO TensorBoard](../assets/trained_policies/appo/tensorboard/)已组合修复后的完整 v1 与 v2 原生事件，终点 390,120。命令与校验边界见 [TensorBoard](tensorboard.md)。

调试需要同时记录 rollout、learner、queue 等待/复制/权重发布耗时，采样器/learner版本差，V-trace rho 分位与裁剪占比，当前/目标/行为策略 KL，PPO clip、梯度、value/entropy/std、拒绝旧 packet 数及采样和训练样本数。两段重叠耗时不能直接相加为每轮 wall time；只看 learner wait 也不能证明整个训练加速。

历史三策略比较采用本地冻结 Isaac 任务，配对相同初始场景、种子与评测参数，各用自身归一化；2026-12-04 的四策略新保留集结果见[最新报告](verification-20261204.md)。三个部署模型的来源为：

| 策略 | 冻结来源 |
| --- | --- |
| CrazyRL 官方 baseline | `assets/trained_policies/baseline/model_36825.pt`；来源快照 `9333442c18fa15799adac7e02988a978aeaf97b9`，见该目录 README |
| 本地 Crazyflow 同步 PPO baseline | `assets/trained_policies/crazyflow/policy.pt`；native RPM/RK4、seed42、第12750轮，见该目录 `source.json` |
| 本分支 APPO | `assets/trained_policies/appo/policy.npz` / `policy.pt`；GPU4 λ=1/K1、第3250轮，见该目录 README 与冻结证据 |

Isaac 保留冻结任务的地图、奖励和动力学。种子 42 用于开发候选选择；42–46 属于既有图，14201–14203 作为新留出组单列。历史 baseline 成绩与本次三模型结果分别记录；单个训练 seed 的试验不能推断跨训练 seed 的优势。加速比较需区分相同交互预算、相同 wall time 和达到相同评测水平的耗时。
