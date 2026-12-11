# Crazyflie Racing：四种 JAX 训练方法

在 Crazyflow 的 Crazyflie 动力学上比较 PPO、真实物理 BPTT、SuperTrack 和 SuperMimic。依赖安装、训练、推理评测均在 Docker 内执行；宿主机使用已有的 Docker 和 NVIDIA 容器支持。

## 任务与配置

共享设置在 [common.toml](racing/configs/common.toml)，每个方法的小配置继承它。

| 项目 | 共同设置 |
|---|---|
| 飞行器 | `cf21B_500`，真实参数的 first-principles 动力学、电机 RPM 滞后、原生纯 P body-rate 控制器 |
| 轨迹 | [reference.npz](racing/data/reference.npz)，RATM ellipse 参考空间缩至 `0.25×`、时间拉长 `4×`，重建小飞机姿态/推力，全程 `69.36 s` |
| 频率 | 控制 `100 Hz`，物理 `500 Hz`，每控制步五个 symplectic Euler 子步 |
| 物理状态 | 17 维：`p[3], q_xyzw[4], v_world[3], w_body[3], rpm[4]` |
| Policy | 输入 77 维（自身 13 + 未来目标 60 + RPM 4），MLP `77→512→256→128→4`；四法初始权重和冻结输入统计相同 |
| 动作 | 4 维轨迹前馈残差，缩放 `[0.20 N, 6, 6, 3 rad/s]`；CTBR 命令 `[T,wx,wy,wz]` 限制为 `[0,0.8 N]` 与各轴 `±20 rad/s` |
| Warmup | 未训练 actor 生成同一份 `332×256=84,992` 个真实 transition；冻结共享输入统计，WM 方法在此前缀上训练模型，无 teacher 或外部预训练权重 |
| 训练预算 | seed `0`，256 环境，512 轮，每轮采集 16 步；每法合计 `2,182,144` 个真实 transition；可微展开 64 步 |
| 评测 | 同一组 64 个扰动初态及一条 nominal；确定性 actor 在真实物理中飞完整轨迹，无 reset 或训练时限 |

完整环境还保存参考帧、上一动作和 episode 步数。奖励、终止及 reset 见 [task.py](racing/task.py)，实际动力学接口见 [dynamics.py](racing/dynamics.py)。这里评测适配后的小飞机轨迹跟踪。

| 方法配置 | 训练方式 | Actor 学习率 |
|---|---|---|
| [ppo.toml](racing/configs/ppo.toml) | 真实采样 PPO + critic | 固定 `3e-4` |
| [bptt.toml](racing/configs/bptt.toml) | 对真实物理展开求梯度 | cosine `3e-4→3e-5` |
| [supertrack.toml](racing/configs/supertrack.toml) | 加速度世界模型 + 可微跟踪目标 | cosine `3e-4→3e-5` |
| [supermimic.toml](racing/configs/supermimic.toml) | 增量世界模型 + 想象奖励与 critic | cosine `3e-4→3e-5` |

四份配置仅在 `actor_lr_final` 上不同。学习率调度是预先声明的方法配置差异，因此这里比较各自声明的训练配方，不是优化器设置完全相同的单因素消融。四法部署时都只运行 actor。

运行前后会校验共享配置、动力学、轨迹、初始权重、warmup、输入统计和评测初态的 SHA256；汇总同时核对源码、五份 TOML 和实际评测的模型文件。

## Docker 与一键运行

在仓库根目录执行，顺序训练四法，再评测四个最终模型并汇总：

```bash
racing/run.sh build
racing/run.sh python -m racing.compare --root outputs/racing/reproduce
```

默认读取 `racing/configs/{ppo,bptt,supertrack,supermimic}.toml`，可用 `--config-dir` 指定其他配置目录。重新训练使用新的 `--root`；`--continue` 只复用已完成操作，不恢复中断的训练。每法只保存最终 `last.pkl`，不另跑中间 checkpoint 或基线评测。

## 单方法训练与已有模型评测

训练会创建或复用共享初始化；输出目录须尚不存在：

```bash
racing/run.sh python -m racing.train \
  --method bptt --config racing/configs/bptt.toml \
  --shared outputs/racing/reproduce/shared --output outputs/racing/bptt_only
```

下面评测一键运行保存的 BPTT。评测上面单独训练的模型时，将 checkpoint 改为 `outputs/racing/bptt_only/last.pkl`；评测输出也使用新目录：

```bash
racing/run.sh python -m racing.evaluate \
  --checkpoint outputs/racing/reproduce/bptt/last.pkl \
  --shared outputs/racing/reproduce/shared --output outputs/racing/bptt_eval
```

只读取已有结果、校验控制变量并更新摘要，不训练或重新评测：

```bash
RACING_GPU=none racing/run.sh python -m racing.summary --root outputs/racing/reproduce
```

## 模型与结果

全部运行产物保存在被 Git 忽略的 `outputs/racing/reproduce/`：

- `<method>/last.pkl`：最终模型及其 normalizer、优化器状态。
- `<method>/metadata.json`、`curve.json`：完整配置、哈希、样本/计算计数与训练记录。
- `<method>/evaluation/metrics.json`、`rollout.npz`：最终评测指标与轨迹。
- `summary.csv`、`summary.json`、`control_checks.json`：四法结果与共同条件校验；实际命令和日志也保存在该目录。

以下为本次从头重跑的单 seed 结果，对应最终 iteration 512 权重。硬件为 RTX 4070 Ti SUPER 16 GB，CPU 固定为 `0–7`；Docker 镜像 `crazyflow:racing-jax`（ID `c0d78a5e2d51`），Python `3.12.16`、JAX `0.12.0.1`、Flax `0.12.12`、Optax `0.2.8`，依赖版本见 [requirements.txt](racing/requirements.txt)。

| 方法 | 成功率 | 成功轨迹位置均值 mm | 平均飞行 s | 计入训练时间 s | Actor 1024 batch ms |
|---|---:|---:|---:|---:|---:|
| PPO | 100% | 120.190 | 69.36 | 19.636 | 0.0599 |
| BPTT | 100% | 2.231 | 69.36 | 60.444 | 0.0591 |
| SuperTrack | 100% | 2.932 | 69.36 | 43.275 | 0.0646 |
| SuperMimic | 100% | 51.903 | 69.36 | 47.827 | 0.0607 |

成功率统计 64 条扰动轨迹。位置指标是完成轨迹的平均欧氏误差；没有成功轨迹时为空。平均飞行时间包含提前失败。计入训练时间包含共同 warmup、初始化、WM 预热与冷编译，不含评测；Actor 延迟为同步预热后的 batch 前向中位数，不含环境。BPTT 额外使用 `4,194,304` 次可微物理步及等量反向重算，单独记入元数据；相同采集样本量不等于相同总计算量。

在本次任务、预算和配置下，BPTT 最精确；SuperTrack 以接近的精度缩短训练时间。SuperMimic 比 PPO 精确，但本次精度和训练耗时均不及 SuperTrack；PPO 训练最快。此表是单 seed 最终模型比较，不代表达到同一精度阈值的样本效率或多 seed 统计结论。

## 四种方法的输入、目标与训练链路

以下均描述本分支实际运行的实现。`R` 把机体系向量转到世界系，`f` 为参考帧。物理状态 `x=[p_world(3), q_xyzw(4), v_world(3), ω_body(3), rpm(4)]` 共 17 维；完整环境还保存 `f(1)、a_prev(4)、age(1)`，共 23 个存储量，`f/age` 为整数。训练从随机参考帧附近加扰动开始，位置误差超过 `1 m` 或非有限状态即失败；`500` 步或轨迹结束截断。评测取消 500 步截断，从轨迹起点飞到末尾。[实现](racing/task.py)

| Actor / Critic 观测，按实际拼接顺序 | 维度 | 含义 |
|---|---:|---|
| `Rᵀe_z`（`R` 第三行） | 3 | 世界竖直方向在机体系的表示 |
| `Rᵀv_world` | 3 | 自身机体系速度 |
| `ω_body` | 3 | 自身机体系角速度 |
| `a_prev` | 4 | 上一归一化残差动作 |
| 5 个未来目标 | `5×12=60` | 每个为 `Rᵀ(p_ref−p)[3]、6D(RᵀR_ref)[6]、Rᵀv_ref[3]` |
| `rpm/hover_rpm` | 4 | 四电机转速 |
| **合计 `o`** | **77** | 四法共享冻结的输入归一化统计 |

未来目标位于 `10、60、110、160、210 ms` 后；6D 姿态取旋转矩阵前两列并按行展平。这里 `Rᵀv_ref` 是参考速度，不是速度误差；绝对位置、帧号和 age 不直接输入网络。

| 网络 / 控制量 | 输入 → 输出 | 用途 |
|---|---|---|
| 四法 Actor，ELU MLP | `77→512→256→128→4` | 输出均值 `μ`；确定性残差动作 `a=tanh(μ)` |
| PPO / SuperMimic Critic，ELU MLP | `77→256→128→1` | 状态价值 `V(o)`，不输入动作，不是 `Q(o,a)` |
| 真实采样 | `a=tanh(μ+σε)`，`ε~N(0,I₄)` | PPO 另学习全局 `log_std[4]`，初始 `σ=0.1`；其余三法固定 `σ=0.1` |
| 执行命令 | `u_CTBR=u_ref(f)+[0.20 N,6,6,3 rad/s]⊙a` | 4 维总推力及三轴 body rate，再做限幅；原生控制器和电机模型推进物理 |
| 部署评测 | `o[77]→Actor→a[4]→CTBR[4]→Crazyflow` | 四法均只使用确定性 Actor，无 WM / Critic |

BPTT / SuperTrack 不使用、不更新 Critic；统一 checkpoint 中初始化的 value 参数不参与这两法训练。[网络](racing/networks.py)、[采样与 PPO](racing/ppo.py)

### 世界模型：学到什么、输出什么

两种 WM 的共同输入为 **17 维**：`Rᵀe_z[3]、Rᵀv[3]、ω_body[3]、rpm[4]、实际 CTBR u[4]`。网络均为 `17→256→256→256→输出`，隐藏层 LayerNorm + SiLU，从零输出层开始训练。它们不读取参考轨迹、绝对位置或绝对航向。[实现](racing/world_model.py)

| WM | 输出维度与物理含义（反归一化后） | 解码为下一物理状态 `x′[17]` |
|---|---|---|
| SuperTrack：平均加速度模型 | **10 维**：`Rᵀ(v′−v)/dt[3]、(ω′−ω)/dt[3]、Δrpm[4]` | 加速度积分得到 `p′、q′、v′、ω′`，转速加增量；姿态用旋转向量更新并归一化 |
| SuperMimic：增量模型 | **16 维**：`RᵀΔp[3]、rotvec(q⁻¹⊗q′)[3]、RᵀΔv[3]、Δω[3]、Δrpm[4]` | 直接把各增量加回状态；姿态的 3 维旋转增量解码为 4 维四元数 |

其中 `R` 取本步输入状态的朝向。SuperTrack 的解码为 `p′=p+dt(v+c·a_world)`、`v′=v+dt·a_world`、`ω′=ω+dt·α`、`q′=q⊗Exp(dt(ω+c·α))`，`c=dt×(5+1)/(2×5)=0.006 s`；两法均有 `rpm′=rpm+Δrpm`。

WM 的标签来自本地实际物理转移 `(x,u,x′)`。两法优化同一个 **16 维下一状态误差**（位置 3 + 旋转向量 3 + 速度 3 + 角速度 3 + RPM 4），不是直接比较各自 10/16 维原始输出：

```text
L_WM = mean_batch Σ(j=1…8) mask_j × mean_16[(δ(x_true,j, x_pred,j) / σ_error)²]
```

误差的位置/速度分量在真实状态的机体系表达，`σ_error` 由真实增量统计和最小尺度确定。窗口内递归使用自己的预测，不逐步喂入真值；保留 episode 结束那一步，屏蔽跨 reset 的后续步骤。每次更新采样 256 个 8 步窗口，Adam 学习率 `4e-4`。

### Warmup 与在线更新

有外部 RATM **参考轨迹**作为共同任务目标和前馈先验；没有导入外部动力学 transition、专家 actor 或预训练 WM。启动样本由同一个未训练 Actor 在当前 Crazyflow 中采集。行为包含参考前馈、随机残差和原生底层控制，初态靠近参考轨迹，因此不属于无先验的随机推力探索。

| 阶段 | 真实数据与参数更新 |
|---|---|
| 共享采集 | 冻结未训练 Actor，采集 `(32+300)×256=84,992` 个 transition；四法复用同一前缀、初始权重、输入统计和采集结束状态 |
| WM warmup | 按前缀时间顺序回放；前 32 个向量步只累计 replay/统计，后 300 步每步更新 WM 4 次，共 **1,200 次**；Actor / Critic 不更新 |
| PPO / BPTT 启动 | 共用同一前缀和冻结输入统计，无 WM 预训练，也不预训练 Actor / Critic |
| 正式 512 轮 | 每法各自用当前 Actor 采集 `16×256=4,096` 个真实 transition；WM 方法每轮再更新模型 4 次，然后更新 Actor；SuperMimic 另更新 Critic |

```mermaid
flowchart LR
    A[共享未训练 Actor] --> B[本地 Crazyflow 启动样本 84992]
    B --> C[固定共享输入统计与初始 Actor]
    B --> D[ST / SM 仅预热 WM]
    C --> E[当前 Actor 真实采样 4096 / 轮]
    D --> E
    E --> F[真实 replay]
    E -->|本轮 rollout| G[PPO: GAE + Actor / Critic]
    F --> H[BPTT: 真实物理展开 64 步]
    F --> I[ST / SM: WM 监督更新 4 次]
    I --> J[WM 想象 64 步更新 Actor]
    J --> K[SM 另拟合 Critic]
    G --> E
    H --> E
    J -->|SuperTrack| E
    K --> E
```

**8 步是 WM 监督窗口，64 步是 Actor 求梯度的展开长度。** 正式阶段的 rollout 随各自策略变化，不再要求样本逐条相同。WM 始终用真实转移学习；Actor 更新时固定 WM 权重，保留 `动作→WM→状态→loss` 的梯度。SuperMimic 此时也固定 Critic 权重，但终点价值对状态的梯度仍传回 Actor；随后拟合 Critic 时，对想象轨迹和 target 停止梯度。[warmup 与训练循环](racing/train.py)

### 四法 Loss 与梯度的区别

共同环境奖励如下，`θ` 为姿态角误差；位置/速度/角速度的奖励误差均取 L2。PPO / SuperMimic 用它优化策略，BPTT / SuperTrack 直接优化下面的跟踪 loss。

```text
r = 0.01 × [2 exp(−(‖Δp‖₂/0.3)²) + exp(−(θ/0.5)²)
            + 0.5 exp(−(‖Δv‖₂/2)²) + 0.25 exp(−(‖Δω‖₂/4)²)
            − 0.05 mean((a−a_prev)²)]
```

| 方法 | Actor 梯度来源 / Loss | Critic 训练 |
|---|---|---|
| PPO | 真实采样的 `−mean(min(ρA,clip(ρ,0.8,1.2)A))−0.001×H_Gaussian`；`ρ` 是 tanh 高斯动作概率比，不穿过动力学 | 真实 rollout 的 `½ MSE(V,GAE return)`；Actor / Critic 各 `4 epochs×4 minibatches` |
| BPTT | `128` 个 replay 起点，在**真实可微物理**展开 `64` 步，最小化 `L_track` | 无 |
| SuperTrack | 同样 `128×64`，在**加速度 WM** 展开，最小化相同 `L_track` | 无 |
| SuperMimic | 同样 `128×64`，在**增量 WM** 展开，最小化（折扣奖励 + 终点价值）的负值 `L_SM` | 想象轨迹的 `MSE(V,Gλ)`；`5 epochs×4 minibatches` |

PPO 的 `A` 为标准化 GAE advantage；`H_Gaussian` 是 tanh 前高斯基分布的熵。BPTT / SuperTrack 的展开动作在 `tanh(μ)` 后加 `0.1ε` 噪声，SuperMimic 的想象动作确定性。所有方法用 Adam、全局梯度裁剪 `1`，Actor 学习率见前表，Critic 为 `3e-4`。

```text
e = [‖Δp‖₁, θ, ‖Δv‖₁, ‖Δω‖₁],  w = [2/0.3, 1/0.5, 0.5/2, 0.25/4]
L_track = mean_time,batch(w·e) + 2×3.75×mean_time,batch(1−s_after)
          + 0.01×[mean(a²)+mean(abs(a))]
L_SM = −mean_batch[Σ(t=0…63) γᵗ s_before,t r_t + γ⁶⁴ s_after,63 V(o_64)]
Gλ_t = r_t + γ(1−d_t)[(1−λ)V(o_{t+1})+λGλ_{t+1}],  Gλ_64 = V(o_64)
```

`γ=0.99、λ=0.95`；软终止 `d_t=sigmoid((‖Δp‖₂−1 m)/0.1 m)`，轨迹末端设为 `1`。`s_before,t=Π(k<t)(1−d_k)`，`s_after,t=Π(k≤t)(1−d_k)`；`L_track` 的误差项在软失败后仍保留。PPO 的 GAE 在 reset 处停止递推，500 步截断从截断前真实状态 bootstrap，真实失败和轨迹结束不 bootstrap。[PPO Loss](racing/ppo.py)、[BPTT / SuperTrack / SuperMimic Loss](racing/differentiable.py)

SuperTrack / SuperMimic 的 warmup、采集预算、隐藏层和学习率调度一致，但模型参数化、输出维度、Actor 目标、想象噪声及 Critic 同时变化；这里比较完整方法，不能把结果单独归因于加速度/增量模型或有无 Critic，也不代表等计算量消融。
