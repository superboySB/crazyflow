# 用 58 维观测直接控制飞机

[用户手册](../README.md) · [容器配置](docker.md) · [观测与奖励](paper_task.md) · [随机场景](paper_scenes.md) · [动力学与参考跟踪器](models.md) · [风格先验](priors.md)

[直接策略](../cinema/direct.py)每 20 ms 根据当前姿态、速度、上一拍指令、主体相对位置历史和周围障碍物输出一条 CTBR。每份权重对应一个镜头和一种编码。推理时只需策略参数与该拍观测，模型没有循环隐状态，也不接收参考轨迹、未来主体位置、风扰、转速、图像或镜头进度。仿真能持续测量主体三维位置，即使主体已出画或受到遮挡。接入其他定位系统时须自行提供此信息。

## 先跑通一次推理

按 [Docker 配置](docker.md)准备好环境。在仓库根目录执行下列命令，仅做一次小批量更新，生成可读取的示例文件。示例用于核对接口，评估飞行能力时请换成完整训练的权重。每次运行使用新的输出目录。

```bash
./cine python -m cinema.direct_ppo --style track --mode local \
  --pool 4 --count 5 --batch 5 --horizon 4 --steps 1 --stages 1 \
  --out outputs/direct-demo
```

下面用 NumPy 手工拼一帧观测。飞机在场地中央，机头朝世界 +X，主体正前方 1 m，场地内无圆柱。四帧历史相同。单机仍保留批量维度。把 `z` 替换成实时测量值，就可以逐拍调用 `infer`。

```bash
./cine python - <<'PY'
import jax
import jax.numpy as jnp
import numpy as np
from cinema import direct

p, mode, style = direct.load("outputs/direct-demo/actor.npz")
infer = jax.jit(lambda obs: direct.action(p, obs, mode))

z = np.zeros((1, 58), dtype=np.float32)
z[0, :6] = [1, 0, 0, 0, 1, 0]
z[0, 12:16] = [9.81, 0, 0, 0]
z[0, 16:28] = np.tile([1, 0, 0], 4)
offset = 0 if mode == "range" else 6
angle = np.deg2rad(offset + 12 * np.arange(30))
z[0, 28:] = 10 / np.maximum(np.abs(np.cos(angle)), np.abs(np.sin(angle)))

u = np.asarray(infer(jnp.asarray(z)))
assert u.shape == (1, 4) and np.isfinite(u).all()
print(style, mode, u[0])
PY
```

`direct.action` 内部调用一次 `direct.encode`。传入物理量，避免再次缩放已经编码的特征。首次调用会编译，计时时先用相同形状预热，再对输出调用 `block_until_ready()` 或转成 NumPy。

## 一拍内的输入与输出

使用右手世界系，Z 向上，机体系为前、左、上。数组为 `float32`。B 为批量，N 为圆柱数，切片从 0 开始且不包含右端点。原始观测 `z[B,58]` 按 S12 的字段排列。`range` 对照仅替换最后 30 维，必须使用对应的射线定义。

| 切片 | 物理量 |
| --- | --- |
| `0:6` | 机体到世界旋转矩阵 R 的前两行，按行展开 |
| `6:9`、`9:12` | 世界线速度 v，单位 m/s，和实测机体系角速度 ω，单位 rad/s |
| `12:16` | 上一拍已执行的 CTBR |
| `16:28` | 四帧世界相对位置 H，主体减飞机，当前、20、40、60 ms 前各 3 维，单位 m |
| `28:58` | 世界水平面 30 个方向的读数，单位 m |

若已有仿真状态，调用 `direct.observe(x, prev, h, obstacles, mode)` 构造同一输入。`x[B,17]` 依次为世界位置 3、机体到世界的单位四元数 xyzw 4、v 3、ω 3、RPM 4。`prev[B,4]` 保存上一条实际动作，`h[B,4,3]` 保存 H。竖直圆柱 `obstacles[B,N,3]` 每行给出柱心世界 x、y 与半径，无柱时使用 `[B,0,3]`。线上需保持每拍采样间隔 0.02 s。

1. 每个新回合调用 `x, prev, h = direct.initialize(x, target)`，其中 `target[B,3]` 是主体当前世界位置。上拍指令取悬停值，四帧历史都取首帧。
2. 将当前观测送入 `direct.action(p, z, mode)`。两层 128 维 tanh 隐层后接 5 维线性输出。前四维为动作均值 μ，末维为 PPO 的状态价值。BPTT 和模仿训练不拟合该价值。
3. 令 `u₀ = [9.81,0,0,0]`、`S = [5,4,4,3]`，实际指令为 `clip(u₀ + S * μ, ph.LOW, ph.HIGH)`，形状 `[B,4]`。第一维是总推力除以质量，单位 m/s²，随后是机体滚转、俯仰、偏航角速度指令，单位 rad/s。推力上下限取决于[机体参数](identification.md)，角速度依次限于 ±12、±12、±6 rad/s。输出层后直接做线性变换和限幅。
4. 动作保持 3 个 150 Hz 物理子步。取得新状态和新主体位置后，以 `h = direct.shift(h, next_target - next_x[:, :3])` 更新历史，将 `prev` 设为实际执行的指令，再计算下一拍。跨回合须重新初始化。

## 选择编码器

五种编码的输出都是 `[B,58]`。换编码会改变输入槽的含义。应由 `direct.load` 读出 `mode`，保持训练与部署一致。

令 `a,b` 为 R 的前两行，`k = a × b` 为第三行，即世界竖直轴在机体系的分量。令 `c = (prev−u₀)/S`，`d` 为 30 维原始障碍物读数。下表中 H 的每一行是一帧相对位置，所有矩阵按行展开。

| 编码 | `0:6` | `6:9`、`9:12`、`12:16` | `16:28` | `28:58` |
| --- | --- | --- | --- | --- |
| `raw` | a、b | v/4、ω/5、c | H/3 | tanh(d/3) |
| `local` | 见下文的航向姿态 6 维 | Fv/5、ω/6、c/2 | r−[1,0,0]、D/4 | 0.15 tanh(g) |
| `range` | 与 `local` 相同 | 与 `local` 相同 | 与 `local` 相同 | exp(−1.25 max(g,0)) |
| `decode` | 与 `local` 相同 | 与 `local` 相同 | 与 `local` 相同 | 先从带符号间距估算射线命中距离，再按 `range` 编码 |
| `body` | k、r / √(r·r + 10⁻⁶) | Rᵀv/3、ω/6、c | r/2、D/4 | 0.005 tanh(d/3) |

- **航向系。** `local`、`range` 和 `decode` 从机头在世界水平面的投影求偏航角 ψ。通常 `ψ = atan2(b[0], a[0])`，投影长度平方小于 10⁻¹² 时将第二个参数置 1。F 为绕世界 Z 轴旋转 −ψ 的矩阵。令 A = FR，前六维依次为 `[2 A[0,2], 2 A[1,2], k[2]−1]` 和 k。历史转为 `L = H Fᵀ`。
- **机体系。** `body` 使用 `L = H R`。它直接利用完整姿态，避免在翻转时单独求航向角。该模式的扇区仍按世界方向排列。
- **三段差分。** 在上述两种坐标系中，`r = L[0]`，`D = (L[:3]−L[1:])/0.02`，形状 `[3,3]`。四帧都用**当前**坐标变换。差分反映相对运动，不包含由逐帧切换坐标系引入的转动项。
- **障碍物。** `raw`、`local`、`body`、`decode` 按世界方位 6°、18°、…、354° 取[带符号的半射线间距](paper_task.md)。`range` 从 0° 开始每隔 12° 取到柱面或墙面的首次命中距离，限于 0–30 m。两种读数不能互换。
- **近距离估计。** `decode` 只从当前 30 个带符号间距推断近处柱心和墙面，再估算 0°、12°、…、348° 的首次命中距离。该方法假定无噪声、半径 1 m 的竖直圆柱和坐标轴对齐的墙面，30 m 也可能意味着方向无法辨识。算法和限制见[扇区解码](decode.md)。
- **按航向插值。** 对 `local`、`range`、`decode`，第 i 个方向先在上述对应的 30 个数中按 `i + 15ψ/π − δ` 做周期线性插值，得到 g，索引对 30 取模。`local` 的 δ 为 0.5，`range` 和 `decode` 为 0。

## 训练入口与适用范围

下表区分各入口使用的监督信息。训练产生的直接策略统一通过上面的接口部署。各入口的完整参数可用 `./cine python -m cinema.direct_ppo --help` 等命令查看。

| 入口 | 训练信息 | 适用镜头 |
| --- | --- | --- |
| [direct_ppo](../cinema/direct_ppo.py) | 任务奖励，风格镜头另用 AMP 转移判别器 | 全部镜头，每次训练一种 |
| [direct_bptt](../cinema/direct_bptt.py) | 在 Crazyflow 上对短片段的平滑代价反向传播 | `track` |
| [direct_bptt --guard](../cinema/direct_bptt.py) | 近接触代价与冻结策略的动作约束 | 已训练的 `track` |
| [style_init](../cinema/style_init.py) | 参考跟踪器生成的模拟示范，先拟合动作再闭环优化 | `orbit`、`approach`、`powerloop`、`corkscrew` |

### PPO 与风格先验

`direct_ppo` 默认使用 `raw`。从已有直接策略启动时，`--init` 对应的镜头须与 `--style` 一致。编码通常也与 `--mode` 一致，另允许一次单向迁移，即用 `range` 权重启动 `--mode decode`。这种训练先从仿真器获得精确的首次命中距离，微调与部署时再从 S12 的 30 个带符号间距估算距离。比较信息来源时，请分别列出预训练与部署使用的观测。可沿 `config.json` 的 `init` 和 `init_sha256` 回查父模型。

本分支在 JAX 中实现 PPO。每次收集 `batch × horizon` 个控制步，按固定标准差 `--std × [1,0.78,0.78,0.72]` 在 μ 周围采样。PPO 用限幅前的高斯样本计算概率比，仿真和奖励使用限幅后的 CTBR。确定性推理取均值。

- `track` 在[随机跟拍场景](paper_scenes.md)中运行 30 s。按 `--stages` 切换场景池，速度上限从 `--speed` 线性过渡到 `--end-speed`。只有一个阶段时使用起始速度。每个阶段反复从固定的 `--pool` 个场景中随机抽取，阶段种子为 `seed + 1000 × 阶段编号`，从 0 编号。全部柱子使用基准场景的固定尺寸。训练回报为任务奖励除以 100。`--continuous` 切换距离与构图奖励的线性段，详见[分段公式](paper_task.md)。
- 其余镜头在无柱场景训练。环绕为 8 s，接近为 4 s，两种特技各 2 s。生成场景后丢弃参考序列，仅保留初始状态、主体运动、障碍物及扰动。短窗口训练的权重仍可放入长回合检查后续恢复。
- 每一步先记录实际转移和奖励，接触或到时后随机选取同一池内的新场景复位。接触与到时同时发生时按接触处理。GAE 在终止处截断，未终止的采样窗口用末状态价值补足。折扣为 0.99，GAE 系数 0.95。优势标准化后随机分成 5 个等长小批量，各使用一次，概率比截断区间为 [0.8,1.2]，价值损失系数为 0.5。`batch × horizon` 须被 5 整除，`steps` 须被 `stages` 整除。

风格训练对相邻两帧的 24 维特征按时间拼成 48 维。每帧取 R 前两行、**机体系**线速度、机体系角速度和四帧世界相对位置。真实终点在复位前记录，不会把新场景首帧接到旧场景末帧。专家样本由 [priors](priors.md) 提供。环绕与接近来自位姿估计，两种特技使用解析曲线。`style_init` 的仿真教师只用于学生策略的初始化或微调，AMP 判别器使用独立的先验样本。

判别器为 48 → 1024 → 512 → 1，两个 ReLU 隐层。每次收集后抽取专家、策略样本各 512 对，按 +1 和 −1 标签训练一次，对专家输入加权重 10 的梯度惩罚。部署不需要判别器和示范数据。

**本分支的 AMP 实现约定。** 在训练开始时用专家样本计算固定的逐维均值和标准差，两类样本共用。每帧前六维标准差下限为 0.4，其他维为 1，归一化结果截到 ±8。训练期间不滚动更新这些统计量。风格回报从首批开始使用，未设置判别准确率门槛。判别器的线性输出 D 可以超出 [−1,1]，用更新前的 D 计算 `style = clip(1−(D−1)²/4, 0, 1)`。截断发生在平方运算后，所以 D 超过 1 时奖励也会下降。合成回报为 `(0.35 × task + 12 × style)/100`。

### 跟拍的 BPTT 初始化与近接触微调

若需要稳定的跟拍初值，`direct_bptt` 默认用 `local`，先拟合合成的局部稳定控制样本，再对实际闭环飞行展开求导。合成样本按航向系构造，适合从 `local` 开始。`raw` 必须提供已有的 `--init`。给定 `--init` 时跳过合成拟合，权重必须是相同编码的 `track`。

普通模式优化距离、高度、光轴夹角、速度差、角速率、动作变化和安全间距的组合代价。`--radius` 默认 0.8 m。`--safety` 缩放净空小于 0.22 m 和主体距离小于 0.49 m 的惩罚。主体速度由当前训练区间两端的位置差计算，仅用于代价。射线测量值停止梯度，动力学和净空继续参与求导。`--decay` 每步衰减回传到上一拍的梯度，前向状态保持原值。

`--guard --init outputs/direct-demo/actor.npz --mode local` 可选择另一套代价。加载时冻结一份初始策略，让它和待优化策略读取相同观测，以两者归一化动作差的平方约束更新幅度。净空低于 0.32 m 开始产生风险代价，低于 0.11 m 再叠加较强惩罚，同时考虑距离、构图、角速度与指令变化。此模式使用固定的风险和距离系数，`--radius`、`--safety` 只控制普通模式。`--guard` 仅参与训练，部署没有额外避障控制器。

每次展开 `--horizon` 步，最多 1,500 步。窗口内持续积分，结束后检查是否发生接触、末帧主体距离平方是否大于 12 m²，或剩余时长是否不足下一完整窗口。有任一项成立就重新抽取场景，否则沿用末状态、指令与历史。切换速度阶段时重新初始化整个批次。训练日志中的 `contact` 是窗口内接触步占比，正式评测按首次接触截断。

可用前面生成的示例权重分别验证两种更新。实际微调时选择稳定的跟拍策略作为起点。

```bash
./cine python -m cinema.direct_bptt --mode local --init outputs/direct-demo/actor.npz \
  --pool 4 --batch 2 --count 5 --steps 1 --stages 1 --horizon 5 --out outputs/bptt-demo
./cine python -m cinema.direct_bptt --mode local --init outputs/bptt-demo/actor.npz \
  --guard --pool 4 --batch 2 --count 5 --steps 1 --stages 1 --horizon 5 --out outputs/guard-demo
```

### 用参考跟踪器初始化风格镜头

下面仅验证教师数据、拟合与闭环展开能否连通。使用默认[参考跟踪器](models.md)生成示范。自备教师时，`--teacher` 接受 `cinema.policy.load` 可读取的 32 或 37 维跟踪器文件。

```bash
./cine python -m cinema.style_init --style approach --pool 2 \
  --fit 1 --batch 2 --horizon 5 --steps 1 --out outputs/style-demo
```

1. **生成示范。** 只在这一步由教师读取规划参考，在带扰动的 8 s 无柱场景飞行。任一示范发生接触就终止并报错。环绕会从三倍候选池中保留逆时针示范，因为观测中没有方向开关。特技训练与测试采用不同尺寸的机动轨迹生成初态。
2. **拟合动作。** 学生固定使用 `body` 编码。`--fit` 指定监督更新次数，每次抽 2,048 个教师时刻，拟合 `(u−u₀)/S`，排除末行补齐动作。历史不足四帧时重复首帧。得到 `fit.npz`。
3. **闭环展开。** 每次更新重新抽取示范和起点，55% 的概率固定从首帧开始，其余在可完整展开的起点中均匀抽样。复制起点状态、上拍动作和历史后，由学生连续控制 `--horizon` 步，取值 1–400。后续每拍使用学生实际飞出的状态。教师的位置、姿态、速度、角速度和指令仅作损失目标。此阶段直接调用动力学，窗口内不按碰撞复位，须另做完整评测。
4. **选用权重。** 可直接评测 `actor.npz`，也可将它作为同镜头 `direct_ppo --mode body` 的 `--init`。应分别标明纯 PPO、教师初始化、BPTT 初始化及后续强化学习的训练来源。

**特技末帧修正。** 对 `powerloop` 或 `corkscrew`，可用 `--refine` 载入相同风格的 `body` 策略。此时仍需教师生成示范，跳过动作拟合，不再生成 `fit.npz`。要求 `--horizon 100`，每段都从首拍起飞并展开 2 s。在原有逐拍损失上加 `15 × (1−(q₀·q₁₀₀)²) + 0.15 × ‖v₁₀₀−v₀‖²`，促使末帧姿态与线速度回到初值。姿态闭合本身不能证明已完成整圈，仍须检查实际运动轨迹。

## 权重、日志与评测

`direct.save(path, p, mode, style, step)` 保存 NPZ。`direct.load(path)` 返回 `(p, mode, style)`，读取时校验编码、镜头、参数形状及有限性。标量元数据为 `mode`、`style`、`step`。三层权重键 `p_w0`、`p_w1`、`p_w2` 的形状分别为 `[58,128]`、`[128,128]`、`[128,5]`，偏置 `p_b0`、`p_b1`、`p_b2` 分别为 `[128]`、`[128]`、`[5]`。直接策略请用 `direct.load`，参考跟踪器和风格残差各有独立的加载与动作变换。

- `actor.npz` 在每次报告时更新。PPO 与跟拍 BPTT 还保存 `stage0.npz` 等阶段末权重。风格 PPO 的 `critic.npz` 存放 AMP 判别器与 `center`、`scale`，PPO 价值输出已在 `actor.npz` 中。
- `--init` 只加载策略网络，包括共享的价值输出。优化器、采样进度和风格判别器重新初始化，训练步数从新任务开始累计。
- `config.json` 记录参数、设备、更新量名称和所用初始文件的哈希。`metrics.jsonl` 中 `update` 与 `update_names` 顺序一致。`samples = batch × horizon × step` 统计闭环采样，不含监督拟合。可用 `./cine tensorboard --logdir outputs` 查看 `tensorboard/` 标量。

[direct_eval](../cinema/direct_eval.py) 接受一份或多份策略。下列命令检查跟拍、风格评测和[浏览器回放](viewer.md)的文件衔接。正式实验请分别固定训练、选模与最终测试种子。

```bash
./cine python -m cinema.direct_eval outputs/direct-demo/actor.npz \
  --path ruckig --count 5 10 15 20 --speed 4 --seconds 80 \
  --episodes 2 --seed 71819 --save 0 --out outputs/direct-check
./cine python -m cinema.direct_eval outputs/style-demo/fit.npz outputs/style-demo/actor.npz \
  --path random --count 0 --seconds 30 --episodes 2 --seed 71819 \
  --save 0 --out outputs/style-check
./cine python -m cinema.viewer outputs/direct-check/flights/*/*.npz \
  outputs/style-check/flights/*/*.npz --out outputs/direct-check.html
```

### 初始条件与可比较范围

- `--path ruckig` 仅用于 `track`，`--speed` 是上限。环境用主体首帧独立采样飞机相对方位与间距，不生成机位参考。场景生成器会用完整主体路径筛选可通行的地图。
- 其他路径为 `random`、`line`、`stop`、`eight`、`climb`，速度参数控制曲线的时间尺度。它们使用[镜头场景生成器](../cinema/scenes.py)构造参考，将首帧刚体状态加扰动作为初态，再丢弃参考。带柱跟拍的初始间距会因附近柱子而缩短。环绕和接近从各自设定的距离开始。风格镜头须显式设 `--count 0`。
- 两类特技使用[离线机动库](models.md)中不同尺寸的轨迹构造发射位置、姿态和初始速度。每类从 0 起编号，训练抽 0、1、3、4 号，评测抽 2、5 号。主体前 3.5 s 静止，之后开始移动。几何判定检查前 2 s，延长时长后可继续检查恢复和跟拍。结果衡量指定起飞条件下的闭环执行，不能推断任意悬停状态都能完成同一特技。

### 读取评测记录

- 同一镜头、同一组场景参数下，各模型使用同一批场景。模型名取权重的父目录名，文件名不是 `actor.npz` 时追加文件主名。比较时保证模型名唯一。`--offset` 指定首个绝对编号，`--save` 也按绝对编号选择航次。
- `direct.fly(p, scene, mode)` 返回 `x[T+1,B,17]`、`u[T+1,B,4]`、`gap[T+1,B]`。第 0 行是初态，`u[t]` 作用于 t 至 t+1，最后一行重复末条命令。`gap[t+1]` 取该间隔三个子步的最小净空。整段仿真不自动重置，评测只统计首次接触及之前的数据。若某航次有效步数为 n，使用 `x[:n+1]` 和 `u[:n]`。导出的回放文件从第 n 行开始重复最后执行的指令，若初始即接触则填悬停指令。
- `manifest.json` 记录参数、权重与动力学参数文件哈希。`episodes.csv` 保留逐航次指标，`summary.csv` 按模型、速度、柱数汇总。`flights/` 下的 NPZ 保存实际飞行、有效前缀掩码和场景，无需参考轨迹即可回放。
- `complete` 是完成航次数，`geometry_success` 还要求通过[镜头几何判定](geometry.md)。`failure_pct` 按有效控制步去重，`failure_sum_pct` 对失败类别直接相加。`visible_budget_pct` 将可见的有效步数除以计划总步数，提前终止的剩余时长也进入分母。完整定义见[评测口径](paper_task.md)。
- SPARC 和相似度按各自可计算的航次等权求均值，汇总表的 `sparc_valid`、`similarity_valid` 分别给出分母。若相应分母为零，汇总的 0 是占位值。例如 `track` 不计算风格相似度。特技若已飞完 2 s 再碰撞，仍可有有效相似度，但 `geometry_success` 为 0。

### 镜头结束后接续跟拍

默认整段只用一份策略。若要比较接近镜头结束后切换到专用跟拍策略的效果，可用相同种子和场景参数另跑一组。

```bash
./cine python -m cinema.direct_eval outputs/style-demo/actor.npz \
  --path random --count 0 --seconds 30 --episodes 2 --seed 71819 \
  --follow outputs/direct-demo/actor.npz --cut 4 --save 0 --out outputs/cut-check
```

`--follow` 需要 `track` 权重，`--cut` 单位为秒，须在航次内且对齐 20 ms 控制时刻。两项配套使用。上例第 0–199 拍由接近策略控制，从第 200 拍起切换。切换保留完整物理状态、上一条 CTBR 和四帧历史，后续策略按自己的编码器读取观测。没有重新起飞或动作插值。Python 接口 `direct.fly(..., follow=p2, follow_mode=mode2, switch=200)` 中的 `switch` 以步计。

如果示例策略在 4 s 前已接触，评测有效段会在切换前结束。检查接续效果时请换用完整训练的权重，并核对 `episodes.csv` 的 `valid` 是否大于 200。报告结果时区分单策略与定时切换策略，后者的清单还记录跟拍权重哈希。

### 保留机动的 PPO 更新

`direct_ppo --anchor 0.5 --init 路径` 固定初始化时的策略，在每批当前状态上比较两个四维高斯分布。标准差保持一致，KL 散度等于四个标准化均值差平方之和的一半。将其均值乘以系数加到 PPO 损失中，事件文件另记 `train/anchor_kl`。环境任务项和风格奖励保持不变。这是本分支为防止机动在微调时消失增加的训练约束，默认为零。推理只需最终的 `actor.npz`。

论文风格奖励看相邻帧，不能单独证明完成了完整的空间绕圈。请结合 `geometry_success` 与 `complete` 检查。SPARC 和相似度分别以 `sparc_valid` 和 `similarity_valid` 为分母。有效数量为零时，输出的零是占位值。

### 变速专项

`direct_ppo` 和 `direct_bptt` 默认采样 Ruckig 训练场景。使用 `--surge` 时，跟拍训练改用 30 s 的变速近停曲线并把扰动系数设为 1.5，速度参数控制曲线节奏。使用 `--guard` 时，`--safety` 是近障风险项的倍率，`--radius` 仅在普通 BPTT 定距代价中使用。运行以下命令检查专项训练链和最终复测。

```bash
./cine python -m cinema.retrain assets/paper/surge-safe --out outputs/check-surge
./cine python -m cinema.direct_suite --split adapt --out outputs/surge-eval
```
