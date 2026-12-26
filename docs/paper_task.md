# 论文跟拍任务的输入、奖励与评测

`cinema.paper_task` 实现补充材料 S1–S13 的观测、任务奖励和相机几何。它接收批量 JAX 数组，可以放进 `jax.jit` 或 `lax.scan`。`cinema.paper_metrics.score` 在 CPU 上按航次统计实际飞行记录。两者使用同一台固定相机和相同的场地尺寸。下文标出论文未明确、由本分支选定的参数与计数规则。

## 从一帧静止悬停开始

在仓库根目录运行下列示例。无人机位于场地中央，高度 1 m。拍摄对象在正前方 1 m，场内没有柱子。

```bash
./cine python - <<'PY'
import jax
import jax.numpy as jnp
from cinema import paper_task as task
from cinema.physics import HOVER

x = jnp.zeros((1, 17)).at[0, 2].set(1.).at[0, 6].set(1.)
u = HOVER[None, :]
h = jnp.tile(jnp.array([1., 0., 0.]), (1, 4, 1))
obs = jnp.empty((1, 0, 3))
no = jnp.array([False])
z = jax.jit(task.observation)(x, u, h, obs)
r = jax.jit(task.reward)(x, u, u, h[:, 0], obs, no, no)
print(z.shape, task.features(x, h).shape, float(r[0]))
PY
./cine python -m pytest -q tests/test_paper_task.py
```

输出应为 `(1, 58) (1, 24) 6.0`。奖励来自距离 2、构图 2.5 和避障 1.5。示例只验算一个时刻，未推进动力学。

## 观测和动作

每批有 B 架飞机，每架对应 N 根圆柱。控制频率为 50 Hz。一次控制间隔内，Crazyflow 执行三个 150 Hz 物理子步。

| 变量 | 形状 | 含义 |
|---|---|---|
| `x` | `[B,17]` | 世界位置 xyz、机体到世界的单位四元数 xyzw、世界线速度、机体系角速度、四电机转速 |
| `u`、`prev` | `[B,4]` | S13 当前及上一次实际执行的 CTBR，顺序为单位质量总推力 m/s²、滚转/俯仰/偏航角速度 rad/s |
| `rel` | `[B,3]` | 同一时刻拍摄对象世界位置减飞机世界位置，单位 m |
| `h` | `[B,4,3]` | 当前、20、40、60 ms 前的 `rel`。初始化时将第一帧复制四次，`prev` 取悬停指令 |
| `obs` | `[B,N,3]` | 柱心世界 x、y 和半径，单位 m。无障碍场景传 `[B,0,3]` |
| `crash`、`success` | `[B]` | 调用方提供的接触和到时标志，布尔类型 |

`observation(x, prev, h, obs)` 直接按 S12 拼接物理量。下表采用 Python 左闭右开切片。网络编码与数值缩放在策略侧进行。

| 切片 | 信息 |
|---|---|
| `0:6` | 机体到世界旋转矩阵 R 的前两行，按行展开 |
| `6:9`、`9:12` | 世界线速度、机体系角速度 |
| `12:16` | 上一条 CTBR |
| `16:28` | 四帧世界相对位置，由新到旧 |
| `28:58` | 30 个世界水平扇区的距离 |

`features(x, h)` 给 AMP 的 24 维特征依次为 R 的前两行、**机体系**线速度 Rᵀv、机体系角速度和相同的四帧世界相对位置。将相邻两个时刻按时间顺序拼接为 48 维，详见[动作先验](priors.md)。58 维观测和 24 维特征均不包含未来位置或参考轨迹。

`sectors(x, obs)` 在世界水平面按 6°、18°、…、354° 取扇区中线，角度从世界 +x 朝 +y 增大。对每根竖直圆柱，取柱心到该半射线的水平最短距离，再减柱半径。柱心投影落在射线后方时，最近点取飞机位置。射线穿过柱心会得到负半径。最后与射线离开边长 20 m 的正方形时的距离取最小值。例如柱心正北 4 m、半径 1 m，正北方向读数为 −1 m，向南读数为 3 m，前提是两侧边界足够远。因此这项观测不能当作飞行安全净空或激光首次命中距离。任务函数和离线统计会跳过半径非正的占位柱，向动力学传参时请使用真实柱数。

## 逐步任务奖励

先用当前动作推进动力学，再把步末状态、步末相对位置、执行的动作和上一动作传给 `reward(x, u, prev, rel, obs, crash, success)`。返回值为 `[B]`，是下列八项的和。用同参数调用 `reward_terms` 可分别读取每项。PPO 的回报缩放、AMP 风格奖励与二者混合权重由训练器处理。

令 d 为相对位置的三维长度，e 为 |d−1 m|。相机与机体原点重合，光轴沿机体 +x，固定俯仰角为零。将 `rel` 旋转到机体得到 (f, l, z)，分别向前、向左、向上。构图角 a 取 `atan2(hypot(l,z), f)`，范围为 0 到 π。两点重合时角度记为 90°，同时判为出画。角度公式中用度数表示阈值，程序内部使用弧度。

| 公式 | 返回键 | 本分支计算 |
|---|---|---|
| S1–S2 | `tracking` | e < 1 m 时为 2，否则为 (4−e)/3，e 超过 4 m 后仍线性减小 |
| S3–S5 | `framing` | a < 20° 时为 2.5，否则为 (180°−a)/160° |
| S6 | `avoidance` | 1.5 × (1−Σ exp(−gᵢ / 1 m))。gᵢ 为到柱心水平距离减柱半径，不减机体半径 |
| S7 | `body_rates` | 实测三轴角速度各自平方，分别乘 0.0005、0.0005、0.0002，求和后乘 −0.0001 |
| S8 | `smoothness` | 令 Δ 为 `u−prev`，四维的绝对值与平方相加后求和，再乘 −0.0002 |
| S9 | `visibility` | 出画 −6，画内且被遮挡 −1，其他情况为 0 |
| S10 | `crash` | 任一物理子步接触时为 −50 × 步末速度模长 −10，其他情况为 0 |
| S11 | `success` | 达到指定时长且无接触时加 20，同一步发生接触则不给到时奖励 |

**两处容易影响对比的解释。** 默认 `continuous=False` 按 S2、S4 印出的分段式计算，刚达到阈值时两项都降到 1。`continuous=True` 仅把两个线性段分别乘以 2 和 2.5，使其在阈值处连续。S8 的说明提到低通滤波，但未指定滤波系数。这里按相邻两条实际 CTBR 求差，未额外滤波。接触惩罚的速度采用已保存的 50 Hz 控制步末值，可能与子步内第一次接触的瞬时速度略有差异。

## 相机和碰撞

`metrics(x, rel, obs)` 返回每架飞机的 `distance`、`standoff_error`（m）、`framing_rad`（rad）、`in_view`、`occluded`、`image_valid`、`image_x`、`image_y`、`image_error` 和 `min_clearance`（m）。

- 本分支与回放器共用针孔相机，水平视场 100°，垂直视场 76°。论文未给出足以还原 S9 的完整相机标定。对拍摄对象的中心点判断视场，要求 f > 0，且 |l| ≤ f tan 50°、|z| ≤ f tan 38°。
- 遮挡用飞机与对象间的有限线段。先截到 z ∈ [0,3] m，再判定是否接触任一圆柱，包含相切。两个可见性标志分别统计。S9 同时命中时只扣出画分。
- 归一化像坐标向右、向下为正，主点为 (0,0)，右下角为 (1,1)。坐标为 `(-l/(f tan 50°), -z/(f tan 38°))`，`image_error` 为二维长度。f > 10⁻⁶ m 才可投影，位于前方但已出画或被遮挡的点仍计入误差。无效帧返回零占位，求均值时须用 `image_valid` 剔除。
- 场地范围为 x、y 各 ±10 m，高度 0 到 3 m。机体和对象采用本分支的 0.075 m 与 0.22 m 半径。`min_clearance` 为当前帧对墙、地板、顶棚、对象和柱体的最小净空。判定航次终止使用动力学输出 `gap`，它保留控制间隔内的最小净空。

## 按图 6 口径汇总测试集

图 6 评测仅用任务奖励训练的跟拍策略。每次计划 80 s，对应 4,000 个控制步。分别评测 5、10、15、20 根半径 1 m、高 3 m 的圆柱，地图和对象运动都应与训练集隔离。训练常用的 30 s 回合和无柱调试场景应单列。以下指标用于竖直圆柱场景，无人机的风格几何和 SPARC 另见[动作指标](geometry.md)。

在已有 `fly` 结果的 Python 脚本内，可按同一柱数合并多个航次。输入 `x[T+1,B,17]`、`u[T+1,B,4]`、`gap[T+1,B]`、`target[T+1,B,3]` 按时间在前排列，`obs[B,N,3]` 对每次飞行固定。函数返回字典，各键的值均为长度 B 的 NumPy 数组。

```python
import numpy as np
from cinema.paper_metrics import score

m = score(x, u, gap, target, obs)
n = m["valid"].sum()
print("完成率 (%)", 100 * m["complete"].mean())
print("执行步数占比 (%)", 100 * n / m["planned"].sum())
if n:
    for k in ("collision", "occluded", "fov_lost", "failure", "failure_sum", "framed"):
        print(k, 100 * m[k].sum() / n)
    for k in ("frame_deg", "distance", "standoff_mae", "excess_distance"):
        print(k, np.average(m[k], weights=m["valid"]))
if m["image_valid"].sum():
    print("image_error", np.average(m["image_error"], weights=m["image_valid"]))
```

**时间分母。** `planned` 为计划步数 T。`valid` 从第 1 步计至首次 `gap <= 0`，含接触步，不含初始状态和终止后的填充。初始接触时 `valid=0`，航次仍进入完成率分母。无有效样本时相应均值返回 0 占位。最后一行填充动作不参与计算。若早停很多，单看逐帧失败率会低估风险，建议同时展示完成率、执行步数占比和最小净空。

| 统计项 | 计数或单位 |
|---|---|
| `complete`、`contact`、`initial_contact` | 每航次 0 或 1，分别表示飞满计划、任意接触、初始即接触 |
| `subject_contact`、`obstacle_contact`、`boundary` | 首次接触时控制步末仍能确认的类别，包含初始接触。边界含地面和顶棚 |
| `unclassified` | 子步记录发生接触，但步末已离开接触面，无法从保存的状态判定原因 |
| `collision` | 有效步中首次接触对象或柱体的步数。边界接触单列，图 6 的碰撞统计不含边界 |
| `occluded`、`fov_lost`、`missed` | 遮挡步数、出画步数、二者并集步数 |
| `failure`、`failure_sum` | 碰撞、遮挡和出画按帧去重的并集，及三项计数直接相加。后者可能重复计算同一步，报告时标明口径 |
| `framed`、`frame_deg` | 构图角严格小于 20° 的步数和所有有效步的平均构图角（度），均独立于遮挡 |
| `distance`、`distance_std`、`standoff_mae`、`excess_distance` | d 的均值、总体标准差、e 的均值和 max(e−1, 0) 的均值，单位 m。最后一项只衡量超出跟拍奖励平台的距离 |
| `min_distance`、`min_gap` | 含初始状态的最小对象中心距离与最小动力学净空，单位 m |
| `image_valid`、`image_error`、`image_mse`、`image_variance` | 可投影步数、到主点距离的均值及均方值、两轴相对各自均值的总体方差之和 |
| `mean_speed`、`peak_speed`、`peak_acceleration`、`path_length` | 有效步平均速度、含初始状态的峰值速度（m/s）、相邻速度向量差除以 0.02 s 后的模长峰值（m/s²）、三维路程（m） |
| `delta_action` | 相邻实际 CTBR 之差按 [5,4,4,3] 分量归一化，对所有分量和动作对取均方。跨航次按 max(valid−1, 0) 加权 |

图 6 的主要比较量为碰撞、遮挡和出画三项逐帧比率。两种合计口径、早停处理、投影归一化、运动学诊断和动作变化尺度均在此显式约定，便于在相同条件下重算。
