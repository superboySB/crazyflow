# TensorBoard

原生地图池训练的日志通常每 **10 秒**异步写入，保留首次和最终记录；不写直方图、图像或重复时间轴。**Step = 已完成 PPO 更新数 × 每环境 rollout 步数**，不乘并行环境数。默认为 **20,312 × 120 = 2,437,440 步**；这是跨回合累计的策略步数，不是物理积分步数。总交互样本预算为 **4,991,877,120**；`Performance/*fps` 仍按交互样本/秒统计。

训练配置见 [`config/training.yaml`](../config/training.yaml)，奖励公式与任务接口见[任务设计](task-design.md)。日志用 `tensorboard/axis.json` 记录横轴单位；已有旧单位事件时应更换输出目录，避免混写。


混合地图按“全局结果 → 各终止区域结果 → 区域采样占比”一起读。`0.4m`、`1.5m` 是局部障碍生成间距，不是飞机当前测得的距离。`Level` 成功率不能理解为全程通过该密度的成功率，也不是课程进度。

| 曲线 | 读法 |
|---|---|
| `Navigation/success_rate`、`collision_rate` | 本次 rollout 完成回合的成功/碰撞百分比，优先观察 |
| `Navigation/timeout_rate`、`instability_rate` | 是否拖到超时或出现失稳 |
| `Navigation/mean_return` | 平均回合总奖励，要结合成功率看 |
| `Navigation/mean_episode_seconds` | 平均回合时长；初期随机 episode 计数会暂时抬高它 |
| `Level/*m/success_rate` | 按终止位置所在的七档密度区域分组；0.4 m 最密，1.5 m 最稀疏；不代表整个回合只经过该档 |
| `Level/*m/sample_share` | 每步起始位置所在密度区域的样本百分比；七档合计约 100%，受障碍占地和路径影响，不要求各占 1/7 |
| `Reward/progress` | 向目标的平均进展；正进展按期望速度封顶，长期为零需关注是否停滞 |
| `Reward/tracking` | `−3×x×(1+x)−0.5×dt×heading_error`，`x=max(速度−目标,0)`，单位 m/s；完全去掉低速成本，允许谨慎减速 |
| `Reward/clearance` | 0.5 m 内的 ESDF 指数成本，乘以超速风险因子；应结合碰撞率判断 |
| `Reward/smooth` | 两项直接每步成本之和：`−0.15×slew_l2−0.05×magnitude`，不乘 dt，无饱和阈值 |
| `Reward/terminal` | 成功奖励与失败惩罚；初期负值正常 |
| `Reward/total` | 五项每步已加权贡献之和，未加入 PPO 超时 value 补偿；回合更短也会改变其均值，不能替代成功率或整回合 return |
| `Optimization/*` | PPO loss、KL、学习率和动作 std；KL 目标约 0.01，loss 不是成功率 |
| `Optimization/yaw_std` | yaw 探索标准差，约束在 0.05–1.0 |
| `Optimization/yaw_saturation` | 带探索噪声的 yaw 请求达到最大幅度 99% 的样本比例，0–1 |
| `Action/yaw_mean_saturation` | 同批训练观测上的策略均值请求饱和比例，0–1；与上项一起区分探索与均值策略，不是独立评测 |
| `Action/yaw_sample_abs`、`yaw_mean_abs` | squash 后采样/均值 yaw 的平均绝对值，0–1；接近 1 表示长期大指令 |
| `Action/yaw_raw_mean_abs` | tanh 前的均值绝对值，识别均值是否持续向饱和区漂移 |
| `Action/yaw_rate_abs_rad_s` | 每次动作结束、reset 前的真实机体 z 轴角速度绝对值均值，rad/s；不是水平航向角导数，只统计有限端点 |
| `Smooth/slew_l2` | `||Δ[roll,pitch,yaw,2×thrust−1]||₂` 均值，0–4，四维使用相同的指令范围 |
| `Smooth/magnitude` | `roll²+pitch²+4×yaw²` 均值，0–6；不惩罚悬停推力幅值 |
| `Smooth/delta_cost`、`magnitude_cost` | 上两项实际加权后的负成本；两者相加应等于 `Reward/smooth` |
| `Checks/smooth_identity_error` | 逐步 smooth 与独立接线诊断中两项成本之和的最大误差，应接近零；排除非有限物理状态的终止回退 |
| `Checks/reward_identity_error` | 逐步五项奖励和与原始环境总奖励的最大误差，应接近零；不含超时 value 补偿 |
| `Speed/actual_m_s`、`target_m_s` | 同一批 reset 前端点的三维实际速度与期望速度，m/s；目标靠近终点会减小 |
| `Speed/overspeed_fraction` | 实际速度严格超过目标 `+0.1 m/s` 的样本比例，0–1；0.1 仅为诊断容差，奖励不设该死区 |
| `Speed/relative_error` | `(实际速度−当前期望速度)/回合初始期望速度` 的有符号均值；仅用于诊断，新版速度成本使用 m/s 超速量，不使用该归一化误差 |
| `Clearance/near_fraction`、`nearest_surface_m` | 最近表面距离小于 0.5 m 的比例（0–1）及有符号平均距离（m）；含墙、地板、顶板，不减机体半径 |
| `Progress/capped_fraction` | 正进展超过 `当前期望速度×dt` 被封顶的样本比例，0–1；需结合超速和成功率判断 |
| `Performance/update_fps` | 当前完整 rollout + PPO 更新吞吐 |
| `Performance/end_to_end_fps` | 累计吞吐，含编译、日志及保存开销 |

**Custom Scalars** 合并显示区域成功率、采样占比、五项奖励、速度、净空、smooth 分解及采样/均值 yaw。没有课程进度；每张图均混合七档密度，从第一步同时参与训练。训练池曲线不能替代新地图或 Isaac 评测。

`Reward/*` 都按本次 rollout 的全部步骤与环境求均值，不是整回合累计值。日志通常每 10 秒记录当时的一次 PPO 更新，不是这 10 秒的聚合均值；判断趋势应看较长窗口。优先检查密集区域碰撞是否下降、其采样占比是否持续存在，再检查速度跟踪、超速近障风险、平滑和 yaw 饱和；总奖励上涨不要求每个负奖励都变小，也不能证明所有行为目标同步改善。

诊断在同一个 GPU rollout 内归约，每次 PPO 更新仍只传回一批紧凑指标。`Checks` 验证计算接线，不能证明奖励设计一定有效；实际效果应体现为成功率保持或提高、碰撞下降，同时超速、危险接近和反复大指令减少。正常避障转向可以暂时产生负奖励，不要求每个单步都为正。两个失败指标碰撞与失稳可能同时发生，不能将它们与成功、超时直接相加判定总和。

本地日志可自行启动：

```bash
./crazyrl tensorboard --logdir outputs/train --port 6007
```

停止本地容器：

```bash
./crazyrl tensorboard --stop --port 6007
```

云端转发和本地容器不能同时占用 6007。可用 `--tensorboard-seconds 30` 降低写入频率；`--no-tensorboard` 仅关闭事件，JSONL 保留。历史日志的单位以对应 Text 元数据为准。

训练先保存完整 checkpoint，再导出 NPZ/PT。若转换校验异常，查看 `export-status.json` 与 `events.jsonl`；不要将曲线停止等同于训练预算已完成。


## 云端运行与转发

当前后台运行名为 `native_esdf_brake`。在配置了 SSH 别名的电脑上运行以下命令，保持连接后打开 [http://localhost:6007](http://localhost:6007)：

```bash
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L 127.0.0.1:6007:127.0.0.1:6007 tencent-231
```

本机已有 `crazyflow-native-pool-tensorboard6007.service` 隧道时，可用 `systemctl --user start crazyflow-native-pool-tensorboard6007.service` 恢复，无需重复占用端口。云端仅开放物理 GPU6，容器内为 CUDA0，其他卡任务独立。查看本轮训练状态：

```bash
ssh tencent-231 'cat /diff/dzp_is_sb/projects/crazyflow_native_esdf_brake_20261201_gpu6/outputs/train/status.json'
```

下载模型对、完整 checkpoint 和曲线；应下载到独立输出目录并评测后，再替换 `assets/trained_policies/crazyflow/` 中的配对模型：

```bash
rsync -az tencent-231:/diff/dzp_is_sb/projects/crazyflow_native_esdf_brake_20261201_gpu6/outputs/train/ outputs/cloud-train/
```

只停止本轮训练：

```bash
ssh tencent-231 'docker stop crazyflow-native-esdf-brake-train-gpu6-20261201'
```

6007 服务独立于训练。需要释放端口时，云端停止 `crazyflow-native-esdf-brake-tensorboard-6007` 容器，本机停止 `crazyflow-native-pool-tensorboard6007.service`；这不会停止训练。
