# 从已有分支选择 PEAR 的飞行基线

**选择 [scale-nav] 的 `39ca5980`。** 这个版本把 3DGS 渲染、飞行器控制、测距、首次碰撞和语义停车评分接在同一条闭环里。[aer-jepa] 的实景评测也固定使用这套飞行器，适合复用任务划分和历史对照。下列数字来自各版本已发布的记录，PEAR 的新训练结果单独报告。

## 哪些成绩可以和语言导航比较

[aer-jepa] 的航点 JEPA 和 BC 共享视觉塔、里程计、目标跟踪、停车规则和带转移训练的四向 ToF 底座。BC 只替换上层训练目标。每条任务配对训练种子 0、1、2，成功率差为 JEPA 减 BC，区间按场景配对重采样 20,000 次。

| 旧实验与原始记录 | 起点 / 房间 | JEPA 成功 | BC 成功 | 差值及 95% 区间，百分点 |
|---|---:|---:|---:|---:|
| [原版指令][standard] | 157 / 45 | 405/471 | 389/471 | +3.40 〔+0.23，+6.50〕 |
| [重采样受阻起点][blocked] | 66 / 36 | 69/198 | 67/198 | +1.01 〔−4.69，+6.21〕 |
| [排除沿目标直线提前停车的子集][strict] | 63 / 36 | 68/189 | 65/189 | +1.59 〔−4.23，+6.86〕 |

受阻组两侧均无网格碰撞。JEPA 有 94 次误停、35 次超时，BC 有 89 次误停、42 次超时。仅 JEPA 成功 12 次，仅 BC 成功 10 次。**最值得查的是绕障后能否找对目标、继续接近并在正确位置停车。** 严格子集复用 66 例中的记录，不能重复计入分母。

**不同任务要分开读。** [早期 ScaleNav 5B][full] 使用发布权重单次成功 133/157，碰撞 18 次，停车机制和后来的航点组不同。[固定目标图][image] 最好为 91/471。去掉航点和 ToF 的 Tiny JEPA 与 Tiny BC 在原版分别成功 79/471 和 140/471。各组输入、动作与训练条件都不同，这些结果无法单独估计增加参数量的收益。

## 复现实验时最容易混淆的五件事

1. **分清短训和短程。** [数据清单][split]中 2,460 条训练示教分布在 618 个场景，140 条验证示教分布在另外 32 个场景，测试有 45 个与前两组互斥的场景 ID。[短程筛选][short]按距离、路程、累计航向变化和视场保留 1,164 条，覆盖 513 个场景。比较训练时长时应锁定样本划分。45 个测试场景已被历史实验反复使用，不能当作首次盲测。
2. **先检查指令是否仍成立。** [受阻起点生成器][cases]换了视角，沿用原指令和目标。即使目标在水平视场内，也可能被家具遮挡。涉及左右方位、初始可见的指令应复核并单列。建议补充同一起点替换指令、固定画面清空历史动作的检查。[早期学生][full]对清空动作远比对替换指令敏感。
3. **把模型与跟踪规则分开。** [旧版 71 例][refocus]中，仅换跟踪策略就从 86/213 提高到 126/213，再训练后为 129/213。这组起点与上表 66 例不同。比较 PEAR 和 BC 时同时列出动作空间、执行拍数、输入历史、ToF、停车与脱困逻辑。若多项改变，只能解释整套系统的差距。
4. **分开统计到达和主动停车。** [评分实现][rollout]按任务判断语义成功，SPL 使用到标注点的最短路径。原协议中，物体与附近任务要求停机时 ScaleNav 评分胶囊到目标轮廓的距离 ≤ 1.25 m，门口任务要求到标注点的网格距离 < 1.25 m。闭环策略不直接读取目标坐标、网格或真值轮廓。模拟净空射线和网格碰撞共享几何，零网格碰撞不能证明实机安全。
5. **分清仿真时间和服务耗时。** [飞行接口][flight]每 250 ms 下发前移米数、右移米数、顺时针转角弧度，状态环 100 Hz，CF21B 旋翼动力学 500 Hz。[仪表回放][replay]可以把相机固定到机身，原评测输入是稳定 RGB。云端推理还应报告通信、推理、每次执行的动作数和实际延迟。原速回放本身不能验证实时性。

## 分支索引

下表记录创建 `aer-pear` 前的 14 个本地分支及一个上游快照。链接固定到当时的提交，便于对照当前实现。

| 分支 | 已实现的功能 | 对本实验的参考价值与边界 |
|---|---|---|
| [scale-nav] | 室内 3DGS 短程导航、航点、四向测距与停机 | 直接复用飞行和评分接口，保留同场对照 |
| [aer-jepa] | 实景航点组、Tiny 组、配对统计、仪表回放和 TensorBoard | [20 Hz 红蓝门][doors]可借鉴指令干预，成绩与实景分开 |
| [dani-rgb-yopo] | 两帧单目规划，RGB、ToF、深度同场比较 | 已知终点时 ScaleNav ToF 到达 373/384。该任务跳过语言定位。去材质测试能暴露外观依赖 |
| [dani-yopo] | 单帧深度、15 条候选五次轨迹、ESDF 代价和跨仿真评测 | 机心通过和机体包络无碰撞要分开核对 |
| [dani-crazyrl] | JAX PPO、ToF 避障、MuJoCo 回放与 Isaac Sim 配对测试 | 固定初态，首回合失败保留在分母 |
| [dani-appo] | 单卡异步 APPO、版本队列与 V-trace | 对齐样本数、训练时间、更新次数和 TensorBoard 横轴 |
| [dani-jepa] | RGB 加姿态穿越三角、圆、方和凸凹碎玻璃开口 | 同预算闭环 JEPA 与 BC 常规成功率 93.77% 和 93.79%，需比较强基线 |
| [dani-zuanfeng] | 暗室矩形窄缝、单目 GRU、可微训练和姿态或角速率控制 | 显式记录动作限幅和机体余量，任务不含主动停车 |
| [dani] | CF21B 参数辨识、气球框跟踪、BPTT、50 Hz 姿态控制 | 可对照底层动力学，决策频率和动作语义另算 |
| [dani_aerial_cinematography] | 跟拍与特技、推力和机体系角速度控制 | 使用目标状态真值，相机仅辅助回放，不能当作视觉定位基线 |
| [vs-ndm-gym] | 赛道追踪，对照 PPO、BPTT、SuperTrack、SuperMimic | 区分世界模型训练窗口和策略展开长度 |
| [research] | JAX、MuJoCo、Gaussian splat、接触、强化学习和八字轨迹重训 | 核对控制器版本，分开报告名义和扰动测试 |
| [swarm-diagonal-swap] | 集群动力学、预约规划、模仿与强化学习、跨仿真技术说明 | 区分仿真结果、部署设计和第三方实飞示例 |
| [main] | Crazyflow 0.4.0 的并行可微飞行仿真 | 核心 API 参考，缺少本次语言导航任务 |
| [upstream/main] | 上游快照，含碰撞修正、渲染和接触示例 | 升级前复核控制器、相机及碰撞判定，避免改变比较条件 |

[standard]: https://github.com/superboySB/crazyflow/blob/12fc913e4b2448c6893e7b1297955f9f22a95d96/aer/field/release/standard.json
[blocked]: https://github.com/superboySB/crazyflow/blob/12fc913e4b2448c6893e7b1297955f9f22a95d96/aer/field/release/blocked.json
[strict]: https://github.com/superboySB/crazyflow/blob/12fc913e4b2448c6893e7b1297955f9f22a95d96/aer/field/release/strict.json
[full]: https://github.com/superboySB/crazyflow/blob/a52c70f63cec3c08e4ee2dd5032440aad5f935f5/reports/full.md
[image]: https://github.com/superboySB/crazyflow/blob/a52c70f63cec3c08e4ee2dd5032440aad5f935f5/reports/image_goal.md
[split]: https://github.com/superboySB/crazyflow/blob/12fc913e4b2448c6893e7b1297955f9f22a95d96/aer/field/release/membership.json
[short]: https://github.com/superboySB/crazyflow/blob/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886/docs/short.md
[cases]: https://github.com/superboySB/crazyflow/blob/12fc913e4b2448c6893e7b1297955f9f22a95d96/aer/field/cases.py
[refocus]: https://github.com/superboySB/crazyflow/blob/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886/docs/refocus.md
[rollout]: https://github.com/superboySB/crazyflow/blob/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886/scale_nav/rollout.py
[flight]: https://github.com/superboySB/crazyflow/blob/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886/scale_nav/flight.py
[replay]: https://github.com/superboySB/crazyflow/blob/12fc913e4b2448c6893e7b1297955f9f22a95d96/aer/field/README.md
[doors]: https://github.com/superboySB/crazyflow/blob/12fc913e4b2448c6893e7b1297955f9f22a95d96/aer/DOORS.md
[aer-jepa]: https://github.com/superboySB/crazyflow/blob/12fc913e4b2448c6893e7b1297955f9f22a95d96/README.md
[dani]: https://github.com/superboySB/crazyflow/blob/7285978c51ff9bb16c3796e8ea6fb4beef07c5ea/README.md
[dani-appo]: https://github.com/superboySB/crazyflow/blob/8863ec443359dc3050727edb5781a36c899d1c6b/README.md
[dani-crazyrl]: https://github.com/superboySB/crazyflow/blob/ad34cee78518bf2395556d6dc6588fb704ee8f9e/README.md
[dani-jepa]: https://github.com/superboySB/crazyflow/blob/fde8967b225be1e8411af474a8e39d57b5784902/README.md
[dani-rgb-yopo]: https://github.com/superboySB/crazyflow/blob/a9eec29ca520133e2f0fb8a0bd565cd756da4012/README.md
[dani-yopo]: https://github.com/superboySB/crazyflow/blob/961dea95ffe161fdae2304bfdf40e63aa98fd06b/README.md
[dani-zuanfeng]: https://github.com/superboySB/crazyflow/blob/150ad40cd309af839dcd0a4a8bbf14efb53291f0/README.md
[dani_aerial_cinematography]: https://github.com/superboySB/crazyflow/blob/c5102aa204776abceb0b78ed1fd5957a9566124b/README.md
[main]: https://github.com/superboySB/crazyflow/blob/c95f69bc54f830e859fee4ac5734bf571acd81f3/README.md
[swarm-diagonal-swap]: https://github.com/superboySB/crazyflow/blob/8807a52fc4b9828f80d3f085adbc987251f2be3b/%E9%9B%86%E7%BE%A4%E4%BB%BF%E7%9C%9F%E4%B8%8E%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0.md
[research]: https://github.com/superboySB/crazyflow/blob/595b4260cb8f7aa08e1bda85573639632e05de87/usage.md
[scale-nav]: https://github.com/superboySB/crazyflow/blob/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886/README.md
[vs-ndm-gym]: https://github.com/superboySB/crazyflow/blob/24f12ae5c883e8df5d1958896abfb7093a4cc96e/README.md
[upstream/main]: https://github.com/learnsyslab/crazyflow/blob/9e85b645e20def1cce7c7da840e8bd6d2fe4b487/README.md
