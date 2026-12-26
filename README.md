# Aer-PEAR　让 27B 视觉语言模型飞进 Crazyflow

给同一架飞机看相同的客厅，先让它飞向电视，再让它飞向单人沙发。起点、朝向和障碍物完全相同。**它能否根据指令改变路线，并在正确的物体旁主动停下？**

**同一套 27B 主干和飞控下，最显著的差别出在停车。** 500 条新房间任务里，PEAR 有 258 条曾进入可停区域，BC 有 171 条。真正停对只剩 176 条和 161 条。各自用验证数据选择停车方法后，两者同为 **199/500**，官方集合为 **100/157 和 99/157**。现有证据支持继续研究到达后如何认出目标，无法证明在线微调已经稳定胜过 BC。给三种模型统一加上 10 cm 停车规则时，PEAR 在新房间比未微调的 Qwen 多成功 24 条，官方只多 1 条。

[八段原速对照](docs/media/flight.mp4) · [停车规则的收益与代价](docs/media/stopping.mp4) · [飞行与模型结构](docs/method.md) · [数据配比和划分](docs/data.md) · [分支复盘](docs/branches.md) · [训练曲线](experiments/learning)

[![PEAR 与 BC 机身相机对照，点击打开完整视频](docs/media/preview.gif)](docs/media/flight.mp4)

### 如何使用这份手册

- **先核分。** 按第 1 节设置环境、构建仿真镜像，然后走第 4 节路线 B。只用 CPU 就能对照发布记录重算动作、动力学、到达和停车。
- **直接飞。** 准备第 1 节的数据和原始 27B 模型，跳过教师与训练，按第 2、5 节用发布的 LoRA 远程驾驶。第 6 节可以替换任务 ID 重新录制。
- **从零训练。** 按第 1–4 节完成场景转换、示教、在线采样、短训、长训、选模和留出评测。

### 固定了哪些条件

新分支从 [scale-nav@39ca5980](https://github.com/superboySB/crazyflow/tree/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886) 建立。它已有统一的 3DGS 相机、测距和首次碰撞几何、语义停车及旋翼控制接口。与 `dani` 核对过 CF21B 动力学、积分器、Mellinger 和参数文件。旧分支的航点跟踪器、目标检测器和脱困逻辑不参与本次对照。[分支复盘](docs/branches.md)列出 14 个已有本地分支和上游快照，说明哪些成绩不能直接比较。

```mermaid
flowchart LR
    O["英文指令与前视 RGB<br/>上次动作、里程计、四向净空"] --> M["Qwen3.8-27B<br/>冻结主干 + LoRA"]
    M -->|动作 1–9| A["转向或前进<br/>4 Hz 刹停保护"]
    A --> F["Crazyflow CF21B<br/>100 Hz 状态环 · 500 Hz 动力学"]
    F -->|实测运动与新视角| O
    M -->|动作 0| S["主动停车与语义评分"]
    S -.仅在线训练.-> L["四次同起点试飞<br/>组内相对优势"]
    L -.更新适配器.-> M
    F -.相机与遥测.-> G["SSH → 本地 GUI"]
```

- **模型**共 27,358,661,872 个参数，含 460,730,096 个视觉参数，只有 1,933,312 个秩 8 LoRA 参数可训练。基座和视觉塔均冻结，未加载可选 MTP 头。每次决策仍需要完整 27B 前向。各层投影和显存见[结构说明](docs/method.md)及训练记录。
- **动作与观测**限定为固定高度短程导航。模型看当前与上一轮的稳定 RGB、英文指令、动作与相对里程计、四个 8×8 模拟 ToF 的最小水平净空。模型在 10 个动作中选择一个，前进最多约 1.05 m。目标坐标、地图、语义框与成功距离只供教师、训练奖励或事后诊断。
- **PEAR 的适配范围**包括 [MIT HAN Lab PEAR](https://github.com/mit-han-lab/pear) 的 StatefulEnv、Episode、JsonBlockProtocol，同起点多轨迹、组内标准化优势、过滤同分组和分数校正。这里以单卡同步 LoRA 更新，约束 JSON 里的动作槽，主要实验使用进度奖励。上游的机械臂三阶段训练、分布式异步采样、完整自由生成和全参数更新没有复现。二值奖励和短文本生成另有小样本探针。
- **原始策略的成功判定**要求模型主动发 STOP。物体和附近任务沿用 ScaleNav 评分胶囊，要求胶囊到目标轮廓 ≤ 1.25 m。门口按网格距离 < 1.25 m。不要求面对目标。最多 10 次决策、100 个 4 Hz 命令。碰撞、误停和超时均失败。SPL 还会按路径效率折扣。

## 原始模型各自做到了什么

**同一个起点，先看能否转向找对目标，再看能否主动停下。** PEAR、BC 和原始 Qwen 共用同一套飞控和刹停保护。下表均未调整 STOP 分数，也没有在原地停滞时强制结束。成功率差为 PEAR 减 BC，单位是百分点，括号内是按房间配对重采样的 95% 区间。

| 任务 | 任务数 | PEAR 成功 | BC 成功 | 原始 Qwen 成功 | 直飞成功 | PEAR − BC |
|---|---:|---:|---:|---:|---:|---:|
| 新房间 novel | 500 | **176** | 161 | 165 | 62 | +3.00（−3.00，+7.81） |
| ↳ 初始直飞无解 | 400 | **120** | 106 | 110 | 0 | +3.50（−5.10，+9.47） |
| ↳ 再要求目标线严格受阻 | 130 | 11 | 8 | **15** | 0 | +2.31（+0.88，+4.12） |
| 官方 test | 157 | 90 | 80 | **92** | 67 | +6.37（−2.21，+14.81） |
| ↳ 初始直飞无解 | 66 | **30** | 18 | 29 | 0 | +18.18（+6.06，+31.04） |
| ↳ 再要求目标线严格受阻 | 21 | **7** | 4 | 6 | 0 | +14.29（−5.00，+34.78） |

- **有优势的条件。** 官方 35 室的 66 条初始直飞无解任务上，PEAR 比 BC 多做对 12 条。这个子集包含仅需转向的任务。原始 Qwen 也比 BC 多做对 11 条，说明这部分优势大多在微调前就能观察到。另 91 条初始直飞可解任务上，PEAR、BC、原始 Qwen 和直飞规则分别成功 60、62、63、67 条。
- **仍然困难的情况。** 严格受阻还要求沿目标线不能提前停靠。新房间的 130 条里，PEAR 只成功 8.5%，比原始 Qwen 少 4 条。这些筛选条件也无法保证从任意其他方向都需要绕路。各子集逐级包含，不能把分母相加。
- **房间差异。** 逐室比较 PEAR 和 BC 的成功数，0034（116 条）为 40 对 34，0121（128 条）为 31 对 38，0206（128 条）为 46 对 42，0405（128 条）为 59 对 47。只有 4 室，且同室多次用到相似的目标和起点。官方任务中 object、near、doorway 三类的 PEAR 成功数分别为 71/124、18/30、1/3，BC 为 64/124、14/30、2/3。只有 3 条门口任务，不足以判断跨任务能力。
- **新房间与新指令要分开。** 500 条新房间任务中有 492 条在训练候选中能找到完全相同的指令。官方 157 条指令均无原句重复，其中 96 条的原始目标标签也没在训练候选中出现。这 96 条里 PEAR 成功 54 条、BC 49 条、原始 Qwen 56 条。[逐项复核](docs/data.md#4-核对房间指令和示教帧是否重复)还对比了房间文件和示教图像哈希。
- **不能据此宣称稳定胜出。** 两个完整集合的成功率差区间都包含 0。每个候选只训练了一次，子集比较没有做多重校正。原始 Qwen 在官方全集上的成功率和 SPL 还略高于在线训练后。历史分支使用过官方测试房间。房间隔离只针对这轮训练、BC 示教和选模，无法审计大模型预训练是否接触过这些图像。

![仿真飞行在决策点上到达与错过停车的分解](docs/media/outcomes.svg)

### 到达之后为什么仍然失败

| 评测与策略 | 10 秒内曾可停 | 全程曾可停 | 停对 | 到过但失败 | 误停 | 超时 | SPL | 平均飞行秒数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| novel · PEAR | 176 | 258 | 176 | 82 | 119 | 205 | 0.325 | 16.26 |
| novel · BC | 132 | 171 | 161 | 10 | 324 | 15 | 0.306 | 8.75 |
| novel · Qwen | 163 | 231 | 165 | 66 | 148 | 187 | 0.303 | 14.94 |
| test · PEAR | 92 | 108 | 90 | 18 | 33 | 34 | 0.547 | 11.11 |
| test · BC | 75 | 82 | 80 | 2 | 76 | 1 | 0.503 | 6.03 |
| test · Qwen | 94 | 109 | 92 | 17 | 37 | 28 | 0.568 | 10.03 |

每轮决策前按当前位置复算一次“此刻停机会不会成功”。动作途中经过目标区不算机会。表中“到过但失败”是误停和超时中的一部分。上述六组均未发生网格碰撞。保持运行意味着有更多机会接近目标，也增加了完成时间。在相同的前 10 秒内，PEAR 比 BC 多到达 44 条新房间任务、17 条官方任务。和原始 Qwen 相比分别多 13 条、少 2 条。结果同时受提前退出与路径质量影响。

新房间的 PEAR 多到达 87 条，却又多错过 72 条，最终只多成功 15 条。把成败逐条配对，PEAR 单独成功 68 条，BC 单独成功 53 条。官方集合两者分别为 27 条和 17 条。**到达与主动停车是两个不同的瓶颈。**

再看第一次有机会停对时，PEAR 的 STOP 概率中位数在新房间仅为 11.0%，BC 为 59.6%。PEAR 当场就停了 110/258 条，BC 为 129/171 条。PEAR 错失的 82 条中，68 条最终用完了 100 拍，6 条达到决策轮数限制，另 8 条后来停错。这些量按各自实际到过的任务计算，两组分母不同。

每轮整批决策延迟中位数在新房间为 PEAR 1,039 ms、BC 856 ms，在官方集合为 619、625 ms。按每条任务的决策轮次加权，平均批量分别约为 4.9、4.9、3.2、3.6。该值受同卡仿真和视频渲染影响，不含网络、飞控与 GUI 播放，也不能折算成单机实时频率。

### 如果要求机心真的靠近到 1.25 米

ScaleNav 对物体和附近任务沿用 Go2 的平面胶囊，半径 25 cm，中心线沿航向向前后各延伸 18 cm。因此按基准停对时，机心到物体轮廓仍可能相距 1.68 m。[几何说明](docs/method.md#机心距离和基准距离为何不同)区分了评分用的胶囊和碰撞用的网格。用完全相同的终帧，把距离改为机心到轮廓 ≤ 1.25 m，继续要求主动 STOP，3 条门口任务保持原规则。

| 原始策略 | PEAR | BC | 原始 Qwen | 直飞 | PEAR − BC，百分点 |
|---|---:|---:|---:|---:|---:|
| 新房间 /500 | **125** | 100 | 114 | 52 | +5.00（−1.17，+10.71） |
| 官方 /157 | **61** | 43 | 60 | 46 | +11.46（+3.92，+19.05） |

更换口径后，官方任务上 PEAR 仅比原始 Qwen 多成功 1 次。BC 的 80 次成功中有 37 次超出机心距离要求，PEAR 的 90 次中有 29 次。此项是事后敏感性分析，不参与训练和选模。可在各统计文件的 `splits.<集合>.by_center` 核对。

### 识别了具体物体，还是只要换个转向就能得分

81 对任务的两条指令共享初始机位、朝向、首帧图像和障碍物。两处目标的成功区域互斥。只有两次都在各自目标停对，才算这一对成功。62 对指令均无左右方位词，单列在倒数第二列。所有消融都用同一组原始权重，不重新训练。

| 配置 | 单条成功 /162 | 两目标都成功 /81 | 首个动作不同 /81 | 无左右提示，两目标都成功 /62 | 碰撞 /162 |
|---|---:|---:|---:|---:|---:|
| **PEAR** | **60** | **12** | 54 | **4** | 0 |
| PEAR 去目标指令 | 27 | 0 | 0 | 0 | 0 |
| PEAR 去 RGB | 20 | 0 | 23 | 0 | 0 |
| PEAR 去上一轮图文 | 41 | 4 | 54 | 0 | 0 |
| PEAR 去净空提示 | 40 | 4 | 57 | 0 | 0 |
| PEAR 关刹停保护 | 51 | 10 | 54 | 3 | 75 |
| **BC** | **56** | **5** | 61 | **2** | 0 |
| BC 去目标指令 | 8 | 0 | 0 | 0 | 0 |
| BC 去 RGB | 4 | 0 | 32 | 0 | 0 |
| 原始 Qwen | 52 | 7 | 51 | 2 | 0 |

**改变动作比找对物体容易。** BC 有 61 对首个动作不同，真正都停对的只有 5 对。PEAR 双成功率减 BC 为 +8.64 个百分点，区间为 [0.00，17.65]。没有左右提示时，PEAR 只剩 4/62。没有语言或没有 RGB 时，两种模型都没有任何一对双成功。输入消融会改变输入分布，只能说明已训练策略依赖这些信号。

刹停保护使用四向射线中前方的最小水平净空。关闭保护时仍输入四向读数，碰撞从 0 增至 75，说明零碰撞很大程度依赖飞控。测距和碰撞使用同一份平面网格，不能推断实机在玻璃、悬空物或传感器噪声下也能安全飞行。

### 控制停车行为之后差距还在吗

保持输入、飞控、权重和留出任务不变，再做两类闭环复飞。第一类给两种模型完全相同的三选一校准机会。在验证集上，PEAR 的 STOP 分数偏置选到 +1，BC 选到 −1。第二类在主结果后增设，三者统一使用 PEAR 验证得到的 10 cm 位移规则。上一轮尝试前进但水平位移不超过 10 cm 时，如果网络还想继续，系统就代发 STOP。这两类干预分别运行。

| 校准方法 | 任务数 | PEAR | BC | 原始 Qwen | PEAR − BC，百分点 |
|---|---:|---:|---:|---:|---:|
| STOP 偏置 · novel | 500 | 176 | **199** | 未跑 | −4.60（−11.13，+0.82） |
| STOP 偏置 · test | 157 | 94 | **99** | 未跑 | −3.18（−9.49，+2.45） |
| 统一 10 cm · novel | 500 | **199** | 160 | 175 | +7.80（+3.71，+10.55） |
| 统一 10 cm · test | 157 | **100** | 80 | 99 | +12.74（+5.73，+19.74） |

**BC 的主要增益来自减少过早退出。** 在新房间，把 STOP 分数减 1 后，BC 曾有机会停对的条数从 171 增至 234，错过停车从 10 增至 35，最终净增 38 次成功。PEAR 则因 +1 偏置减少了 11 次错过停车，同时也少了 11 次到达，最终成功数不变。官方集合上，两者分别增加 19 次和 4 次成功。[偏置评测](experiments/calibrated.json)与[各时限的到达率](experiments/arrival.json)可交叉核对。

**统一规则时，PEAR 的优势来自哪里？** [三者复飞记录](experiments/matched.json)显示，10 cm 规则让新房间 PEAR 比自身多成功 23 条，原始 Qwen 多 10 条，BC 少 1 条。规则可以修正迟停，不能撤销过早的 STOP。这个阈值来自 PEAR 的验证结果，对三者使用同一规则并不保证适合每个策略。

统一规则下，PEAR 比原始 Qwen 在新房间多成功 24 条，差 +4.80 个百分点，按房间重采样区间 [+3.13，+7.77]。官方任务只多 1 条，差 +0.64 个百分点，区间 [−5.96，+7.43]。在 62 对无左右提示的任务上，PEAR 双成功 6 对，BC 2 对，原始 Qwen 7 对。**现有收益集中在四个模板指令房间，没有足够证据说明微调普遍改善了语言理解。**

### 如果各自选择停车方法，PEAR 还领先吗

- **离线干预。** 用同一组 96 条验证记录为两种模型选择遇阻停车阈值。PEAR 选到 10 cm，BC 选到关闭。按此配置截断原轨迹，新房间 PEAR 挽回 33 条、损失 11 条，得到 198/500，BC 保持 161/500。官方集合 PEAR 挽回 13 条、损失 3 条，得到 100/157，BC 保持 80/157。[这份结果](experiments/stop.json)只考察一种能提前停车的规则，无法缓解 BC 容易过早停车的问题。
- **真正复飞。** PEAR 加 10 cm 规则后在两个集合分别得到 199/500 和 100/157。新房间 186 次规则干预，成功由错转对 34 条、由对转错 11 条。与原飞行相比，有 4 条在截断前的网络动作序列就发生变化。组内其他任务提前退出会影响批量和数值舍入，因此应将复飞和离线截断分开看。[视频](docs/media/stopping.mp4)各展示一个得益和受损的实例。
- **给 BC 也保留校准机会。** 在验证集分别比较原始、STOP 分数偏置、位移规则三类方案。PEAR 最多成功 34/96，选择 10 cm 规则。BC 最多成功 33/96，选中 STOP 偏置 −1。没有叠加两种规则。[探索性比较](experiments/exploratory.json)复用前述闭环仿真记录，不额外计样本。两种改法的参数来自验证集，这个跨方案的比较是在查看主结果后增加的。

| 分别采用验证表现最佳的停车方案 | PEAR | BC | 成功率差及 95% 区间，百分点 | PEAR / BC 的 SPL |
|---|---:|---:|---:|---:|
| 新房间 /500 | 199 | 199 | 0.00（−4.80，+2.87） | 0.356 / 0.369 |
| 官方 /157 | 100 | 99 | +0.64（−5.63，+6.29） | 0.599 / 0.613 |

两者在官方 66 条初始直飞无解任务上都是 30 条，在其中 21 条目标线严格受阻任务上都是 7 条。新房间 81 对双目标任务中，PEAR 成功 14 对，BC 成功 8 对，差 +7.41 个百分点，区间 [−2.94，17.65]。只看无左右提示的是 6 对和 3 对。按机心距离重计，新房间 PEAR、BC 成功 144、142 条，官方成功 72、66 条，差值区间均包含 0。**给 BC 合理的停车控制之后，现有数据不能证明 PEAR 在整体导航上稳定优于 BC。**

## 1　从空数据盘启动

以下命令使用 Linux x86-64、Bash、Docker BuildKit 和 NVIDIA Container Toolkit。训练和自动驾驶需要支持 BF16 的 NVIDIA 卡，仿真另用一张空闲卡渲染 3DGS。实验使用 RTX PRO 5000 72 GB，GPU 编号取物理编号。单个模型进程装载完整 27B 权重，训练与推理请错开使用同一张卡。先检查现有作业，再把示例中的 4 和 7 改成自己的空闲卡。请把示例中的数据路径改为当前用户可写、允许执行二进制文件的空目录。建议数据盘预留 120 GB 以上，另为 Docker 镜像预留空间。大模型、数据、编译缓存和运行日志都在代码仓库之外。

```bash
git clone --depth 1 --single-branch -b aer-pear https://github.com/superboySB/crazyflow.git
cd crazyflow
sha256sum -c --quiet experiments/SHA256SUMS
unset PEAR_TORCH_LIB PEAR_SIM_LIB PEAR_TORCH_IMAGE PEAR_SIM_IMAGE PEAR_DRIVER
export PEAR_ROOT=/data/aer-pear
export NAV_ROOT="$PEAR_ROOT"
export ACTOR=4 SIM=7
nvidia-smi
docker build -f docker/simulator.Dockerfile -t aer-pear:sim .
docker build -f docker/torch.Dockerfile -t aer-pear:torch .
```

所有终端要设置相同的环境变量并进入仓库根目录。`pear-nav` 只读挂载仓库为 `/nav/src`，按需暴露一张 GPU。本机构建时使用了 `docker build --network=host`，默认 Docker 网络能访问软件源时可省略网络参数。新机器无需安装主机 Python。依赖分别见 [仿真锁定版本](requirements.txt) 和 [模型锁定版本](docker/torch-requirements.txt)。本次服务器运行复用了已有 Docker 基础镜像及挂载的固定版本 Python 包。另外在本机用公开 Dockerfile 构建了三套镜像，复核过 CPU 测试、资产下载、任务重建、适配器张量、曲线和浏览器交互。没有使用这两个新构建的 CUDA 镜像重跑整轮训练。

### 取得 PEAR 与原始多模态模型

```bash
./pear-nav sim cpu python -m aer_pear.weights pear
./pear-nav torch cpu python -m aer_pear.weights qwen
./pear-nav torch cpu python -m aer_pear.weights all --source verify
```

第一条从 [PEAR 78dd35e](https://github.com/mit-han-lab/pear/tree/78dd35ea0d22f482785fc0a437306631407d8364) 下载协议与仿真接口。第二条从 [Qwen/Qwen3.8-27B 1d4bf0f](https://huggingface.co/Qwen/Qwen3.8-27B/tree/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0) 下载约 55.6 GB，保存在 `$PEAR_ROOT/models/Qwen3.8-27B`。如需镜像，可先在第二条末尾加 `--config-only` 下载 HF 配置和分词器，完成后将这个选项换成 `--source modelscope` 下载分片。镜像取自 master，若内容更新导致校验失败请切回指定 HF 版本。场景下载仍需连接 HF。两种来源均检查[固定的 SHA-256](aer_pear/qwen.sha256)。本实验配置、分词器取自 HF，18 个 BF16 分片从 ModelScope 获取并逐片与 HF 的 SHA-256 核对。完整文件不重复下载，分片中断则重新下载该分片，若某项校验失败，移走该项再运行。下载的权重遵守各自许可证。

### 制作场景、任务与独立 BC 示教

先在 [InteriorGS](https://huggingface.co/datasets/spatialverse/InteriorGS) 获得许可。令 `HF_FILE` 指向保存只读访问令牌的本机文件。令牌只在下载场景期间挂载。[完整数据手册](docs/data.md) 列出四个来源、转换步骤、校验值、任务分配规则、按房间留出与单场景排错方法。

```bash
HF_FILE=/data/secrets/hf_token.txt
PEAR_PREPARE=1 ./pear-nav sim cpu python -m aer_pear.assets source
./pear-nav sim cpu bash docker/scene-tools.sh /nav/cache/scene-tools
PEAR_PREPARE=1 PEAR_HF_FILE="$HF_FILE" ./pear-nav sim cpu python -m aer_pear.assets fetch
./pear-nav sim cpu python -m aer_pear.assets verify
./pear-nav sim cpu python -m aer_pear.tasks --workers 8
./pear-nav sim "$SIM" python -m aer_pear.teacher --per-room 20
```

核对 `runs/tasks.json` 的 SHA-256 为 `67d4cadf8d132dfa1ee5c6b41901d72c59453000add7d7a84995e99df2d04225`。83 个房间没有跨集合重叠。前 38 室重新采样几何可达起点及物体标签，生成英文短指令。后 45 室沿用 ScaleNav 官方 HabitatGS-LN 清单。前者水平视场角 88°，后者 69.62°。目标可见性使用投影和遮挡近似，不能保证每个物体在渲染图中都清晰可辨。

| 集合 | 房间 | 任务 | 不同起点 | 同起点不同目标的任务对 | 目标直线受阻且初始直飞无解 |
|---|---:|---:|---:|---:|---:|
| 训练 train | 30 | 3,207 | 2,843 | 364 | 867 |
| 选模 val | 4 | 512 | 433 | 79 | 155 |
| 留出 novel | 4 | 500 | 419 | 81 | 130 |
| 官方 test | 45 | 157 | 147 | 0 | 21 |

PEAR 只从训练候选中在线抽样。BC 另用每个训练房间 20 次特权教师飞行，600 次中 579 次成功，保留 2,764 帧决策样本，含 579 个 STOP。教师可以用网格最短路与目标真值，模型看不到这些字段。只跑 PEAR 或加载已发布的适配器时可跳过示教及相关测试。

```bash
./pear-nav sim cpu env SCALENAV_ROOT=/nav/refs/ScaleNav \
  SCALENAV_NAVMESHES=/nav/data/interior/navmeshes \
  python -m pytest -q -p no:cacheprovider tests --ignore=tests/test_pear_learning.py
./pear-nav torch cpu python -m pytest -q -p no:cacheprovider tests/test_pear_learning.py
```

## 2　运行闭环仿真

在服务器的第一个终端保持以下进程运行。后续训练、评测、云端 GUI 都连接同一个服务，回放文件的离线制作可以单独执行。

```bash
./pear-nav sim "$SIM" python -m aer_pear.simulator --port 8792 --cache 6
```

看到 `Serving 8792` 后，在另一个终端做最小闭环检查。以下策略不看语言和 RGB，在前方受阻或前进三次后停止。完整验证集参考成绩为 55/512，严格受阻且初始直飞无解组为 0/155。

```bash
./pear-nav torch cpu python -m aer_pear.evaluate --panels val --batch 8 \
  --name straight --straight --out /nav/runs/val-forward
```

训练目录必须为空。评测可继续同一配置中断的任务，已有日志保留。变更模型、批量、保护开关或消融设置时应更换输出目录。模型加载和第一次 JAX、Triton 编译需要时间。

## 3　短训、长训与选模

在运行仿真服务后逐条执行以下命令。权重初始化用 Qwen3.8-27B，训练过程更新最后 8 个语言层的 LoRA。PEAR 和 BC 共用视觉塔、冻结主干、适配器结构、运动段、保护逻辑、提示词与两帧窗口。相同 seed 下已对照首步适配器张量。模型权重、随机采样和硬件内核会影响数值，重新训练不保证飞行逐帧一致。

```bash
./pear-nav torch "$ACTOR" python -m aer_pear.train --out /nav/runs/p1 \
  --method pear --batch 4 --draws 4 --groups 1 --history 1 \
  --lr 0.0001 --temp 1.5 --reward progress --easy-steps 12 --steps 48 --validate-every 12 --val-n 24

./pear-nav torch "$ACTOR" python -m aer_pear.train --out /nav/runs/p2 \
  --method pear --batch 4 --draws 4 --groups 1 --history 1 \
  --lr 0.00035 --temp 1.5 --reward progress --easy-steps 12 --steps 144 --validate-every 24 --val-n 24

./pear-nav torch "$ACTOR" python -m aer_pear.train --out /nav/runs/p3 \
  --method pear --batch 4 --draws 4 --groups 1 --history 1 \
  --lr 0.00035 --temp 1.5 --reward progress --easy-steps 12 --steps 96 --anchor 0.2 --validate-every 24 --val-n 24

./pear-nav torch "$ACTOR" python -m aer_pear.train --out /nav/runs/binary \
  --method pear --history 1 --batch 4 --draws 4 \
  --lr 0.0001 --temp 1.25 --reward binary --reason 0 --steps 8 --easy-steps 8 --validate-every 8 --val-n 8

./pear-nav torch "$ACTOR" python -m aer_pear.train --out /nav/runs/native \
  --method pear --history 1 --batch 4 --draws 4 \
  --lr 0.0001 --temp 1.25 --reward binary --reason 12 --steps 8 --easy-steps 8 --validate-every 8 --val-n 8

./pear-nav torch "$ACTOR" python -m aer_pear.train --out /nav/runs/b1 \
  --method bc --batch 4 --bc-batch 12 --history 1 \
  --lr 0.00015 --steps 96 --validate-every 24 --val-n 24

./pear-nav torch "$ACTOR" python -m aer_pear.train --out /nav/runs/b2 \
  --method bc --batch 4 --bc-batch 12 --history 1 \
  --lr 0.00005 --steps 192 --validate-every 48 --val-n 24 --seed 29 --start /nav/runs/b1/step-0096.pt
```

- `p1` 和 `p2` 都从原始模型开始。前 12 次更新用 1,240 条较短、非严格受阻的候选，之后开放全部 3,207 条训练候选。每次从同一初始观测采样 4 条独立轨迹，组内同分就重新抽任务。温度 1.5 只用于训练采样。 `p3` 另加原始动作分布约束。
- `p2` 的计划上限是 144 次。本次第 93 次更新时连续 32 组回报都没有组内差异，触发保护退出。保留 92 次已完成的更新、400 次已记录飞行和第 72 步的最后一次验证。另有 128 次尾部采样没有产生更新。发布脚本遇到相同情形会保存 `stopped.json` 后提前结束，原试验在相同判断处以异常退出。这条失败记录不做补点或外推。
- `binary` 和 `native` 是两个额外的短探针。二者只用模型主动停对位置的二值奖励，比较直接出动作与每轮动作前最多 12 个自由生成 token。各自只有 8 条验证任务，不能和 24 条选模曲线直接比。`native` 仍然使用受约束的 JSON 动作槽。
- `b1` 为同主干 BC。每步均匀抽取 12 个教师决策样本，微批量为 4。`b2` 从 `b1` 的第 96 步接续 192 步，重置优化器，种子改为 29，学习率降到 0.00005。累计 3,456 个训练样本，存在重复抽样。
- `runs/<名称>/config.json` 记录模型结构、任务哈希、选模清单、种子和超参数。`events.jsonl` 记录每次优化与验证。TensorBoard 与日志逐项对照，`step-*.pt` 只含适配器和元数据。最大显存读数为 PyTorch 分配量，不包含同卡仿真服务。

### 训练过程中发生了什么

![24 条验证任务的闭环曲线](docs/media/training.svg)

图中 `PEAR`、`HighLR`、`KL`、`BC` 对应 p1、p2、p3、b1。每一个点都是实际闭环验证。横轴为各自优化器步数，连线只帮助读图。训练耗时从模型载入后到最后一条事件，包含验证。下表的在线飞行含已写入事件的同分组，训练 token 只算有梯度的采样。BC 用离线样本。

| 训练 | 更新 | 在线飞行 | 训练 token | 记录耗时 | 最后一次验证成功 | 该点 SPL |
|---|---:|---:|---:|---:|---:|---:|
| p1 短训 | 48 | 192 | 1,192 | 503 s | 10/24 | 0.382 |
| p2 提高学习率 | 92 | 400 | 2,432 | 738 s | 11/24（第 72 步） | 0.404 |
| p3 提高学习率并加 KL | 96 | 384 | 2,308 | 845 s | 9/24 | 0.331 |
| binary 仅二值奖励 | 8 | 44 | 205 | 104 s | 4/8 | 0.423 |
| native 加短文本 | 8 | 56 | 2,444 | 334 s | 3/8 | 0.375 |
| b1 BC | 96 | — | 1,152 | 407 s | 9/24 | 0.375 |
| b2 BC 续训 | 192 | — | 2,304 | 691 s | 8/24 | 0.332 |

原始 Qwen 在 24 条验证任务上成功 10 条，SPL 为 0.369。p2 的动作熵从前 8 步平均 1.607 降到第 85–92 步平均 0.157，最后一步只剩 0.026。p3 在相同的两个窗口为 1.620 和 1.324，完成了训练，但末次成功数仍少于初始值。**KL 在这次试验中维持了动作多样性，没能证明它改善了导航。** 短文本试验耗时约为直接输出的 3.2 倍，两者训练前后的成功数分别不变。只有 8 条任务且初始策略已不同，不能判断更长推理是否有益。

p1、p2、p3 分别在训练事件中记录了 48、100、96 个不同任务，涉及 23、27、27 个训练房间。27B 权重带来的显存需求很高，记录到的训练峰值分配为 57.13–57.68 GiB。这里的长训是相对短训增加在线更新预算，三组都没有覆盖全部训练候选。没有充分训练到收敛的证据。

### 查原始曲线

[七组原始记录](experiments/learning)包含配置、逐步 JSONL 和 TensorBoard 事件。下列命令验证标量与日志、验证任务 ID 及步数，再绘图。用自己训练的记录时把路径前缀换成 `/nav/runs`。在浏览器打开 [TensorBoard](http://127.0.0.1:6006)，远程服务器可用和 GUI 同样的 SSH 端口转发方式将 6006 映射到本机。

```bash
TB=/nav/src/experiments/learning
./pear-nav torch cpu python -m aer_pear.curves \
  --runs PEAR=$TB/p1 HighLR=$TB/p2 KL=$TB/p3 BC=$TB/b1 \
  --partial HighLR --out /nav/runs/training.svg
./pear-nav torch cpu python -m aer_pear.curves \
  --runs BC2=$TB/b2 --out /nav/tmp/continuation.svg
./pear-nav torch cpu python -m aer_pear.curves \
  --runs Short=$TB/binary Native=$TB/native --out /nav/tmp/probes.svg
./pear-nav torch cpu tensorboard --logdir "$TB" --host 127.0.0.1 --port 6006
```

### 仅用验证房间选模型

两种方法各提交三个**已经更新过**的候选，在同一组 96 条验证任务上先比较成功率，再比较 SPL，同分取命令中较早的候选。包含训练中监控的 24 条，不能当独立测试。随后只对胜出模型在相同 96 条上尝试把 STOP 分数加 0、−1 或 +1，按同一标准选择。校准结果单独报告。

```bash
./pear-nav torch "$ACTOR" python -m aer_pear.select \
  --out /nav/runs/select-pear --calibrate --val-n 96 --batch 4 \
  --candidates /nav/runs/p1/step-0048.pt /nav/runs/p2/step-0072.pt /nav/runs/p3/best.pt
./pear-nav torch "$ACTOR" python -m aer_pear.select \
  --out /nav/runs/select-bc --calibrate --val-n 96 --batch 4 \
  --candidates /nav/runs/b1/step-0096.pt /nav/runs/b2/step-0048.pt /nav/runs/b2/step-0144.pt
```

本次 p3 的 `best.pt` 来自第 48 步。若新训练中它落在第 0 步，请显式换成已更新的第 48 步，以免把基础模型计入已训练候选。若 p2 过早停止而未产生第 72 步，先检查训练和重试日志，更换候选时另记实验。

| 候选 | 96 条中成功 | SPL | 误停 | 超时 |
|---|---:|---:|---:|---:|
| PEAR p1 / 48 | 23 | 0.221 | 39 | 34 |
| **PEAR p2 / 72** | **30** | **0.286** | 16 | 50 |
| PEAR p3 / 48 | 21 | 0.197 | 55 | 20 |
| BC b1 / 96 | 23 | 0.234 | 71 | 2 |
| **BC b2 / 48，累计 144** | **30** | **0.291** | 62 | 4 |
| BC b2 / 144，累计 240 | 26 | 0.256 | 66 | 4 |

六组均无碰撞。训练阶段看起来很接近的模型，在扩大验证到 96 条后排位发生了变化。高学习率版本提前退出，但第 72 步是保存完整且在大验证集胜出的候选。两份胜出权重分别见 [PEAR 适配器](experiments/pear/best.pt)和 [BC 适配器](experiments/bc/best.pt)，每份约 7.4 MiB。它们均需配合 27B 主干使用。

**获选权重实际看过多少数据？** 截到第 72 步，p2 共抽取 74 个任务，完成 296 次在线飞行。去掉同分组后，72 个任务产生梯度，来自 25 个训练房间，含 13 条目标线严格受阻任务、15 条配对任务成员。共训练 1,769 个数字动作 token，PyTorch 分配显存峰值 57.28 GiB。BC 在第 144 步前共抽取 1,728 个教师动作。动作数接近，但在线试错与特权教师的监督方式、交互量、训练耗时均不同。所有统计都可以从[逐步日志](experiments/learning)与重建的任务 ID 核对。

### 用验证记录检验提前停车

两侧同为 30 条成功。把每次决策前的位姿送进语义评分器，PEAR 曾能停对 **56** 条，BC 为 **34** 条。这个差异促使我们检查上一个动作是否因障碍而未走完。只对已经执行过动作 1–7 且模型还要继续飞行的决策做干预。把里程计前移、右移分别取整到厘米后求水平位移。若长度不超过阈值且原始 STOP 概率达到下限，立即停机。

在相同验证清单上各比较关闭规则和 16 组参数。位移上限取 10、30、60、125 cm，概率下限取 0、0.01、0.1、0.3。只按成功数选择，同分先关闭，再选较小位移、较高概率。PEAR 选中 10 cm、概率不限，从 30 条增至 34 条，挽回 7 条也损失 3 条。BC 选中关闭。阈值只看验证数据。此规则可能误把途中遇到的家具当作目标，效果须在留出集单独核对。

```bash
./pear-nav sim cpu python -m aer_pear.stall \
  --pear /nav/runs/select-pear/p2-step-0072 --bc /nav/runs/select-bc/b2-step-0048 \
  --out /nav/runs/stop-validation.json
```

该命令用原始胜出模型的验证记录。自行训练若选出其他版本，换成两份 `selection.json` 中 `winner` 对应的目录。提前停车只能截断已有轨迹，只在触发的那个决策点重算评分。它不查看后续行为，不能取消模型的停车，也不能在碰撞、超时后补发命令。它是离线干预分析，第 4 节还会给三种模型统一加上 10 cm 规则，独立运行新的物理闭环。

STOP 分数校准的结果见 [PEAR 选模记录](experiments/pear/selection.json) 与 [BC 选模记录](experiments/bc/selection.json)。PEAR 的偏置按 0、−1、+1 排列时成功数为 30、28、31，锁定 **+1**。BC 为 30、33、23，锁定 **−1**。只对原始胜出模型做位移规则实验，未与偏置叠加。

## 4　复现比较与统计

### 路线 A　从模型重新飞行

按第 1 节准备数据、启动第 2 节的仿真器。若不重新训练，直接用本仓库的适配器与位移阈值。评测时按房间分组，最大批量为 6。下列评测命令可以共用一张模型卡顺序执行。

```bash
RUN=/nav/runs
CK=/nav/src/experiments
EARLY=$CK/stop-validation.json
./pear-nav torch cpu python -m aer_pear.evaluate --out $RUN/eval-straight --straight --name \
  straight --panels novel test --batch 6
./pear-nav torch "$ACTOR" python -m aer_pear.evaluate --out $RUN/eval-pear --name pear \
  --checkpoint $CK/pear/best.pt --panels novel test --batch 6 --also no_text no_rgb \
  no_guard no_range no_history --paired-ablations --also-stop-bias 1
./pear-nav torch "$ACTOR" python -m aer_pear.evaluate --out $RUN/eval-bc --name bc \
  --checkpoint $CK/bc/best.pt --panels novel test --batch 6 --also base no_text no_rgb \
  --paired-ablations --also-stop-bias -1
./pear-nav torch "$ACTOR" python -m aer_pear.evaluate --name matched-pear \
  --checkpoint $CK/pear/best.pt --panels novel test --batch 6 --stop-cm 10 \
  --also base --out $RUN/match-pear
./pear-nav torch "$ACTOR" python -m aer_pear.evaluate --name matched-bc \
  --checkpoint $CK/bc/best.pt --panels novel test --batch 6 --stop-cm 10 \
  --out $RUN/match-bc
```

使用自己训练的模型时，分别将路径换成 `/nav/runs/select-pear/best.pt` 和 `/nav/runs/select-bc/best.pt`，并设置 `EARLY=/nav/runs/stop-validation.json`。校准参数按自己的验证选择填写，若为 0，省略 `--also-stop-bias`，后续统计将该方法的 `-calibrated` 路径换成原路径。不要把自训与发布适配器的选择文件混用。

- 主结果是没有分数偏置的贪心动作。两个方法均固定前视 RGB、两帧窗口、四向测距、相同的动作段及刹停保护。原始 Qwen 在对应的 `--also base` 运行中将 LoRA 的 B 置零，其他设置不变，完成后恢复原适配器。
- 最后两条额外复跑所有模型，统一对上轮尝试前进且实际水平位移 ≤ 10 cm 的飞机执行 STOP。这是来自 PEAR 验证记录的固定参数。这两条命令的每轮日志内 `selected` 是网络的贪心选择，`code` 是实际下发的动作。报告同时复核两者。
- 完整评测包含 500 条新房间任务和 157 条官方任务。消融固定为 81 对同起点任务的全部 162 条。去掉历史帧后仍有上个动作及其相对位移。去掉测距提示仍有刹停保护，关闭保护仍输入净空。去掉语言替换为不含具体物体的通用指令。去掉 RGB 用同尺寸灰图占位。
- 数值核若因硬件、精度或批量而改变，接近并列的动作可能换序。GUI 是单条推理，和批量评测不保证逐动作一致。正式统计以同批量闭环记录为准。

### 路线 B　不载入模型，复核发布飞行

从零核分可只构建第 1 节的仿真镜像。设置相同的环境变量和有访问权限的 `HF_FILE`，下列步骤只下载协议、标注和网格，跳过 3DGS 场景、模型、示教和在线仿真。已有完整数据与任务清单则直接解压。

[飞行记录](experiments/flights.tar.gz)保存动作、概率、推理耗时、4 Hz 指令与反馈、碰撞时刻、终局评分及哈希。只含完整评测、消融与两份胜出适配器的验证飞行，不含 RGB 和场景文件。先解压到空审计目录，再从验证记录复算位移阈值。

```bash
./pear-nav sim cpu python -m aer_pear.weights pear
PEAR_PREPARE=1 ./pear-nav sim cpu python -m aer_pear.assets source
PEAR_PREPARE=1 PEAR_HF_FILE="$HF_FILE" ./pear-nav sim cpu python -m aer_pear.assets geometry
./pear-nav sim cpu python -m aer_pear.tasks --workers 8

RUN=/nav/runs/audit
EARLY=/nav/runs/stop-validation.json
./pear-nav sim cpu mkdir -p "$RUN"
./pear-nav sim cpu tar -xzf /nav/src/experiments/flights.tar.gz -C "$RUN"
./pear-nav sim cpu python -m aer_pear.stall --pear $RUN/select-pear/p2-step-0072 --bc \
  $RUN/select-bc/b2-step-0048 --out /nav/runs/stop-validation.json
```

### 两条路线共用的计分命令

在同一终端继续。输出写入数据盘 `runs`。如需在另一终端操作，保留上述 `RUN` 和 `EARLY` 的值。

```bash
./pear-nav sim cpu python -m aer_pear.report --tasks /nav/runs/tasks.json --panels novel \
  test --runs pear=$RUN/eval-pear bc=$RUN/eval-bc qwen=$RUN/eval-bc-base \
  straight=$RUN/eval-straight --out /nav/runs/standard.json
./pear-nav sim cpu python -m aer_pear.report --tasks /nav/runs/tasks.json --panels novel \
  test --runs pear=$RUN/eval-pear-calibrated bc=$RUN/eval-bc-calibrated --out \
  /nav/runs/calibrated.json
./pear-nav sim cpu python -m aer_pear.report --tasks /nav/runs/tasks.json --panels novel \
  test --runs pear=$RUN/match-pear bc=$RUN/match-bc qwen=$RUN/match-pear-base \
  --out /nav/runs/matched.json
./pear-nav sim cpu python -m aer_pear.report --tasks /nav/runs/tasks.json --panels novel \
  test --runs pear=$RUN/match-pear bc=$RUN/eval-bc-calibrated \
  --out /nav/runs/exploratory.json
./pear-nav sim cpu python -m aer_pear.report --tasks /nav/runs/tasks.json --panels novel \
  test --pairs-only --runs pear=$RUN/eval-pear bc=$RUN/eval-bc qwen=$RUN/eval-bc-base \
  no_text=$RUN/eval-pear-no_text no_rgb=$RUN/eval-pear-no_rgb \
  no_guard=$RUN/eval-pear-no_guard no_range=$RUN/eval-pear-no_range \
  no_history=$RUN/eval-pear-no_history bc_no_text=$RUN/eval-bc-no_text \
  bc_no_rgb=$RUN/eval-bc-no_rgb --out /nav/runs/pairs.json
./pear-nav sim cpu python -m aer_pear.stall --pear $RUN/eval-pear --bc $RUN/eval-bc \
  --frozen $EARLY --out /nav/runs/stop.json
./pear-nav sim cpu python -m aer_pear.arrival --replay --tasks /nav/runs/tasks.json --runs \
  pear=$RUN/eval-pear bc=$RUN/eval-bc qwen=$RUN/eval-bc-base straight=$RUN/eval-straight \
  pear_bias=$RUN/eval-pear-calibrated bc_bias=$RUN/eval-bc-calibrated --out \
  /nav/runs/arrival.json
./pear-nav sim cpu python -m aer_pear.outcomes --standard /nav/runs/standard.json --arrival \
  /nav/runs/arrival.json --out /nav/runs/outcomes.svg
```

[标准统计](experiments/standard.json) 会拒绝漏任务、混入权重、任务清单不一致、同起点首图不同或评分与终止原因矛盾的记录。按房间的成功次数在 `by_room`，按任务类型的分数在 `by_mode`。[停车归因](experiments/arrival.json) 用语义标注检查每个决策点。加 `--replay` 时只读取每轮动作编号作为控制输入，从初始状态用 CPU 重算四向测距、制动、位移指令、500 Hz 轨迹和首次接触，逐拍比对位姿与命令，并核对终局。它不重新生成模型输出。原始日志带有计时，复跑模型不会重现相同的日志哈希。

单独查看[统一位移规则](experiments/matched.json)、[同起点消融](experiments/pairs.json)、[STOP 偏置](experiments/calibrated.json)、[位移阈值](experiments/stop-validation.json) 与[提前停车干预](experiments/stop.json)。统计只在相同 ID、相同输入图像哈希之间配对。区间是按房间整组重采样 20,000 次的 95% 百分位区间，种子 231，任务等权。它不包含不同训练种子的变化。

下面三条命令可继续重放统一停车、输入消融和选模记录。三组分别有 1,971、1,134、192 次飞行。加上前面的 3,942 次，合计 **7,239 次飞行**，其中同一条任务会对应多种设置。路线 A 需另备选模飞行并替换目录，路线 B 已含全部三组。输出在数据盘的 `tmp`，可在输出 JSON 中检查 `physics_replayed`。

```bash
./pear-nav sim cpu python -m aer_pear.arrival --replay --tasks /nav/runs/tasks.json --runs \
  pear=$RUN/match-pear \
  bc=$RUN/match-bc qwen=$RUN/match-pear-base \
  --out /nav/tmp/checked-matched.json
./pear-nav sim cpu python -m aer_pear.arrival --replay --tasks /nav/runs/tasks.json --runs \
  no_guard=$RUN/eval-pear-no_guard no_text=$RUN/eval-pear-no_text \
  no_rgb=$RUN/eval-pear-no_rgb no_history=$RUN/eval-pear-no_history no_range=$RUN/eval-pear-no_range \
  bc_no_text=$RUN/eval-bc-no_text bc_no_rgb=$RUN/eval-bc-no_rgb \
  --out /nav/tmp/checked-pairs.json
./pear-nav sim cpu python -m aer_pear.arrival --replay --tasks /nav/runs/tasks.json --runs \
  pear=$RUN/select-pear/p2-step-0072 \
  bc=$RUN/select-bc/b2-step-0048 \
  --out /nav/tmp/checked-val.json
```

## 5　云端推理与本地 GUI

保留第 2 节的仿真服务。等自己的训练或批量评测完成，并确认 GPU 空闲。云端接口只监听回环地址，在服务器的第二个终端加载发布适配器。

```bash
./pear-nav torch "$ACTOR" python -m aer_pear.serve \
  --checkpoint /nav/src/experiments/pear/best.pt
```

不带 `--checkpoint` 会加载原始 Qwen。比较 BC 时，把适配器路径中的 `pear` 改成 `bc`。可选 `--stop-bias` 后接对应方法验证得到的数值，或者用 `--early /nav/src/experiments/stop-validation.json` 开启位移规则。单独使用 `--stop-cm 10` 可以给任意模型加相同的 10 cm 规则。三个选项互斥。位移规则触发时，界面标明提前停车，概率条仍展示模型给出的原始分布。服务就绪时显示 `Serving 8791`。在本地 Linux 机器，同样检出此分支。将 `flight-server` 换成自己配置的 SSH 主机别名，在两个本地终端分别运行隧道和 GUI。

```bash
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=25 \
  -L 127.0.0.1:8791:127.0.0.1:8791 flight-server
```

```bash
docker build -f docker/gui.Dockerfile -t aer-pear:gui aer_pear/
docker run --rm --network host --read-only --cap-drop=ALL \
  --security-opt=no-new-privileges aer-pear:gui
```

用浏览器打开 [本地飞控台](http://127.0.0.1:8790/)。界面和 SSH 隧道不需要本地模型、GPU 或场景副本。请勿把 8790、8791、8792 暴露到公网。

1. 用数据划分、任务类型或 ID 找到一个场景，点击「载入任务」。首帧较慢时等候场景加载。
2. 「模型单步」会发起一次云端决策，执行一个动作段。右侧显示十类动作的概率，也可以点选动作手动飞行。手动动作没有模型概率。点击「自主飞行」进入连续决策。
3. 上方时间轴控制本轮回放，可暂停、逐帧查看。下方时间轴回看历史决策。回到当前终帧再继续发指令。机体位置和速度用世界系，角速度用机体系，正偏航向左，控制动作的正转角向右。
4. 浏览器收到整段数据后按仿真时间播放，约 16 帧/秒。相机与模型输入一样做了稳定处理。姿态仪、转速、速度和推力来自 500 Hz 物理重放。网络和推理耗时会使整次操作长于飞行时间。画面中的中间帧只供回看。
5. 若断线，重新载入任务恢复会话。GUI 不自动重发可能已执行的动作。服务将保留最近的 32 个活跃 GUI 会话。

![云端策略和本地飞控台](docs/media/console.png)

### 测一次完整 GUI 往返

本机实测通过 SSH 连到服务器的 `Qwen3.8-27B · PEAR / 72`，先在浏览器执行首个任务的第一轮，再用下方命令依次跑第 6 节的 8 个任务。仿真器同时服务一组批量评测。单任务模式共发出 36 次决策，动作序列、仿真时长、最终成败与影片的 PEAR 侧逐条一致。样本为人工挑选，不能代表部署时延分布。

| 计时范围 | P50 | P95 |
|---|---:|---:|
| 云端单次策略决策 | 251 ms | 262 ms |
| 本地发出请求到收到完整回复，含模型决策、仿真排队、渲染与 SSH 传输 | 607 ms | 1,350 ms |

[实测明细](experiments/gui.json)含全部 36 次请求和 8 次重置，按向上取整的百分位名次计算。表中不含重置、浏览器播放或首轮编译。等待模型的时间不会推进仿真时钟。观测按一个运动段更新一次，**不能用 251 ms 推断实机能以 4 Hz 闭环飞行**。服务器没有安装可选的 `causal_conv1d`，使用 PyTorch 后备实现。

保持 GUI、SSH 和两个云端容器运行，在本地第三个终端执行以下命令。输出 JSON 到标准输出。

```bash
docker run --rm --network host --read-only --cap-drop=ALL \
  --security-opt=no-new-privileges aer-pear:gui --measure \
  0034_839886-pear-0030 \
  0121_840013-pear-0012 \
  0121_840013-pear-0013 \
  0206_840163-pear-0022 \
  0206_840163-pear-0023 \
  0405_840145-pear-0003 \
  0085_839946-object_scale_v3__v02_gpu0__seg_00003 \
  0153_840064-base_mixed_v4__seg_00000
```

## 6　复刻仪表回放

视频采用左右同任务对照。画面顶部标出运动段和 STOP 概率，下方对比姿态指令与实测角度、指令推力与四旋翼合力，同时给出世界位置、速度、机体角速度、四路转速、净空和动作耗时。视频的四向净空每个 4 Hz 指令周期更新一次，终帧显示终点读数。GUI 按每个显示帧重算，策略只在决策时观察。双摇杆表示偏航速率与推力偏差、横滚与俯仰指令。小地图和目标距离用于事后分析。批决策耗时表示该轮整个批次，不能当作单条独占 GPU 的耗时。

- 默认影片的相机刚性绑定机体，便于看清起步俯仰和制动反向倾斜。若要检查策略看到的稳定视角，在渲染阶段追加 `--camera stabilized`。
- 录制从初始状态重新积分，核对每个 4 Hz 边界、首次接触子步、飞行时长和终局分数，再按 48 fps 对齐两条时间轴。先结束的一侧停在终态，片段末尾保留 1 秒定格。GIF 仅抽帧预览。视频没有压缩物理时间，也没有插入模型和网络等待。

### 在视频里看什么

[八段原速对照](docs/media/flight.mp4)按画面能否看清、目标类型和结果选取，覆盖 6 个房间。左为 PEAR、右为 BC，均使用未经校准的原始决策。下表是片段起始秒数和停下时 ScaleNav 评分胶囊到目标轮廓的距离，单位米。此处成功阈值为 1.25 m。表里最后一项是 `near` 任务。样例由人工挑选，成功率请看完整评测。

| 起始秒 | 场景与任务 | PEAR | BC | 可核对的现象 |
|---:|---|---:|---:|---|
| 0.00 | 0034 椅子 | **1.01** | 5.31 | 立柱遮挡，PEAR 分段转向继续接近 |
| 16.50 | 0121 墙上的画 | **0.65** | 3.34 | 从柜台左侧接近 |
| 32.50 | 0121 摆件 | 1.37 | **0.88** | 与上一段同起点，换目标后向右，BC 停得更准 |
| 41.50 | 0206 健身器械 | **0.63** | **0.39** | 同画面换目标的第一条，朝器械靠近 |
| 49.75 | 0206 沙发 | **1.04** | **1.01** | 与上一段均无左右提示，双方都能随指令改变路线 |
| 58.00 | 0405 右边的盆栽 | **0.97** | 2.00 | 指令包含右侧提示 |
| 66.75 | 0085 置物架 | **1.03** | 1.93 | 官方任务，绕过沙发 |
| 75.00 | 0153 门附近 | 2.46 | **1.24** | 官方任务，BC 在门边停对 |

[单独看错过停车](docs/media/missed.mp4)。在 `0034_839886-pear-0071` 中，BC 在第 5 秒停对。PEAR 在 5.00、7.25、10.00、12.25 秒都有合法停车机会，随后离开目标区并耗尽预算。注意观察画面上方的 STOP 概率和地图上的目标轮廓。

### 同一套 PEAR，改停车能挽回什么

[两次成功翻转的对照视频](docs/media/stopping.mp4)。两侧使用相同的 PEAR 适配器，左侧保留网络原始决策，右侧加 10 cm 规则。每一对在干预前所有 4 Hz 边界位姿逐个相等。屏幕上的概率是原始网络分布，规则停车时保留模型原本的 STOP 概率。

| 视频起点 | 目标 | 原始策略 | 加规则 |
|---|---|---|---|
| 0 秒 | 健身房的桌子 | 在附近耗尽 25 秒，未发 STOP | 10.5 秒时离桌子 0.52 m，规则停车成功。模型 STOP 概率仅 0.28% |
| 26 秒 | 陈列室的盆栽 | 绕过柜台，到 0.91 m 主动停车 | 4.5 秒时在柜台旁误停，离盆栽仍有 2.74 m |

### 重新渲染

需要完整场景、任务、PEAR 源码和第 4 节的原始飞行记录。使用同一个 `RUN`。这一步不加载 27B 权重。先用一张空闲 GPU 渲染，再用 CPU 编码并逐帧检查时间戳。使用 Bash 数组，整段在同一个终端执行。

```bash
IDS=(
  0034_839886-pear-0030
  0121_840013-pear-0012
  0121_840013-pear-0013
  0206_840163-pear-0022
  0206_840163-pear-0023
  0405_840145-pear-0003
  0085_839946-object_scale_v3__v02_gpu0__seg_00003
  0153_840064-base_mixed_v4__seg_00000
)
PAIR=(--pear "$RUN/eval-pear" --bc "$RUN/eval-bc" --work /nav/runs/frames)
TITLES=(--pear-label 'PEAR 27B' --bc-label 'BC 27B')
./pear-nav sim "$SIM" python -m aer_pear.movie render "${PAIR[@]}" --ids "${IDS[@]}"
./pear-nav torch cpu python -m aer_pear.movie encode "${PAIR[@]}" --ids "${IDS[@]}" \
  "${TITLES[@]}" --output /nav/runs/flight.mp4 --gif /nav/runs/preview.gif
./pear-nav sim "$SIM" python -m aer_pear.movie render "${PAIR[@]}" --ids 0034_839886-pear-0071
./pear-nav torch cpu python -m aer_pear.movie encode "${PAIR[@]}" --ids 0034_839886-pear-0071 \
  "${TITLES[@]}" --output /nav/runs/missed.mp4

EFFECT=(--pear "$RUN/eval-pear" --bc "$RUN/match-pear" --work /nav/runs/frames
        --ids 0206_840163-pear-0043 0121_840013-pear-0075)
./pear-nav sim "$SIM" python -m aer_pear.movie render "${EFFECT[@]}"
./pear-nav torch cpu python -m aer_pear.movie encode "${EFFECT[@]}" \
  --output /nav/runs/stopping.mp4 --pear-label PEAR --bc-label PEAR
```

可用任意在两侧都有完整记录的任务 ID 替换 `IDS`。中间帧写到数据盘的 `runs/frames`。若重新评测或更换相机，请先重新执行渲染，编码器会检查原飞行记录哈希。

## 7　复现范围和下一轮实验

- **代码与数据。** 服务器上准备完整示教后，仿真侧 96 项测试、学习侧 35 项测试通过。本地新构建镜像在空目录重取协议、标注与网格，重建 4,376 条任务并得到同一 SHA-256。学习测试全部通过，仿真侧通过 95 项，唯一跳过的检查需要完整的 BC 示教图像。公开仓库只保存获选适配器、选择依据、训练曲线和复算结果所需的飞行记录。
- **发布物核验。** 7,239 次飞行记录分成 18 组，压缩包 SHA-256 为 `4cb312cf1b9295a3728cffb1b01fce6713e62663e779a0fb2384bf6534ef601e`。本地按第 4 节对全部飞行完成 CPU 物理复算。重新计分后，8 份 JSON 与服务器生成的同名文件逐字节相同，重新生成的到达图与训练图也一致。[校验清单](experiments/SHA256SUMS)覆盖适配器、日志、统计和媒体。
- **复现实验的边界。** 训练每种设置仅跑了一个种子，最多只有 30 个候选训练房间，入选的在线权重只用过其中 25 个。完整权重的推理、训练靠服务器镜像运行。本地公开 Dockerfile 的 CPU 核分可以复查动作和飞行，不能用来证明多模态前向、梯度和新一轮 GPU 采样逐位一致。
- **先补最薄弱的目标辨认。** 固定机位与初始朝向，同时采样两个无方位词目标的在线轨迹，用每个目标自己的成功区计分。增加“停在另一个目标旁”的失败统计。在新的留出房间里同时报双成功率、单条成功率和机心距离，优先解决指令交换后仍停在同一处的问题。
- **分开训练绕行与停车。** 保持飞控和安全保护固定，在训练房间收集“真实目标前受阻”和“无关家具前受阻”两类外观相近的决策，训练独立停车判别并只用验证室校准。至少用三个训练种子，同时比较原始 Qwen、同主干 BC 和在线 PEAR，保留相同停车策略及独立校准两种对照。
- **部署之前。** 先确认新场景上的收益，再考虑把动作分布蒸馏给小模型，按同一组任务比较端到端延迟和性能。当前仿真在等待云端决策时暂停。迁移到连续运行的飞行器之前，还需要验证延迟、丢包、测距误差、动态障碍和紧急制动。
