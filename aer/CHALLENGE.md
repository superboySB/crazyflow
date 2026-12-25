# 两次绕障后，还能找到指定的门吗？

[离线交互回放](../reports/flight.html) · [四组完整飞行](assets/slalom.mp4) · [逐项数据、权重校验值与配对统计](assets/challenge.json) · [安装环境](SETUP.md)

[![同一间房，红门和蓝门指令下的两条实际轨迹](assets/slalom.gif)](assets/slalom.mp4)

先看 4 号房。第一道柜子把飞机逼到一侧，第二道把它逼回另一侧。两扇门都出现后，红、蓝指令才需要不同动作。下载仓库后直接用浏览器打开 `reports/flight.html`，选房间、切换目标，按空格播放，按方向键逐帧查看。俯视图叠加了本版 Tiny JEPA、原版单柜 JEPA（HT0）和本版同规模 BC 的轨迹。虚线是之后的路径，俯视图和终点都只供回看。交互页按决策位姿重渲染 96 × 64 RGB，视频用同一视场高清重渲染。

四个房间按第一柜左右和红门左右的四种组合各取首例，编号 0、1、4、7。每间从同一状态执行两条指令。页面右下角的成绩覆盖该组全部 512 间房。

[查看后续的六类未见布局、查重和同类新房间对照](GENERALIZATION.md)

## 先复现一条飞行

按 [SETUP.md](SETUP.md) 前三节安装环境、获取固定版本源码。运行已有指令可省略 `--siglip`。以下命令都从仓库根目录执行，`AER` 指向数据盘。单机推理可用 CPU。

```bash
export CHALLENGE="$AER/runs/challenge"
mkdir -p "$CHALLENGE"
python -m aer.fly --text aer/assets/prompts.pt --checkpoint aer/assets/slalom-tiny.pt \
  --layout slalom --split final --room 4 --instruction 'fly to the blue door' \
  --out "$CHALLENGE/room4-blue.mp4"

python -m aer.pilot --text aer/assets/prompts.pt --checkpoint aer/assets/slalom-micro.pt \
  --export "$CHALLENGE/micro.pt" --device cpu --benchmark --iterations 1000
```

单机复测中，蓝门前悬停 10 帧并停止，模拟用时 6.35 秒，终点误差 0.029 米。改成 `fly to the red door` 可对照另一条指令。复现批评测时，`--count` 必须相同。验证用 512，正式测试用 1024。对单柜采样器，改变批量会改变具体房间。

| 发布模型 | 训练参数 | 飞行参数 | 单线程 CPU 中位数 / P95 |
|---|---:|---:|---:|
| [Tiny JEPA](assets/slalom-tiny.pt) · [匹配 BC](assets/slalom-tiny-bc.pt) | 1,465,614 | 1,343,866 | 1.83 / 1.85 ms |
| [Micro JEPA](assets/slalom-micro.pt) · [匹配 BC](assets/slalom-micro-bc.pt) | 334,574 | 303,386 | 1.22 / 1.24 ms |
| [高柜专项 Tiny JEPA](assets/slalom-loft.pt) · [匹配 BC](assets/slalom-loft-bc.pt) | 1,465,614 | 1,343,866 | 同一网络结构，未单独计时 |

训练列和计时对应 JEPA。BC 训练参数等于飞行参数。主模型和 Micro 导出时分别移除 121,748 和 31,188 个动力学预测参数。单线程计时从内存 RGB 和机载状态到 CPU 取得全部输出，预热 50 次，测量 1,000 次，不含渲染、模拟或语言编码。Micro 的相机由 517,169 降到 191,025 个参数，切向量头由 615,936 降到 52,928。16 条冻结 SigLIP 指令共 48 KiB，任意新指令另需 110,271,744 参数的文本塔做一次编码。

## 飞机能看到什么

策略每步接收一帧前视 RGB、机载高度和速度、姿态、机体角速度、上一次控制量和指令特征。速度和姿态由仿真状态构造。没有水平位置、深度、ToF、航点、目标坐标或地图输入。每 50 ms 直接给 Crazyflow `Control.attitude` 发出滚转、俯仰、偏航角和总推力。没有图像历史缓存或在线规划器。

使用 [Open Solved JEPA](https://github.com/vanwayplus/open_solved_jepa) 的居中切向量头、SpatialSoftmax 和 CKA 组件，以及 SADL 动作头。训练时从同一仿真状态施加两种动作，各持续 0.2 秒。模型同时预测两个潜在终点及其差值。实际施加的动作作为预测条件，上一步动作不进入两个潜在端点。BC 使用相同在线网络、示教、窗口索引、训练步数和扰动分布。JEPA 还要计算额外动作分支，训练耗时和逐像素增广随机数不完全相同。直接关掉分支预测损失的对照保留额外计算。详细接口见[单柜手册](README.md)。

飞行最长 8.5 秒。连续 10 帧停止概率至少 0.5，且这 10 帧水平误差均小于 0.45 m、高度误差小于 0.28 m、速度低于 0.35 m，才判成功。先碰撞就判撞，提出停止但未满足悬停判误停，其余未完成判超时。`opposite` 只检查误停终帧是否接近对门且速度足够低。

- `slalom` 的两个高柜各接一侧墙并越过中线。柜顶空隙最多 20 cm，机体直径 21 cm。红蓝两条直线都被阻挡。
- `parallel` 只镜像后柜，让两柜靠同侧墙。门、前柜、初态、指令不动。需要根据实际画面决定是否再次换侧。
- `mixed` 包含空房、低柜、居中和偏置高柜。`tall` 专测居中高柜。`hard`、`confirm` 和 `repeat` 使用独立随机种子。难单柜前墙距离参数为 6.35 至 6.90 m，高柜高 2.13 至 2.27 m。难双柜前墙再远 0.45 m，两柜各向中线多伸 0.11 m，扩大起始偏移和偏航范围。
- `stack` 在正常条件上叠加 50 ms 相机延迟、固定曝光 ±20%、通道增益 ±10%、黑电平 ±8、像素高斯噪声标准差 6，以及机载估计偏差和白噪声。每间房的两条指令共用随机扰动。这些是合成误差，详见 [stress.py](stress.py)。

## 结果与限制

### 第一轮，双柜控制和侧向净距

`final` 和 `hard` 在确定主模型配置后启用。表中每格为种子 0 在 1,024 条飞行中的成功次数，斜杠分隔正常 / 叠加扰动。Tiny、Micro 和对应 BC 使用配套发布权重。原版只学习过单柜，这行衡量任务迁移难度。

| 布局 | 原版 Tiny | Tiny JEPA | Tiny BC | Micro JEPA | Micro BC |
|---|---:|---:|---:|---:|---:|
| final 单柜混合 | 982 / 703 | 1017 / 1012 | 1021 / 1016 | 1018 / 1015 | 995 / 972 |
| final 交错双柜 | 24 / 38 | 1024 / 1024 | 1024 / 1024 | 1024 / 1023 | 1024 / 1022 |
| final 同侧双柜 | 564 / 387 | 1024 / 1024 | 1024 / 1023 | 1024 / 1019 | 1024 / 1021 |
| hard 单柜混合 | 788 / 480 | 992 / 968 | 948 / 938 | 980 / 958 | 942 / 925 |
| hard 交错双柜 | 7 / 7 | 1024 / 1021 | 1024 / 1020 | 1024 / 1015 | 1024 / 1018 |
| hard 同侧双柜 | 455 / 290 | 1024 / 1020 | 1024 / 1022 | 1019 / 1018 | 1024 / 1024 |

- **能否走完整条 S 形路线**　500 Hz 重积分 `final` 正常交错双柜，1,024 条轨迹全部按顺序从两柜侧面通过，最大状态重放误差为零。扣掉 10.5 cm 机体半径后，离柜净距最小 21.3 cm，中位 33.7 cm。
- **是否看柜子**　仅隐藏前柜、保留碰撞体，交错布局撞 992 次。仅隐藏后柜撞 820 次。镜像后柜改成同侧，相同两项为 74 和 277 次。保持画面并交换红蓝指令，交错布局原目标成功 0 次，1,024 个误停终帧都在对门附近。
- **JEPA 对 BC**　种子 0 的 `hard` 混合单柜，两种观测合计多成功 74 次，差 3.61 个百分点。把同一房间的两条指令和两种观测打包重采样 10,000 次，95% 百分位区间为 +2.10 至 +5.18。其他两个训练种子只多成功 7、7 次。固定权重的房间区间不能覆盖训练随机性。
- **三种子复核**　`hard` 混合单柜 JEPA 为 5,839/6,144，BC 为 5,751/6,144，碰撞分别为 66 与 2。`final` 混合单柜分别为 6,068 与 6,117 次成功。`hard` 两类双柜则为 12,260/12,288 与 12,255/12,288。双柜成绩接近，单柜的成功率与碰撞率要一起看。

### 第二轮，高柜遮挡

种子 0 在 `hard` 正常混合单柜的 26 个误停均发生在正前方高柜，终帧接近另一扇门。为此给两种方法补充 10,143 条配对示教，使用两套观察高度。`high` 先升至约 2.19 m，`loft` 约 2.43 m，前进的高度门槛分别为 2.06 和 2.30 m。两组只取双方都完成的房间和指令，核验初态一致，继续训练 6,000 步。

先在 `confirm` 上比较。普通验证损失对两套 `loft` 都选中第 1 步。查看末步后发现，JEPA 在正前方高柜正常 / 扰动下达到 952 / 937，BC 达到 971 / 940。随后固定使用第 6,000 步，换 `repeat` 的独立房间做三种子检验。专项权重均发布末步。`confirm` 属于探索记录。

| repeat 三种子，正常和扰动合计 | 高柜成功 / 6,144 | 高柜碰撞 | 混合单柜成功 / 6,144 | 双柜成功 / 12,288 |
|---|---:|---:|---:|---:|
| Tiny JEPA 两阶段 | 5,110 (83.17%) | 220 | 5,833 | 12,266 |
| Tiny BC 两阶段 | 4,794 (78.03%) | 6 | 5,763 | 12,261 |
| Tiny JEPA 高柜专项 | 5,464 (88.93%) | 116 | 5,930 | 12,270 |
| Tiny BC 高柜专项 | 5,863 (95.43%) | 1 | 6,015 | 12,253 |

**在原时限内，专项 BC 表现更好。** 同样提高观察高度，两种模型都获益，BC 改善更大。专项 JEPA 的三次训练在高柜上各撞 0、6、110 次，说明只看发布种子会低估风险。双柜仍接近饱和。三个种子重复使用相同测试房间，各行分母是飞行数。

### 消融如何读

| 只看同一对照内的变化 | 实测结果 |
|---|---|
| 保留动作分支计算，令预测损失系数为零 | 同样从头训练 24,000 步，`hard` 混合单柜由 1,831/2,048 降至 1,683/2,048，匹配 BC 为 1,797/2,048。关闭的是双分支项，其他 JEPA 损失仍在。 |
| 收紧训练停止标签 | 只将训练位置、高度和速度阈值缩至 78%，六组验证误停由 84 降至 13，成功由 2,984 升至 3,056。 |
| 纠偏再训练 | 额外收集 12,240 条无碰撞轨迹，六组验证成功 3,053，碰撞由 3 升至 6。 |
| 分支训练时一半样本隐藏机载状态 | 2,048 对纯视觉分支的匹配率从 91.60% 升到 99.85%，预测相对直接复制的误差降幅从 4.11% 升到 83.39%。`hard` 闭环成功由 6,049 降至 6,036，预测分数和飞行表现没有同步提高。 |

### 第三轮，绕过柜子后重新找门

在 `repeat` 高柜测试里，降到十分之一的辅助损失使高柜成功数从 5,464 降到 5,408，碰撞数从 116 降到 101。关掉微调阶段的全部 JEPA 辅助损失后分别为 5,394 和 100。两项消融都从同一批 `tuned` 权重开始。直接用 BC 从头训练见上表。

对碰撞最集中的种子 2，按 500 Hz 复算第一次接触。110 次碰撞中有 102 次已越过柜子后撞上目标反侧的墙，另 6 次撞端墙，仅 2 次撞柜。正常和扰动下的碰撞控制时刻中位数为 7.1 秒与 7.0 秒。

新增 6,117 条出柜纠偏示教。从刚刚越过柜体、仍有横向速度的姿态开始，配对指令要求飞机找近侧或对侧的门。`exit` 与 `loft` 均从 `tuned` 出发，各训练 6,000 步。额外示教改变了训练分布，控制步数和在线结构不变。使用另一次独立抽样 `repeat --index 1`，仍在原始起点开始飞行。发布[纠偏 JEPA](assets/slalom-exit.pt) 和[纠偏 BC](assets/slalom-exit-bc.pt) 的种子 0 末步权重。

| 高柜三种子，6,144 次 | 8.5 秒成功 | 碰撞 | 误停 | 超时 | 允许 12 秒的成功数 |
|---|---:|---:|---:|---:|---:|
| 专项 JEPA | 5,462 | 102 | 435 | 145 | 5,576 |
| 纠偏 JEPA | 5,660 | 51 | 29 | 404 | 6,056 |
| 专项 BC | 5,903 | 1 | 234 | 6 | 5,908 |
| 纠偏 BC | 5,927 | 0 | 212 | 5 | 5,930 |

纠偏后，JEPA 超时的 404 次里有 396 次在额外时间内完成，5 次撞击、1 次误停、2 次继续超时。12 秒诊断与原 8.5 秒实测的前 170 步动作和状态逐项相同。时限延长一项是在查看超时后增加的，原始成绩全部保留。

### 新房间复核，时限会改变结论

![高柜时限曲线](assets/deadline.svg)

固定训练后的权重，用 `repeat --index 2` 再抽房间，最长 240 步。每 0.5 秒按已发生的终止事件计分，未结束的统一记为超时。高柜、混合单柜各含 512 间房，每间两条指令、两种观测，每种方法三个训练种子。双柜加上两种摆法，分母翻倍。

| 纠偏策略 | JEPA 成功 | BC 成功 | JEPA 碰撞 | BC 碰撞 |
|---|---:|---:|---:|---:|
| 正面高柜，8.5 秒 | 5,672 / 6,144 | 5,950 / 6,144 | 61 | 0 |
| 正面高柜，10 秒 | 6,039 / 6,144 | 5,956 / 6,144 | 61 | 0 |
| 正面高柜，12 秒 | 6,054 / 6,144 | 5,956 / 6,144 | 62 | 0 |
| 混合单柜，8.5 秒 | 6,011 / 6,144 | 6,047 / 6,144 | 10 | 0 |
| 混合单柜，12 秒 | 6,127 / 6,144 | 6,065 / 6,144 | 10 | 0 |
| 双柜，8.5 秒 | 12,257 / 12,288 | 12,275 / 12,288 | 18 | 8 |
| 双柜，12 秒 | 12,262 / 12,288 | 12,277 / 12,288 | 18 | 8 |

12 秒高柜测试中，JEPA 有 28 次误停，BC 有 188 次，均无超时。JEPA 比 BC 多成功 98 次，但多撞 62 次。三个种子的成功次数差依次为 +81、+11、+6。以房间为单位重采样，固定三个种子，成功率差为 +1.60 个百分点，95% 区间 +0.96 至 +2.28。原时限下则为 −4.52 个百分点，95% 区间 −5.62 至 −3.45。**若把碰撞作为首要约束，当前结果支持选择 BC。**

## 如何复现

### 跑现成权重、统计和回放

先完成本页开头的环境和变量设置。批量仿真要用 CUDA 和可用的 Crazyflow CPU 环境。默认使用进程内仿真。分开的环境可先在 CPU 侧运行 `python -m aer.bridge --port 28104`，再在训练侧 `export PORT=28104`。手写 `aer.evaluate` 命令也需加上 `--port "$PORT"`。

```bash
bash aer/challenge.sh validate aer/assets/slalom-{tiny,micro}.pt
bash aer/challenge.sh test aer/assets/{tiny-fork,slalom-tiny,slalom-tiny-bc,slalom-micro,slalom-micro-bc}.pt
bash aer/challenge.sh repeat aer/assets/slalom-{tiny,tiny-bc,loft,loft-bc}.pt
bash aer/challenge.sh followup aer/assets/slalom-{exit,exit-bc,loft,loft-bc}.pt

D="$CHALLENGE/test"
python -m aer.paired \
  --a "$D"/assets-slalom-tiny-hard-{normal,stack}-mixed.npz \
  --b "$D"/assets-slalom-tiny-bc-hard-{normal,stack}-mixed.npz
python -m aer.paired \
  --a "$D"/assets-slalom-tiny-final-{normal,stack}-{slalom,parallel}.npz \
  --b "$D"/assets-slalom-tiny-bc-final-{normal,stack}-{slalom,parallel}.npz

MAIN="$D/assets-slalom-tiny-final-normal-slalom.npz"
python -m aer.audit "$MAIN"
python -m aer.report --flight "$MAIN" --pairs 0 1 4 7 --camera --device cuda \
  --before "$D/assets-tiny-fork-final-normal-slalom.npz" \
  --bc "$D/assets-slalom-tiny-bc-final-normal-slalom.npz" --out "$CHALLENGE/flight.html"
python -m aer.movie --flight "$MAIN" --pairs 0 1 4 7 --device cuda --out "$CHALLENGE/slalom.mp4"
python -m aer.evaluate aer/assets/slalom-tiny.pt --text aer/assets/prompts.pt \
  --split final --count 1024 --layout slalom parallel --modes hide_back hide_front swap \
  --out "$CHALLENGE/interventions"
```

`aer.paired` 输出第一组减第二组的百分点差。单柜与双柜的房间不同，需分开调用。报告的 `both` 指同房间的红、蓝任务均成功。`all_success_rooms_a` 还要求这一间房在传入的每一种布局和观测条件中全部成功。

### 从空目录训练

用未包含训练数据的 `CHALLENGE` 目录。原始轨迹、训练中间产物和日志留在该目录。训练时从几何与状态按需生成图像。高柜专项数据仅在第三阶段需要。

```bash
bash aer/challenge.sh data
bash aer/challenge.sh train initial initial-bc tuned tuned-bc
bash aer/challenge.sh train initial-micro initial-micro-bc tuned-micro tuned-micro-bc
bash aer/challenge.sh validate "$CHALLENGE"/{tuned,tuned-bc,tuned-micro,tuned-micro-bc}/best.pt
bash aer/challenge.sh test "$CHALLENGE"/{tuned,tuned-bc,tuned-micro,tuned-micro-bc}/best.pt

bash aer/challenge.sh screen
bash aer/challenge.sh exits
bash aer/challenge.sh train high high-bc loft loft-bc weak off exit exit-bc
bash aer/challenge.sh confirm "$CHALLENGE"/{high,high-bc,loft,loft-bc}/{best,final}.pt
bash aer/challenge.sh repeat "$CHALLENGE"/{tuned,tuned-bc}/best.pt \
  "$CHALLENGE"/{loft,loft-bc,weak,off}/final.pt
bash aer/challenge.sh followup "$CHALLENGE"/{exit,exit-bc,loft,loft-bc}/final.pt
for s in 1 2; do
  SEED=$s bash aer/challenge.sh train initial initial-bc tuned tuned-bc loft loft-bc weak off exit exit-bc
  bash aer/challenge.sh test "$CHALLENGE"/{tuned,tuned-bc}-s"$s"/best.pt
  bash aer/challenge.sh repeat "$CHALLENGE"/{tuned,tuned-bc}-s"$s"/best.pt \
    "$CHALLENGE"/{loft,loft-bc,weak,off}-s"$s"/final.pt
  bash aer/challenge.sh followup "$CHALLENGE"/{exit,exit-bc,loft,loft-bc}-s"$s"/final.pt
done
```

第一阶段 `initial` 使用 20 批扩展单柜、16 批交错双柜，保留 36,654 条示教。第二阶段 `tuned` 保留单柜，双柜一半镜像，合计 36,656 条。两阶段分别训练 24,000、12,000 步，使用验证集控制误差与停止损失选择各自的 `best.pt`，重置优化器。验证时对 `wide`、`slalom`、`parallel` 各跑正常和扰动 512 条，按六组成功总数减去两倍碰撞总数排序。主模型得 3,050 分，Micro 得 3,047 分。

第一、二阶段复用单柜示教和 4,096 间完全相同的双柜训练房间。测试和验证分属独立随机流。已用完整场景参数比对 22 个留出条件与训练、验证目录，交集均为零。`final` 双柜沿用训练中出现过的句式，单柜使用新句式。`hard`、`confirm` 和 `repeat` 对两类场景都用留出的句式。训练只用前六组英文指令，所有指令仅区分红蓝门。测试仍来自同一程序化渲染器，不能外推到开放词汇、陌生建筑、3DGS 或真机。

### 复核时限和碰撞

```bash
python -m aer.evaluate aer/assets/slalom-{loft,loft-bc,exit,exit-bc}.pt \
  --split repeat --index 2 --count 1024 --layout tall mixed slalom parallel \
  --modes normal stack --steps 240 --text aer/assets/prompts.pt --out "$CHALLENGE/long"
python -m aer.deadline "$CHALLENGE"/long/*.npz --out "$CHALLENGE/deadlines.json"
```

`aer.deadline` 按终止时刻计算 8.5 至 12 秒的结果，晚于指定时刻的终止事件统一记为超时。换成 `--index 1 --layout tall` 可以重跑前一组 12 秒诊断。按训练部分生成三个种子后，用 `"$CHALLENGE"/{loft,loft-bc,exit,exit-bc}{,-s1,-s2}/final.pt` 代替以上命令的权重，重现三种子汇总。单飞复看某次抽样时 `aer.fly` 支持相同的 `--index`，默认仍为 8.5 秒。

```bash
python -m aer.audit "$CHALLENGE/repeat/loft-s2-final-repeat-normal-tall.npz" \
  --data "$CHALLENGE/loftbank"
```

### 复现其余对照

```bash
bash aer/challenge.sh lower
bash aer/challenge.sh train single single-bc low transfer from-single initial-clean
bash aer/challenge.sh train direct direct-no-forward direct-bc no-margin visual
bash aer/challenge.sh recover
bash aer/challenge.sh train corrected
bash aer/challenge.sh validate "$CHALLENGE"/{initial,initial-clean,from-single,direct,direct-bc,direct-no-forward,no-margin,visual,corrected}/best.pt
bash aer/challenge.sh test "$CHALLENGE"/{direct,direct-no-forward,direct-bc,visual}/best.pt
bash aer/challenge.sh probe aer/assets/tiny-fork.pt \
  "$CHALLENGE"/{initial,direct,tuned,visual,corrected,tuned-micro}/best.pt
python -m aer.audit "$MAIN" --data "$CHALLENGE/routes"
python -m pytest -q -p no:cacheprovider aer/tests
```

[实验 JSON](assets/challenge.json) 中 `released` 将文件名映射到训练名称，`policies` 记录参数、数据规模、步数和 SHA-256。`flights` 每行对应一个条件，`paired` 为按房间配对的统计，`audits` 给出 500 Hz 复算净距，`probe` 保存动作分支预测。`extended` 记录延时的成功、碰撞、误停和超时，`deadlines` 为独立复测的时间曲线，`deadline_comparison` 为固定训练种子的配对差。重新训练允许有浮点差异。发布权重在同一环境复测的 Tiny、Micro 共 12 个验证条件与原记录逐项一致。

## 下一步

优先解决少数种子频繁碰撞的问题。固定新房间和初态，逐次记录第一次错误选侧、最小净距和后续门色判断。用闭环碰撞率和误停率筛选模型，单独留出最终测试集。控制规模时可继续压缩 Micro 的视觉干线，复测时同时报告三个种子的碰撞分布和最慢推理延迟。
