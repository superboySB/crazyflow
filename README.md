# VolleyBots · 两架 Crazyflie 学打排球

从同一个随机初始化的击球控制器出发，我们在 [Crazyflow](crazyflow/dynamics/first_principles) 中训练双机颠球、二次定点进攻和一对一对抗。三个任务取自 [清华大学 VolleyBots](https://github.com/thu-uav/VolleyBots/tree/10e3701e480b518041c8be6a40efee7bdcb69283)。本分支使用 JAX 和 Crazyflow 原生的 `cf21B_500` 电机、刚体模型。底层 PPO 和高层多智能体 PPO 都从零训练，未加载 Iris 或三对三权重。

**五种子独立评测**中，8,192 环境组的向下扣球命中率为 **99.97%**，双机每 16 秒平均 **13.00 次**合格穿越，一对一对脚本胜率 **97.17%**。换成训练过的对手后，这组在两种并行规模的交叉赛中赢了 45.32%，平局 5.47%。

[![双机颠球、定点扣杀和对抗的实测画面](docs/media/preview.gif)](docs/media/juggle-opening.mp4)

[训练曲线](docs/media/training.png) · [扰动与消融](docs/media/stress.png) · [扣球落点](docs/media/landing.png) · [十策略交叉对局](docs/media/cross.png) · [首球专项](docs/media/opening.png) · [结果分析](docs/results.md) · [测试数据](release/test) · [全部权重与 TensorBoard](release) · [实验方法](docs/method.md)

## 1. 先看飞机实际做了什么

| 任务 | 标准场景 | 加入阵风与参数变化 | 观察重点 |
|---|---|---|---|
| 双机颠球 | [16 秒连续回传](docs/media/juggle.mp4) | [颠球受扰](docs/media/juggle-gust.mp4) | 轮流击球。球心通过两机之间的标记时，超过 4 m 才计一次合格穿越。另有[首球专项](docs/media/juggle-opening.mp4)。 |
| 二次定点进攻 | [一传后向下扣球](docs/media/attack.mp4) | [阵风下打靶](docs/media/attack-gust.mp4) | 球越过 2.43 m 网，落入半径 1 m 的目标圈。另有[同一初态的 MA-BPTT](docs/media/attack-ma.mp4)。 |
| 一对一 | [蓝方策略发球](docs/media/duel.mp4) | [橙方策略接发](docs/media/duel-gust.mp4) | 轮流回球，碰网、错击、落地或出界立即判分。另有[两支训练策略直接对打](docs/media/cross.mp4)。 |

这些轨迹来自 Crazyflow 闭环仿真。球拍有真实的姿态，接触后球与机体获得等大反向冲量。MuJoCo 用实际位置和四元数逐帧重放，右侧近景显示哪架飞机在准备触球，底部曲线显示球高，圆点表示已经发生的触球。视频中每场都停在首次判罚或到时。

录像使用与选模和统计不同的随机键 470291，固定训练种子 11。常规场次取第 0 局，对抗阵风场次取第 3 局以展示接发。交叉对打取 128 局中由大批量策略先发、分出胜负且有效触球最多的一局。这个选择突出连续回合，整体胜率见[逐对记录](release/test/cross.json)。每段视频的初态编号、触球数、终止帧和判罚见[录像清单](docs/media/clips.json)。

## 2. 从空目录配置 Docker

使用已能运行 Docker 的 Linux x86-64 主机。下列步骤通过容器检出和构建项目，宿主无需安装 Git、Python、CUDA 开发工具、Isaac Sim 或图形桌面。首次构建需要联网。GPU 训练需主机已有 NVIDIA 驱动和 NVIDIA Container Toolkit。

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" -w /work alpine/git@sha256:9715cfe170c5ace9f686bf65e325bca30296b8ad7ba20a910e4db2df17a224d5 \
  clone --depth 1 --single-branch --branch thu-volleybots https://github.com/superboySB/crazyflow.git thu-volleybots
cd thu-volleybots
./dani setup
./dani test
```

已有这份代码时从 `./dani setup` 开始。[镜像定义](.devcontainer/Dockerfile)和 [CPU](requirements-cpu.lock) / [GPU](requirements-gpu.lock) 依赖表均在仓库内。脚本只读挂载项目，把新结果写进 `outputs/`。JAX 默认关闭显存预分配。多卡机可先执行 `export CF_DEVICE=gpu CF_GPUS=device=0` 只使用一张卡。小规模检查可用 `export CF_DEVICE=cpu`。

可选的 `./dani reference` 会在独立 PyTorch 容器中重新下载固定版本的上游函数并核对源码哈希。我们已核验每项任务 1,024 组输入。协作终止和一对一判罚逐项一致，协作团队分的最大绝对误差为 0.00000191。日常 `./dani test` 直接使用随附的[参考数据](tests/reference.npz)。[核对范围](docs/method.md#规则核对)包括判罚和回报，不包括 Isaac 物理引擎或接触传感器。

## 3. 直接用发布权重重放和复测

只看一传和扣球，可以先用 CPU 完成单段重放。

```bash
CF_DEVICE=cpu ./dani record --clips attack --output outputs/one
```

打开 `outputs/one/attack.mp4`。要生成全部九段视频、重算五种子统计和查看曲线，运行下列命令。

```bash
CF_DEVICE=cpu ./dani record --output outputs/replay
./dani evaluate --source release --output outputs/test
./dani opening --source release --test-only --output outputs
CF_DEVICE=cpu ./dani plot --source release --output outputs/charts
CF_DEVICE=cpu ./dani audit --source release --output outputs/audit
./dani tensorboard release
```

- `evaluate` 验证权重哈希、验证最优步和训练预算，之后在完整物理环境中重跑三个任务、四档环境、消融和交叉对打。快速演示可改用 `./dani evaluate --task attack --seed 11 --methods large --episodes 16 --output outputs/quick`。小批量的随机初态不同，无法复核正式数字。`opening --test-only` 另行复核首球专项，给本命令传入父目录，程序自动在它的 `test/` 里新增首球文件。
- `plot` 使用 `--source` 下的训练记录和 `test/` 重建五张图、分种子表和 `summary.json`。发布数据保存在 [release/test](release/test)。复测逐局结果写入 `outputs/test/`，两套数据不会互相覆盖。`audit` 以 CPU 独立复核发布记录。受浮点和碰撞边界影响，部分对局会不同，[复核记录](release/test/audit.json)列出了 20,480 局中的差异。
- 在 [TensorBoard](http://127.0.0.1:6006) 查看 `validation/score`、`validation/target`、`validation/high` 和 `validation/win`。训练过程另有 `train/kl`、`train/clip`、`train/critic`。MA-BPTT 的训练预测和实仿验证分开记录。

## 4. 从随机网络完整训练

主实验共用第一条命令训练出的底层。第二条命令训练另一个底层，用于直接迁移和首球专项。两个底层分别训练一次，固定随机种子 7。默认五个高层种子为 11、22、33、44、55。各条命令在单卡上可依次执行。

```bash
./dani skill --batch 8192 --steps 4096 --output outputs/full/skill
./dani skill --court --batch 16384 --steps 6144 --output outputs/full/court
./dani train attack --skill outputs/full/skill --batch 8192 --steps 512 \
  --interval 32 --output outputs/full/large
./dani train attack --skill outputs/full/skill --batch 4096 --steps 1024 \
  --interval 64 --output outputs/full/small

for task in juggle duel; do
  ./dani train "$task" --skill outputs/full/skill --batch 8192 --steps 384 \
    --interval 24 --refresh 24 --output outputs/full/large
  ./dani train "$task" --skill outputs/full/skill --batch 4096 --steps 768 \
    --interval 48 --refresh 48 --output outputs/full/small
done

./dani train attack --skill outputs/full/skill --batch 8192 --steps 16 \
  --interval 1 --output outputs/full/limited
./dani imagine --skill outputs/full/skill --output outputs/full/ma
./dani imagine --skill outputs/full/skill --detach --output outputs/full/cut
./dani opening --source outputs/full --output outputs/full
./dani evaluate --source outputs/full --output outputs/full/test
CF_DEVICE=cpu ./dani plot --source outputs/full --output outputs/full/charts
CF_DEVICE=cpu ./dani record --source outputs/full --output outputs/full/replay
./dani tensorboard outputs/full
```

训练输出目录已存在时会停止，避免覆盖记录。再次实验请把以上命令的 `outputs/full` 全部换为同一个新目录。若要把五个种子分到不同显卡，每条高层命令都可显式传入 `--seed 11` 之类的单个种子，待全部完成后再评测。

<details>
<summary>仅用 CPU 跑一次小规模训练与评测</summary>

```bash
export CF_DEVICE=cpu
./dani skill --batch 64 --steps 16 --interval 8 --output outputs/tiny/skill
./dani train attack --skill outputs/tiny/skill --seed 11 --batch 32 \
  --steps 12 --interval 4 --validate 16 --output outputs/tiny/large
./dani evaluate --source outputs/tiny --task attack --methods large \
  --episodes 16 --seed 11 --output outputs/tiny/test
./dani record --source outputs/tiny --clips attack --output outputs/tiny/videos
unset CF_DEVICE
```

这条路径检查从零训练、选模、评测和视频生成。十几轮 PPO 不足以达到正式训练效果。

</details>

## 5. 改变并行环境数之后

两组训练的总初态数、每局计算上限和 17 次验证机会对齐。8,192 环境组一次并行更多局，4,096 环境组更新次数加倍。每个种子按验证分选最佳权重，独立测试每个条件 2,048 局。测试键对齐，所有报告都按训练种子求均值和样本标准差。

![按样本和墙钟比较三项训练](docs/media/training.png)

| 标称环境的主指标 | 8,192 环境 | 4,096 环境 | 前者训练时间缩短 |
|---|---:|---:|---:|
| 二次进攻命中率 | 99.97 ± 0.07% | 99.59 ± 0.07% | 29.0% |
| 每局超过 4 m 的穿越 | 12.999 ± 0.001 | 12.509 ± 0.353 | 27.9% |
| 一对一对脚本胜率 | 97.17 ± 0.58% | 97.50 ± 1.05% | 27.5% |

两种并行度的策略直接对打时，4,096 环境组赢了 49.21%。十份权重共进行 45 组两两对战，其中跨组 25 对，共 51,200 局。[逐对胜率矩阵](docs/media/cross.png)也展示了同组内不同种子的交手情况。

[逐种子成绩与成本](docs/results.md)列出训练耗时、配对差、训练截断与完整对局的差别。这里无法将并行环境数的影响与策略更新次数、每批梯度方差和学习率退火节奏完全分开。

![参数变化和关闭各层策略后的结果](docs/media/stress.png)

阵风下，8,192 环境组的扣球命中率为 95.49%，颠球平均合格 12.32 次，对脚本胜率为 84.88%。在更强扰动下，颠球平均次数降到 10.66 次，低于 4,096 环境组的 11.02 次。关闭底层残差后，标称扣球命中率只剩 1.42%，颠球合格次数为零。

### 把首球也打到 4 米以上

初版颠球策略的主要目标是合格穿越总数。观察试训后，我们把整局存活、至少十次穿越且次次超过 4 m 作为一项更严格的挑战。额外训练的 PPO 只负责第一拍。首拍后沿用各自原策略，和原实验分开比较。

![首球穿越高度和高低层控制器组合](docs/media/opening.png)

首拍专项把首球合格率提高到 **97.46%**，标称环境下整局严格成功率从 0% 提高到 **95.25%**，阵风下为 **49.67%**。每局合格穿越数从 13.00 变为 12.94。需要全程达标时建议使用[首拍专项](docs/media/juggle-opening.mp4)，追求合格次数时用[原颠球策略](docs/media/juggle.mp4)。

## 6. 与 MA-BPTT 比较

双机定点进攻只有两次合法击球。第一拍的出球改变第二架飞机看到的球和可用时间，适合检查策略梯度能否经世界模型传过队员之间的交接。我们把同一个单机转移网络分别应用到两架飞机上，用实仿轨迹拟合后冻结。策略经预测的球和队员状态重新决策，通过两拍期望团队分反传。接触、越网和进入目标区属于离散事件，训练时模型估计成功概率，检验时仍以实际接触和落点判定。额外实验 `cut` 只切断第二拍经过预测交接状态传回第一拍的梯度，其他训练预算与前向计算保持一致。

**判据会改变结论。** 限制到 131,072 个实仿初态，PPO 仍有 94.09% 的球落入圈内，但没有一次同时满足向下扣球和命中。MA-BPTT 额外用 4,063,232 个想象初态更新策略，两项同时满足的比例达到 93.18%。如果把完整的 4,194,304 个初态都交给实仿 PPO，这个比例提高到 99.97%。固定录像初态恰好展示了 MA-BPTT 的一次脱靶。

切断交接状态梯度后，五个种子都在验证阶段选回第 0 轮。该组标称命中率仅 25.48%，没有一次同时满足向下扣球和命中。五对世界模型文件的哈希全部相同。

[落点分布](docs/media/landing.png) · [模型误差与相同实仿预算](docs/results.md) · [状态构造和可微展开](docs/method.md#二次进攻中的-ma-bptt)

## 7. 控制链与参数辨识

```mermaid
flowchart LR
    O["局部观测与角色"] --> A["共享高层策略<br/>落点、时长、触球高度"]
    A --> G["拦截计划<br/>位置、拍面法向、法向速度"]
    G --> P["100 Hz 解析引导<br/>25 Hz 底层 PPO 残差"]
    P --> M["500 Hz 电机、气动与刚体积分"]
    M --> B["移动拍面<br/>双向冲量和规则判罚"]
    B --> O
    B --> C["集中价值网络与 GAE"]
    C --> A
    B -. 两拍转移拟合 .-> W["冻结单机世界模型 × 2"]
    W -. 仅进攻任务的对照 .-> A
```

[参数辨识教程](docs/identification.md)保留飞行、台架和转子辨识、留出验证及闭环阻力诊断。默认使用 [43.4 g 机体表](config/vehicle.toml)和[控制器表](config/controller.toml)。换机时用 `./dani skill --model-params 路径 --controller-params 路径` 重训底层，再让高层训练读取新底层目录。

这里复现原项目九个任务中的三项。机体、控制接口、触球模型和训练算法均按 Crazyflow 重建。我们未复现整个 Isaac 测试平台，没有相机感知或实飞验证。额外球拍只在接触几何和冲量里建模，未单独辨识其结构负载。[VolleyBots 原许可](docs/VolleyBots-LICENSE)随代码保留。
