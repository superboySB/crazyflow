# Dani JEPA · 小飞机 RGB 钻缝

[**观看五种开口的完整 MP4（720p）**](assets/media/gap-flight.mp4) · [离线回放](#1-离线回放) · [五类测试](#2-五类测试) · [重新训练](#3-重新训练) · [接入策略](#4-接入策略)

[![五例 Crazyflie 闭环飞行。依次穿过三角形、圆形、正方形、凸形和非凸碎玻璃开口。点击打开 MP4。](assets/media/gap-flight.gif)](assets/media/gap-flight.mp4)

无人机只看机载 **80 × 60 RGB、横滚和俯仰角**，每秒决策 25 次。训练借鉴 [open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa/tree/06d9d051a2b2f953822b526c07afe4f863726a92)，用动作预测短程表征变化。Crazyflow 在 150 Hz 下闭环积分，MuJoCo 按记录的位姿和转速重放实体墙与 Crazyflie。右下角保留实际送入策略的画面。

**测试结果**　在五类开口的独立测试集上，JEPA 策略的常规、强扰动成功率分别为 **93.77% 和 71.57%**，同预算闭环 BC 为 93.79% 和 71.73%。两组都明显优于较早的示教 BC 与世界模型搜索对照。本轮未发现转移辅助项能稳定提高闭环成功率。

## 1. 离线回放

在安装 Git、Bash 和 Docker 的 Linux 主机上运行。CPU 即可复飞和导出视频，Python 依赖都在容器中。

```bash
git clone --branch dani-jepa https://github.com/superboySB/crazyflow.git
cd crazyflow
./jepa setup cpu
./jepa play --gif
```

打开 `outputs/viewer/index.html`。页面包含完整帧数据，无需本地服务。默认按顺序连播五例。空格播放或暂停，左右键逐帧，拖动时间轴或点击“最小净空”停在最接近洞沿的一步。可切换单例循环、单次播放和连续播放。

- **左侧**从入口看无人机接近，机心越过墙面时切到出口侧。每例时长 1.28 秒。MP4 放慢了近墙运动，在最小净空处短暂停留。
- **右上**始终从入口沿飞行方向看。青色是门洞，金色是机体碰撞盒的正投影，箭头指向画外机心。只有时间轴金色段与墙厚重叠，此时才判接触。
- **右下**显示每 40 ms 更新一次的机载 RGB。越墙后灯带离开视野，图像变黑。下方给出与墙面重叠期间累计最小净空。
- `./jepa play` 导出 HTML 和逐例 NPZ。`--mp4` 另存合并视频 `flight.mp4`。`--gif` 同时导出 MP4 与压缩预览 `flight.gif`。每例 NPZ 保存 193 个状态（含初态）、32 张传感器图、门洞轮廓、重叠区间、逐步余量和权重校验值。导出视频时还会保存各帧对应的物理步。

以下样例在全部模型冻结后从 **独立测试集** 中挑选，便于看清几何与穿越过程。均为 [jepa-63](flight/results/glass/jepa-63.npz) 在常规扰动下的实际闭环飞行。五例只用于演示，计分使用全部测试样本。

| 测试编号 | 开口 | 最小净空 | 该时刻横滚 |
|---:|---|---:|---:|
| 140 | 三角形 | +17.2 mm | +7.5° |
| 91 | 圆形 | +12.2 mm | −25.4° |
| 47 | 正方形 | +24.0 mm | −7.5° |
| 143 | 凸形碎玻璃 | +17.1 mm | +32.9° |
| 94 | 非凸碎玻璃 | +8.8 mm | +32.8° |

```bash
# 按零起点编号挑选任意测试样本，保留每一个物理步
./jepa play --ids 0 1 2 3 4 --domain 1 --stride 1 --out outputs/strong
# 同一批演示场景，改看同预算的闭环 BC
./jepa play --weights flight/results/glass/bc-63.npz --out outputs/control
```

默认 `--split glass-test`（简写 `test`），另可指定 `glass-pilot`（简写 `pilot`）看先导样本。每个集合的编号均为 0–2559，除以 5 的余数依次对应三角、圆、正方、凸形碎玻璃和非凸碎玻璃。默认 `--stride 3` 只对墙外运动抽帧，重叠区间完整保留。

## 2. 五类测试

```bash
./jepa report
./jepa evaluate
```

`report` 在 CPU 上复核[逐场记录](flight/results/glass/paired.npz)、模型和数据校验值，重算判定、分族表现与配对区间，写入 `outputs/glass-summary.json` 和 `outputs/incline-summary.json`。`evaluate` 默认实际重飞 jepa-63 的 2,560 个测试样本与两档扰动，输出在 `outputs/glass/replay/`。

| 策略 | 常规扰动 0.25 | 强扰动 1.0 |
|---|---:|---:|
| 本轮 JEPA | 93.77%（12,003） | 71.57%（9,161） |
| 同预算闭环 BC | 93.79%（12,005） | 71.73%（9,182） |
| 上轮 field | 75.48%（9,662） | 53.51%（6,849） |
| 共同初值 bank | 74.97%（9,596） | 52.69%（6,744） |
| 重建的视觉世界模型 + CEM | 21.48%（2,749） | 4.22%（540） |
| 混合示教 BC | 12.72%（1,628） | 2.50%（320） |

每格汇总五个种子 × 2,560 个场景，共 12,800 次闭环飞行。JEPA 相对同预算闭环 BC 的差值分别为 −0.02 [−0.23, +0.21] 和 −0.16 [−0.55, +0.23] 个百分点。区间按初态配对重采样 4,096 次，固定五个训练种子。五模型共同控制时，每档共 2,560 场。JEPA 集成为 94.77% 和 73.16%，BC 集成为 94.80% 和 73.05%。

五类中，不规则凸口最难。JEPA 五种子在常规和强扰动下分别通过 2,081 和 1,469 场，分母各 2,560。非凸口相应为 2,387 和 1,890。形状难度还受孔径、偏心和倾角影响。上表使用 GPU 原始统计。用 JAX 0.12.0.1 在 CPU 上重飞 jepa-63，常规通过 2,392 场，强扰动通过 1,841 场。5,120 个通过标记全部与 GPU 一致。逐场净空存在浮点差异，最大约 4.64 mm。

**判定**　每个 150 Hz 物理步检查半轴 70 × 70 × 20 mm 的机身盒。接触墙厚时，投影须完全位于洞内且余量严格大于零。多边形按原始边线检查，保留凹口。圆孔按解析半径与投影角点计算，外部画面用 128 段显示。擦边即失败，仍积分到末帧。还要求确实过墙、未触地、状态有限、末帧 x 大于 0.25 m。实验只覆盖模拟动力学和合成 LED 轮廓，尚无实机验证。

**数据边界**　[生成器](gap_jepa/glass_data.py)固定训练、先导与测试随机种子，分别生成 30,720、2,560、2,560 个独立场景。测试使用五类新样本，每类 512 场。训练同样包含这五种形状，因此衡量的是对新几何参数和新初态的泛化。圆孔为真圆，碎玻璃指开口的形状，未模拟透明材质或玻璃破坏过程。详见[实验与冻结规则](gap_jepa/GLASS.md)、[冻结记录](flight/results/glass/freeze.json)和[完整统计](gap_jepa/glass_summary.json)。

```bash
# 同步重飞全部五个种子的配对组
GPU=0 ./jepa evaluate --methods jepa bc --seeds 61 62 63 64 65
```

### 斜墙挑战

[斜墙挑战集](gap_jepa/incline_data.py)使用独立的初态和门洞，整面墙有 14°–34° 的偏航及 5°–21° 的俯仰，两者均随机取正负。另从五形 BC 继续训练 720 步。主视频和上表展示正墙五类开口，以下压力测试单列。每格为 12,800 次飞行。

| 斜墙整机投影判定 | 常规扰动 | 强扰动 |
|---|---:|---:|
| 斜墙 JEPA | 22.19%（2,840） | 14.70%（1,882） |
| 同预算闭环 BC | 21.88%（2,801） | 14.86%（1,902） |

斜穿仍是主要失败场景。沿用整机投影判定时，机身与墙厚一旦重叠，就要求整个投影落在洞内。[墙厚截面诊断](flight/section.py)仅检查落在墙厚内的部分，JEPA 相应为 73.98% 和 52.34%。截面值用于分析保守判定的影响，主成绩仍按整机投影统计。见[逐场记录](flight/results/incline/paired.npz)与[斜墙汇总](gap_jepa/incline_summary.json)。

**跨设备复飞**　斜墙 jepa-63 的整机判定在 CPU 和 GPU 上均为常规通过 582 场、强扰动通过 399 场。逐条对照有 2 场在常规档互换结果，编号 1565、1660。截面诊断有 4 条差异，CPU 共通过 1,942 和 1,403 场，GPU 为 1,944 和 1,403 场。发布统计保留 GPU 原值。

```bash
# 复算两套统计，再重飞斜墙单模型
./jepa report
GPU=0 ./jepa evaluate --inclined
```

## 3. 重新训练

GPU 训练需要 NVIDIA 驱动和 Container Toolkit。以下命令构建带 CUDA 的运行镜像，并从已发布的 [bank-63](flight/results/pulse/bank-63.npz) 继续训练单个 JEPA 策略。

```bash
./jepa setup
./jepa data
GPU=0 ./jepa train
./jepa play --weights outputs/glass/weights/jepa-63.npz --out outputs/my-flight
```

同种子的 JEPA 与闭环 BC 共享初值、图像特征、物理代价和扰动。每个策略训练 840 步，批量 96，每 120 步依据先导穿越数、净空选择检查点。JEPA 组另外训练动作条件表征预测和运动学辅助项。完整重训请在独立工作目录按以下顺序进行。可将训练按不同方法和种子拆至多卡，完成所有组后再冻结。

```bash
./jepa data
GPU=0 ./gap_jepa/run glass train
GPU=cpu ./gap_jepa/run glass freeze
GPU=0 ./gap_jepa/run glass fly
GPU=cpu ./gap_jepa/run glass collect --json outputs/glass-rebuilt.json
./jepa test
```

斜墙挑战可以单独运行 `GPU=0 ./jepa train --inclined`。所有运行结果写在 `outputs/`，发布文件只读。默认 Docker 镜像为 `crazyflow:dani-jepa`，可用 `GAP_IMAGE` 指定兼容镜像。

## 4. 接入策略

```python
from gap_jepa.actor import load, step

policy = load("flight/results/glass/jepa-63.npz")
state = None
for rgb, roll_pitch in sensor_stream:
    command, state = step(policy, rgb, roll_pitch, state)
    simulator.send(command)
```

应用提供 `sensor_stream` 和 `simulator`。相机输入为 `float32[B, 60, 80, 3]`，范围 [0, 1]，姿态为弧度制 `[B, 2]`。策略携带前一拍控制和 64 维 GRU 记忆，每回合重置为 `None`。输出依次为横滚目标、俯仰目标、偏航角速度、归一化油门。推理只需单个策略文件。训练和计分使用的几何真值不会输入机载策略。

[闭环代码](flight/shapes.py) · [相机模型](flight/camera.py) · [回放代码](flight/viewer.py) · [实体渲染](flight/stage.py) · [物理参数](config/dynamics/first_principles/params.toml)

## 5. 早期数据与基线复现

以下历史组用于初始化和回归检查。当前主任务的成绩以第 2 节五类开口测试为准。

[初始化与先导选择](gap_jepa/PULSE.md) · [窄缝和集成](gap_jepa/NARROW.md) · [机身支撑](gap_jepa/BODY.md) · [局部观测](gap_jepa/SPATIAL.md) · [侧翼课程](gap_jepa/README.md) · [凹形碰撞与搜索基线](flight/SHAPES.md) · [演示轨迹](trajectory/README.md) · [参考损失与许可](flight/vendor/README.md)

从发布的策略开始续训或复评只需 JAX 镜像。需要从示范重建闭环训练初值时，另建 PyTorch 镜像，按下列步骤获取两个初始化组。接下来按侧翼课程、局部观测、机身支撑、上轮 bank 和本轮训练的顺序运行。早期窄缝和跨任务的完整对照归档在[历史提交 9756c2e](https://github.com/superboySB/crazyflow/tree/9756c2effa0f69415e99a79333ec5e79b4630500)。

```bash
docker build -f flight/torch.Dockerfile -t cf-flight:torch flight
export GPU=0
./flight/reproduce collect
for arm in bc hybrid; do
  if [[ $arm == bc ]]; then mask=--no-history; name=gc-rgb-nohist-long; else mask=--no-prev; name=gc-rgb-action-long; fi
  ./flight/run train --train outputs/gc-rgb-train/teacher.npz --probe outputs/gc-rgb-pilot/teacher.npz \
    --pixels "$mask" --weight .003 --steps 3200 --seeds 61 62 63 64 65 \
    --arms "$arm" --out "outputs/$name"
done
./jepa test
```
