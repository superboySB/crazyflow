# 用图像估计机身能否通过

## 做法

沿用[局部视觉策略](SPATIAL.md)的 60×80 RGB、横滚、俯仰和 64 维 GRU。归一化轮廓上的一点可能落在暗区，但机身的两个端点仍可能碰壁。现在同时估计四个方向上两个端点都受开口支撑的程度。

![同一帧相机图像转换出的机身支撑和方向图](body.svg)

上图沿用[局部视觉对照](SPATIAL.md)中的四个相机样本。从上到下分别为归一化轮廓、机身通行支撑、水平与竖直支撑之差、两条对角线的支撑差。后两行以橙色表示前一方向占优，蓝色表示后一方向占优。坐标已经根据观测到的横滚校正。这里的方向描述的是图像中的线段，机体的物理碰撞仍由六个积分步上的盒投影逐一检查。

1. 从 16×16 的局部轮廓亮度和四向支撑出发，按本像素和四邻域的亮度指数衰减，压低紧贴边缘的响应。
2. 取水平、竖直、两条对角线上的成对像素。水平和竖直偏移两格，对角线同时取一格和两格。对端点支撑 `a, b` 计算 `2ab/(a+b+0.08)`。两端都能容纳时响应较高。
3. 生成三张 16×16 图，分别表达总支撑、轴向差和斜向差。输入投影新增 768 列，零初始化以保留原动作映射。[实现](spatial.py)增加 24,576 个策略参数，总计 164,456 个参数槽位。四个方向的相对支撑仅提供几何线索，不包含尺度标定或真实机身尺寸。
4. [训练](train.py)保留运动指令条件下的下一步潜变量预测、切向量与 CKA 辅助项。控制头在飞行中直接输出命令。训练专用预测器与策略权重分开保存。

## 对照和选择

五个训练种子为 61–65。各臂从 `crop-jepa` 或 `crop-bc` 对应种子出发，使用相同训练开口、视角、扰动、曝光和随机延迟。训练开口种子 78542，共 32,768 例，先导种子 59832，共 1,024 例。每批 96，480 次更新，学习率起点 0.00015。按先导穿越数、保守余量中位数依次择优，完全相同则保留较早权重。训练样本和优化日程与上一轮三步预测开发实验相同。增加视觉输入会增加计算量和参数量。

| 组别 | 初始策略 | 新支撑图 | 本轮辅助项 |
|---|---|---|---|
| continue-jepa | crop-jepa | 无 | 单步转移 |
| continue-bc | crop-bc | 无 | 无 |
| clearance | crop-jepa | 无 | 单步转移 + 三步净空 |
| body-jepa | crop-jepa | 有 | 单步转移 |
| body-bc | crop-bc | 有 | 无 |
| body-no | crop-jepa | 有 | 无 |

所有六组均使用可微物理闭环训练。只有最早的 `original-bc` 与 `mixed-bc` 属于仅靠示教的 BC。`body-no` 从已经学过转移的表示出发，可检验最后 480 步保留在线辅助项的增量。对比 `body-jepa` 和 `body-bc` 时还包含不同的初值与训练历史。

## 已知分布

先看了种子 61、62 在三个较难开发集上的结果，再按相同配方补训其余种子。下表以 10,240 次单模型飞行计，每格左侧为扰动 0.25，右侧为扰动 1.0。各组使用相同的 2,048 个初始条件和随机扰动。第一至第四列共用飞行初态。

| 策略 | 凸 | 同族 | 未见族 | 偏心星 | 深凹字形 | 前轮保留组 |
|---|---:|---:|---:|---:|---:|---:|
| continue-jepa | 10239 / 10103 | 10238 / 10022 | 10238 / 10024 | 10184 / 9427 | 9536 / 8244 | 9760 / 8605 |
| body-jepa | 10238 / 10096 | 10238 / 10030 | 10238 / 10042 | 10189 / 9442 | 9624 / 8432 | 9778 / 8651 |
| body-no | 10237 / 10099 | 10239 / 10023 | 10240 / 10036 | 10189 / 9416 | 9663 / 8424 | 9764 / 8644 |
| continue-bc | 10238 / 10100 | 10238 / 10032 | 10238 / 10048 | 10190 / 9425 | 9523 / 8321 | 9740 / 8610 |
| body-bc | 10238 / 10114 | 10239 / 10073 | 10238 / 10074 | 10189 / 9490 | 9640 / 8479 | 9801 / 8742 |

[开发集记录](body_summary.json)显示，增加支撑图后，深凹字形上 JEPA 的名义和强扰动成功率分别提高 0.86、1.84 个百分点，配对区间 [0.55, 1.20]、[1.43, 2.25]。与同初始化的 body-no 相比，body-jepa 在这两档相差 −0.38 和 +0.08 个百分点。这一组没有显示稳定的辅助项收益。

[近墙误差复测](../flight/results/body/axes.json)在三个较难开发集上复现四组单模型的全部 245,760 场成败。取机身最靠近墙面时的姿态，与预设安全中心和方向比较。在强扰动的深凹字形中，新增支撑图让 JEPA 的横滚轴方向绝对误差中位数从 14.30° 降至 13.73°，短轴定位误差从 10.25 降至 9.98 mm，长轴误差从 15.78 变为 15.86 mm。这里的方向差按 180° 周期折叠。定位参照仅用于诊断，同一个开口也可能有其他可行中心。

在 1,024 个先导场景上按扰动 0.25 复飞，完整 32 帧中，五个 body-jepa 的一步潜变量预测均方误差平均为 0.00140，按批次错配动作时升至 0.00327，沿用当前状态为 0.01120。[训练和探针记录](../flight/results/body/runs.json)说明预测器用到了动作信息。控制收益仍需由闭环实验单独判定。

## 新一批独立轮廓

[生成器](../flight/sealed3.py)按形状种子 426058 生成 2,048 条未筛初态，四族各 512 条。上下独立薄颈宽冠、长悬臂、分叉鹿角和两次折返支臂分别含 24、20、28、32 个顶点。简单多边形的可视核为空，中心对齐静态机身盒投影的最小净空为 38.009 mm。位置和速度按 SI 单位保留五位小数后与 15 份既有训练和评测数据无交集。静态对齐只验证理想姿态下放得进，不保证每条起始状态都能在动力学限制下抵达。

试飞前[固定全部配置和 55 个策略哈希](../flight/results/holdout/frozen.json)，以仿真键 4403、批量 256 开展单次配对验证。五组集成各自独立飞行，分享相机帧、保留独立隐状态，对限幅后的动作求均值。两档扰动共 245,760 场。[完整结果](holdout_summary.json)含分组计数、每个种子的成功数、接触、越墙、落地和净空分位数。

| 策略 | 名义 | 强扰动 | 各档总次数 |
|---|---:|---:|---:|
| original-bc | 1319 | 303 | 10240 |
| mixed-bc | 1583 | 357 | 10240 |
| wm-cem | 2527 | 710 | 10240 |
| crop-jepa | 6769 | 5330 | 10240 |
| crop-bc | 6953 | 5508 | 10240 |
| continue-jepa | 7155 | 5600 | 10240 |
| continue-bc | 7342 | 5738 | 10240 |
| clearance | 7078 | 5570 | 10240 |
| body-jepa | 7282 | 5732 | 10240 |
| body-bc | 7547 | 5942 | 10240 |
| body-no | 7204 | 5680 | 10240 |
| continue-jepa-vote | 1586 | 1247 | 2048 |
| continue-bc-vote | 1594 | 1264 | 2048 |
| body-jepa-vote | 1606 | 1266 | 2048 |
| body-bc-vote | 1621 | 1293 | 2048 |
| body-no-vote | 1599 | 1264 | 2048 |

- **新输入的效果。** 相同 JEPA 初始权重与训练日程下，增加支撑图在两档分别提高 1.24 和 1.29 个百分点，配对区间 [0.77, 1.72]、[0.82, 1.78]。
- **转移辅助项的效果。** 与同初值的 body-no 相比，body-jepa 分别高 0.76 和 0.51 个百分点，配对区间 [0.30, 1.25]、[0.02, 1.02]。在五模型集成中，相同差异分别为 +0.34、+0.10 个百分点，两项区间均跨零。开发集也有反例，暂不能把这个小幅收益推广到任意开口。
- **与 BC 的比较。** body-jepa 名义条件下比纯混合示教 BC 高 55.65 个百分点，比重建的 WM+CEM 高 46.44 个百分点。完整训练史不同的闭环 body-bc 在两档分别比 body-jepa 高 2.59 和 2.05 个百分点，仍是本轮成功率最高的单机和集成方案。
- **失败模式。** 名义条件下，body-jepa 按四族分别成功 2,134、1,940、1,943、1,265 次，每族共 2,560 次。折返支臂最难，强扰动下降至 1,023 次。两档 body-jepa 的接触次数为 2,958 和 4,502，过墙时最小净空中位数分别为 9.60 和 3.11 mm，未检测到落地。

所有差值区间均固定训练种子，按配对初态做 4,096 次有放回重抽，给出 2.5% 和 97.5% 分位数。区间不表示更换训练随机种子、场景生成器或真实飞行器后的不确定性，未对多组比较校正。所有飞行均在合成 LED 轮廓和当前动力学模型中完成。

## 复核

示例策略按先导分数选择。部署复用 [actor.step](actor.py)，状态在每回合开始时置为 `None`。

```python
from gap_jepa.actor import load, step

p = load("flight/results/body/body-jepa-63.npz")
command, state = step(p, rgb, roll_pitch, None)
```

CPU 复算无需重新训练或飞行。

```bash
GPU=cpu ./gap_jepa/run forecast_report --matched flight/results/forecast --json outputs/body.json
GPU=cpu ./gap_jepa/run holdout summary --json outputs/holdout.json
```

复飞新轮廓。这里使用发布的策略和 CEM 权重，控制器不读几何标签。集成与单模型分开计数。

```bash
GPU=cpu ./gap_jepa/run flight.sealed3
GPU=cpu ./gap_jepa/run holdout freeze
GPU=0 ./gap_jepa/run holdout evaluate
GPU=cpu ./gap_jepa/run holdout collect --root outputs/holdout-release --json outputs/replay.json
```

在新工作目录下从 `crop` 策略复现 480 步的三种支撑图训练。若要复现无支撑图对照，请先按[三步开发实验](SPATIAL.md)复现对应配方。默认按种子顺序训练，可以在 `study body` 后列出种子子集。

```bash
export GPU=0
./gap_jepa/run study data
./gap_jepa/run study forecast-data
./gap_jepa/run study body
./gap_jepa/run probe --pilot outputs/osjg/fresh/pilot.npz \
  --output outputs/osjg/body/probe.json outputs/osjg/body/hybrid-6[1-5].model.npz
./gap_jepa/run visual --methods body-jepa body-bc body-no --out outputs/osjg/body-eval
./gap_jepa/run body_audit --methods body-jepa body-bc --out outputs/osjg/body-audit/current.json
./gap_jepa/run body_audit --methods continue-jepa continue-bc --release flight/results \
  --out outputs/osjg/body-audit/comparison.json
./gap_jepa/run forecast_report --matched flight/results/forecast --collect outputs/osjg \
  --root outputs/body-release --json outputs/new-body.json
./gap_jepa/run observer_chart --body --out outputs/body.svg
```

按发布权重复飞后，若硬件或 JAX 版本引起控制器输出在阈值附近变化，需要将复飞的配对对照和对应定位统计一起重新聚合。
