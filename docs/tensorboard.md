# 训练曲线与 TensorBoard

直接查看本次 12 组无 VIO 训练和留出测试时，运行 `./gap tensorboard --logdir docs/rgb2/tensorboard`。镜像内置 TensorBoard。需要查看相同数据的静态图时，可打开[训练曲线与双相机对照](rgb2/curves.png)。每个阶段使用独立的步数，筛选 `dagger|recurrent|robustgru` 可跟踪推荐模型。

每次训练验证时会向实验目录的 `curve.jsonl` 和 `tensorboard/events.out.tfevents.*` 各写入一条记录。写完立即关闭事件文件，因此训练仍在运行时就能看到最近的验证点。事件写入只依赖 Python 和 google-crc32c，镜像中的 TensorBoard 2.21.0 用于展示和读回校验。构建和使用都在 Docker 内完成。

## 实时查看

在项目根目录执行 `./gap build` 准备新镜像。在单独的终端里，指向任一实验目录或包含多个实验的父目录，例如训练输出位于 `outputs/my-rgb/` 时执行

```bash
./gap tensorboard --logdir outputs/my-rgb
```

打开 [127.0.0.1:6006](http://127.0.0.1:6006/)，在 **Scalars** 页选择实验。端口只在回环地址监听，前台进程按 Ctrl+C 停止。若端口已占用，可用 `TB_PORT=6007 ./gap tensorboard --logdir outputs/my-rgb`。旧训练镜像如果没有 TensorBoard，可用 `TB_IMAGE` 指定已经带有 TensorBoard 的 Docker 镜像，训练镜像不需要变动。

远端训练时可将下列命令中的 `outputs/my-rgb` 改成服务器上的实际目录。由本机建立 SSH 转发后，打开 [127.0.0.1:6007](http://127.0.0.1:6007/)。

```bash
ssh -t -L 6007:127.0.0.1:6007 tencent-231 \
  'cd projects/dani-zuanfeng && TB_PORT=6007 ./gap tensorboard --logdir outputs/my-rgb'
```

也可运行 `scripts/cloud.sh pull` 拉回已有日志，再用 `./gap tensorboard --logdir outputs/zuanfeng/my-rgb` 查看。远端继续训练时再次拉取即可同步。

## 从归档或训练目录重建

以下命令从第一轮 20 份训练记录和配对评测中生成事件。状态与 RGB 的信息条件不同，比较曲线时可以先通过左侧过滤框筛选。

```bash
./gap tb-export --output outputs/tensorboard \
  --evaluation docs/results/summary.json docs/results/training.json
./gap tensorboard
```

也可从原始 `config.json` 与 `curve.jsonl` 生成独立副本。下面假设两次训练分别保存于 `outputs/run-a` 和 `outputs/run-b`。

```bash
./gap tb-export --output outputs/rebuilt outputs/run-a outputs/run-b
./gap tensorboard --logdir outputs/rebuilt
```

- 输入可为单个训练目录、多个训练目录、含多次训练的父目录或与上述归档结构一致的 JSON 文件。重复导出覆盖对应实验的事件文件，不叠加重复点。导出目录应与训练目录分开。
- 归档重建按各次验证的 `seconds` 恢复相对时间，将最后一点放在导出时刻。想看原始绝对时间可读取训练时直接写出的事件。
- `--evaluation` 可选。评测结果中的 `name` 要和实验名一致。通过 SHA-256 核验后，在所选模型对应的更新步上写入一次 `test/` 指标。没有参与训练的 PD 等对照不显示训练曲线。
- 对照各验证点的原始值时，把平滑系数调到 0。横轴 Step 是本次运行的优化轮次，`progress/samples` 是累计决策样本数。不同并行数的相同步数可能对应不同样本预算。读取 `--init` 开始新阶段后，Step 从 0 重新计数。

## 曲线含义

| 标签 | 说明 |
|---|---|
| `validation/success`、`validation/collision` | 标准门的成功率和碰撞率，范围 0–1 |
| `validation/narrow`、`validation/gust`、`validation/combined` | 新 RGB 训练同时验证窄门、强扰动和二者叠加的成功率 |
| `validation/steep`、`validation/margin_mm`、`validation/tilt_deg` | 标准场景中绝对门角大于 20° 的子集成功率、平均最小净空和平均姿态误差 |
| `validation/score` | 当前运行选择最佳权重的分数，使用对应训练脚本中的条件权重。不同选模公式的分数不宜直接排序 |
| `train/objective`、`train/gradient_norm` | BPTT 训练目标与裁剪前梯度范数。新增 RGB 训练另记录跟踪、穿越对准和净空代价 |
| `train/nll`、`train/action_mae`、`train/teacher_probability` | 蒸馏训练的负对数似然、动作误差和教师执行概率 |
| `progress/seconds` | 本次启动到当前日志点的耗时，包含编译和验证 |
| `test/<条件>/success_rate` | 留出评测结果，通常每个模型每个条件只有一个点 |

初始策略还未优化，第一条记录没有损失和梯度。历史实验只显示当时真实记录的指标。训练标量记录的是当次输出的更新统计，采样间隔由训练命令的 `--interval` 控制。
