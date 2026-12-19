# 单帧语言航点与四向 ToF 控制

[闭环结果](../reports/metric.md) · [逐种子表](../reports/metric.csv) · [ToF 训练](tof_transition.md) · [几何测试](../reports/tof_transition.md) · [上一轮状态转移实验](transition.md)

## 当前接口

每 0.25 秒，前视 RGB 和指令经上层输出机体系航点（前、右，单位米）和 STOP 概率。语言仅通过当前视觉状态与文本共同预测的潜变量增量进入航点头。上层还使用相对起始方向的一个角度。没有起点图、历史图像栈、上次速度输入、地图、目标图或可查询的真实终点。镜像推理对同一张图做水平翻转，同时交换指令中的 left 和 right 并取反偏航角，再把横向结果变换回来。

局部跟踪器只递推一个二维点，先用仿真里程计转换坐标，再用 92% 传播值加 8% 当前航点。低层输入为四张 8×8 测距图、相对点、基础跟踪动作与上一条命令。它用冻结的神经网络给 11 个动作打分，按高代价风险和换向代价调整，一次前向选出命令。没有在线轨迹搜索。两次连续满足跟踪距离 ≤ 0.65 米或 STOP 概率 ≥ 0.5 才停车。机载传感器误差、漂移、控制通信延迟和三维悬空障碍均未在这项评测中验证。

## 直接跑已发布权重

Git 包含 [三个压缩到推理所需层的上层模型](../assets/metric)、[验证选出的监督对照](../assets/metric-bc) 和 [五个低层模型](../assets/tof)。每个上层保留 5,305,204 个参数和各自的文本投影，原始训练网络有 13,733,510 个参数。参数数目不包含冻结的 SigLIP 和 DINOv2 图像塔以及离线 UMT5 编码器。三个上层共享同一套视觉推理。模型和报告均可在没有场景的容器中用 NumPy、Python 3.11 以上校验。

```bash
python scripts/verify_metric.py
python scripts/summarize_tof_transition.py --verify
```

以下命令在 Docker 内运行，工作目录为 `/nav/src`。将数据盘挂载在 `/nav`，把 HOME、TMPDIR 和所有模型缓存放在该盘，容器根文件系统只读。参见[环境](runtime.md)、[数据](data.md)、[模型](full.md)和[基准资产](full_evaluation.md)。用 `scripts/fetch_student.py --root /nav` 准备两版 Open Solved JEPA 与 SADL，需另备 Wan UMT5、DINOv2 和测试场景。训练和服务用 PyTorch 镜像，闭环评测用 Crazyflow/JAX 镜像，两容器共享本机回环网络及数据盘。按已有环境将下列目录加到 PYTHONPATH，保留各自的包路径。

```bash
export PYTHONPATH="/nav/src:/nav/refs:/nav/refs/ScaleNav/src:/nav/refs/open_solved_jepa/src:/nav/refs/SADL/src/model:$PYTHONPATH"

# PyTorch 容器。若测试文本已有缓存，可以直接执行最后一行
python scripts/cache_vla_text.py --source /nav/refs/ScaleNav --wan /nav/models/Wan2.2-TI2V-5B --output /nav/runs/vla/text
python scripts/cache_reflected_text.py --source /nav/refs/ScaleNav --wan /nav/models/Wan2.2-TI2V-5B --benchmark --output /nav/runs/dec20/reflected-eval.pt
python scripts/metric_suite.py serve release --port 20120
```

服务启动后，在仿真容器运行。默认顺序执行 8 个分片。可由多个容器分别指定 `--shard 0` 至 `--shard 7`，全部完成后合并一次。只有 `release` 等发布组可以直接用仓库中的上层权重。训练组需要完整检查点。脚本会校验哈希，旧配置结果不可混用。

```bash
python scripts/metric_suite.py eval release --port 20120
python scripts/metric_suite.py merge release
```

`release` 包含验证集单模型和三个种子的等权集成。集成共享同一帧视觉特征，平均还原后的航点与 STOP logit，策略编号 3 表示集成。`release-risk` 关闭换向恢复，`release-local-risk` 使用监督风险底层，`shuffle` 对缓存中的指令做固定错置。仅需要一个模型时直接启动 `scripts/serve_metric.py` 并指定 `--seeds 0`，不加 `--ensemble`。若要运行随附的单个监督对照，改用 `--checkpoints assets/metric-bc --seeds 2` 和 `--tof-checkpoint assets/tof/supervised-recovery.pt`。测试缓存通过原指令查表，其中没有目标坐标。

**自定义英语指令**可在单独文件中每行写一条，先编码再推理。以下服务不用于官方评测。调用方式见 [WaypointClient](../scale_nav/waypoint_client.py)，每条新任务应创建新会话并清零里程计。传感器的朝向和单位见[低层接口](tof_transition.md)。

```bash
python scripts/cache_reflected_text.py --instructions /nav/commands.txt --wan /nav/models/Wan2.2-TI2V-5B --output /nav/runs/user-commands.pt
python scripts/serve_metric.py --models /nav/models --checkpoints assets/metric --seeds 0 --controller transition \
  --tof-checkpoint assets/tof/transition-recovery.pt --custom --text /nav/runs/user-commands.pt \
  --mirrored /nav/runs/user-commands.pt --cuda-graph --port 20120
```

## 训练

1. 用[全量特征流程](full.md)和[上一轮流程](transition.md)准备原始模拟帧、标签、基础文本缓存与 `runs/full/sig-umt-0/pretrain.pt`。这次只复用其训练侧 UMT5 的 4096→768 投影。新视觉适配器与预测头重新训练。对于 2,600 条模拟示教，训练 618 个场景 2,460 条，验证 32 个场景 140 条。两者均与闭环 45 个场景无交集。
2. 图像编码保留两塔特征每个位置的配对，局部 4×4 每格投影到 48 维，另附全图 256 维。航点状态为 256 维。每个训练窗口以同一方向反射图像、文字、位移、角度和动作，从 `goto`、`diverse` 两个版本等概率采样。反射图像重新通过冻结编码器。验证只使用原图和 `diverse`。
3. 从 [上游中心化实现](https://github.com/vanwayplus/open_solved_jepa/blob/83d3af6bd679f65f5573591074dbd1e550533523/src/models.py#L112-L177) 加载 `CenteredTangentAlignHead`。文本去均值只用训练示教的两种表述及其镜像。中心化版本将手工方向提示的两维都置零。历史对照仍使用[原始版本](https://github.com/vanwayplus/open_solved_jepa/tree/fe5a80305fbfded21a6a9d4c81e4aad59253b38d)。本项目沿用动作条件预测、切向对齐和逆动力学目标，视觉塔、语言塔、航点与停车头均为导航适配。
4. 每个四帧窗口学习三次真实状态转移。前向预测为 `z_t + 0.2 F(z_t,a_t)`。`D` 包含前向 MSE、表示正则、局部逆动力学、0.6 倍目标逆动力学、0.4 倍反向动作损失、混合切向损失及意图到动作的耦合损失。细节见 [transition.py](../scale_nav/transition.py)。每条示教另抽首帧、中间帧和末段帧。`B` 为四倍窗口航点回归、停车分类、两倍额外帧回归、0.8 倍起点方向损失与 0.4 倍额外帧停车损失。监督对照只回传 `B`。转移组优化 `B + 0.35 D + 0.65 相邻航点一致性 + 0.25 额外帧距离变化误差`。因此比较包含一组训练约束，不能将效果单独归给一个损失。
5. AdamW、批量 192、8 轮、每轮 472 步。每种子按验证集 `0.5 全帧 + 0.3 首帧 + 0.2 近目标` 的米制误差选一轮。单模型再按同一标准选种子。每个模型用 5,474 个不同相邻对检查真实动作与错配动作及复制状态。

```bash
# PyTorch 容器
python scripts/metric_suite.py cache
for name in single bearing dual-free dual center-free; do
    python scripts/metric_suite.py train "$name" --seeds 0
done
for name in centered center-bc; do
    python scripts/metric_suite.py train "$name"
done
python scripts/metric_suite.py export centered --output /nav/runs/dec20/export
python scripts/metric_suite.py export center-bc
```

主实验用原始完整权重，按[试验清单](../scripts/metric_suite.py)逐一执行 `serve`、`eval`、`merge`。`old` 和 `previous` 对应历史结果 `vla/legacy` 和 `vla/combined`。低层训练见[低层复现](tof_transition.md)。目录不同时在独立输出目录映射相应输入。完整重训若需重新生成所有发布对照，请在独立工作副本里用新导出的三个上层和五个低层替换 `assets` 中的对应文件。浮点边界和不同依赖版本可能影响结果。

```bash
# 仿真容器，具备完整原始记录后生成汇总
python scripts/metric_suite.py summary --output /nav/runs/dec20/report
```

## 扰动试验

`noise`、`noise-bc`、`noise-local` 各自重复 `release`、`release-bc`、`release-local-risk` 的预选单模型和集成。相同任务的模型每步使用相同扰动序列。只在传感器数据送入控制器前注入噪声，动力学与碰撞判定使用原始状态。对有效 ToF 加标准差 3 cm 的独立高斯噪声并裁到 0–4 m，每格以 5% 概率丢失并置为 4 m。每回合前、右两轴分别采样标准差 3% 的比例偏差和标准差 0.002 rad/步的固定偏航偏差。每步另加两轴各 5 mm 和角度 0.005 rad 的独立高斯噪声。以上为合成扰动假设，未经实机标定。日志中的最小量程是扰动前的仿真值。
