# 用一张固定目标图训练和评测短程导航

[实验结果](../reports/image_goal.md) · [数据和 Docker 环境](full.md) · [评测约定](full_evaluation.md)

## 输入和任务

[open_solved_jepa 的动作分支](https://github.com/vanwayplus/open_solved_jepa/blob/fe5a80305fbfded21a6a9d4c81e4aad59253b38d/src/models.py#L382-L408)以视觉目标状态或语言特征为条件。原版视觉目标还包含机械臂双相机和本体状态。[离线评测](https://github.com/vanwayplus/open_solved_jepa/blob/fe5a80305fbfded21a6a9d4c81e4aad59253b38d/src/eval_offline.py#L143-L158)采用示教末尾状态，[MuJoCo 闭环](https://github.com/vanwayplus/open_solved_jepa/blob/fe5a80305fbfded21a6a9d4c81e4aad59253b38d/src/eval_mujoco.py#L147-L161)可以按时间取专家轨迹上往后 25 步的状态。

这里沿用 `visual_intact` 的计算式 `(z_goal - z_current) / 5`，用同一视觉主干、空间适配器和投影器编码两张 RGB。策略只接收当前画面、整段固定的一张目标图和上一步动作。训练使用每条示教最后一帧。闭环测试时，HabitatGS-LN 只给目标位置，没有指定唯一目标图或终点朝向。我们在仿真中从该位置沿起点指向目标的方向渲染一张 512×288 RGB。使用相机原有的高度、俯仰、前向偏移和水平视角。每条任务固定一张图，不随进度更新。服务通过内容哈希取图。文字只用于核对数据和显示，策略没有文字输入、地图、目标坐标、专家动作或未来帧。用已知终点生成目标图增加了任务信息，成绩应单列。

[训练脚本](../scripts/train_image_goal.py)沿用 2,460 条示教的 90,507 个四帧窗口。冻结每帧 17 个视觉特征，学习 JEPA 前向预测、SADL 正则、目标和局部动作、反向动作与 STOP。反向指令在下一帧机体坐标系计算，损失权重 0.35。没有文字损失或 ScaleNav 互联网片段预训练。种子 0、1、2，batch 128，6 轮 4,248 次更新，按 140 条验证示教的标准化动作 MAE 选择检查点。

停车头从当前、目标表示和绝对差学习二分类。备选方案取当前和目标图 17 对冻结特征的余弦相似度均值。在 32 个验证场景的 5,614 帧上，用距示教终点水平距离 ≤0.75 m 作正例，选取平衡准确率最高的阈值，平手取最高阈值。两种方式都要连续两次判停。0.75 m 仅用来校准，不改变闭环成功判据。判断是否成功仍用目标轮廓或门口网格距离以及策略主动停车。

## 复现实验

按[全量数据说明](full.md)在数据卷上完成仿真示教的渲染、打包、视觉权重和 45 个独立测试场景的准备。可跳过语言特征和互联网视频。以下命令在各自 Docker 容器的 `/nav/src` 内执行，数据卷挂载在 `/nav`。训练与服务使用 PyTorch 镜像，渲染和飞行使用仿真镜像。两个容器共享本机回环网络。每个终端先执行以下 Bash 设置。

```bash
export SRC=/nav/refs/ScaleNav DATA=/nav/data OUT=/nav/runs/image-goal
export GOALS=$DATA/image_goals/benchmark
export PYTHONPATH="/nav/src:$SRC/src:/nav/refs/open_solved_jepa/src:/nav/refs/SADL/src/model:$PYTHONPATH"
names=({resnet,siglip,dinov2}-{0,1,2})
```

仿真容器一次性生成目标图与几何检查记录。训练和验证不读取这个目录。

```bash
python scripts/render_image_goals.py --source "$SRC" --data "$DATA/interior" --output "$GOALS"
```

训练容器中如果已备好仿真视觉特征，可跳过第一条命令。显存不足时可拆分 `--runs`，各次使用不同的模型名。

```bash
python scripts/full_features.py --source "$SRC" --root "$DATA" --models /nav/models --stream simulation
python scripts/train_image_goal.py --source "$SRC" --root "$DATA/full" --output "$OUT" --runs "${names[@]}"
python scripts/check_image_stop.py --source "$SRC" --root "$DATA/full" --runs "$OUT"
python scripts/calibrate_image_stop.py --source "$SRC" --root "$DATA/full" --output "$OUT/proximity.json"
```

以下示例一次评测一种停车方式。先在两个终端设置同一个模式，跑完 `eval` 后结束服务，改用 `proximity-test` 重复。两次都使用训练时选择的同一份权重。

```bash
mode=eval
stop=()
if [[ $mode == proximity-test ]]; then
    stop=(--visual-stop "$OUT/proximity.json")
fi
policies=()
clients=()
for i in "${!names[@]}"; do
    name=${names[$i]}
    policies+=(--policy "$name=$OUT/$name/best.pt")
    clients+=(--policy "$name=http://127.0.0.1:$((19460+i))")
done
```

在 PyTorch 容器中启动服务。

```bash
python scripts/serve_image_goal.py --root "$DATA/full" --models /nav/models \
    --goals "$GOALS" --port 19460 --cuda-graph "${stop[@]}" "${policies[@]}"
```

在仿真容器中评测。示例使用单个进程。本次实验分成 8 份，分别加 `--shards 8 --shard 0` 至 `--shards 8 --shard 7`。分片评测后，去掉策略列表参数，保留目标图和停车校准参数，执行 `--shards 8 --merge`，再跑轨迹诊断。

```bash
python scripts/evaluate_full.py --source "$SRC" --data "$DATA/interior" \
    --image-goals "$GOALS" --output "$OUT/$mode" --checkpoints "$OUT" \
    --mode dynamics --binary --videos 2 --max-steps 100 --stop-confirmations 2 \
    --stop-threshold 0.5 "${stop[@]}" "${clients[@]}"
python scripts/image_goal_reach.py --source "$SRC" --data "$DATA/interior" \
    --results "$OUT/$mode/episode_results.jsonl" --output "$OUT/$mode"
```

两轮均完成后生成汇总。脚本检查完整任务覆盖、目标图与模型的哈希、验证选模、配对任务和主动停车约束。每条任务先对三个种子取平均，再按场景有放回重采样 10,000 次。

```bash
python scripts/summarize_image_goal.py --source "$SRC" --root "$OUT" --goals "$GOALS" --output reports
```
