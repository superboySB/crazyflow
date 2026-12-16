# 从语言和前视 RGB 预测局部航点

[闭环成绩](../reports/waypoint.md) · [四向 ToF 训练](tof_policy.md) · [仿真和视觉预训练](full.md)

## 架构

本实验借鉴 [VLA-AN](https://arxiv.org/pdf/2512.15258) 的高层目标和低层局部修正分工。任务是固定高度室内短程导航。高层预测一个二维相对终点，低层跟踪并调整，偏航由航点方向计算。没有使用论文的 3D 航点序列、原模型权重、EGO-Planner 或真实飞行器。高层和局部控制器分别训练，其中纯网络局部策略直接由 ToF、航点和动作状态选择控制命令。

**训练。** 复用 SigLIP Base 视觉特征、UMT5 文本投影以及三份语言版对应种子的互联网视频预训练初始化。以每条示教最后的机体位置为参考，计算它在当前机体坐标的前向和右向分量。监督信号是直线相对位移，示教中的绕行点不会成为下一航点标签。训练样本仍来自专家分布，图像和运动历史可能携带避障信息。训练时使用 4 帧窗口、起始帧和终点帧，90,507 个窗口，batch 128，6 轮。验证选模按全部帧、起点帧、近终点帧平均位移误差取 0.5、0.3、0.2 加权和的最小值。停车头学习是否在示教终点水平 0.75 米内。闭环仍用原语义成功条件。

**JEPA 辅助目标。** 基于 [open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa) 的潜变量预测思路，训练时加入动作条件下一步表征预测，语言条件终点相对表征预测和 SADL 正则。监督对照保留相同前向、初始化和数据顺序，只对航点、起点辅助航点和停车损失反传。两者都保留已有互联网视频预训练，因此这项对照只衡量模拟示教微调阶段的辅助损失。

**推理。** 4 Hz 输入当前帧、起点帧表示、当前相对起点的偏航、缓存指令特征，以及从原始指令中抽取的显式左右方向提示。打乱指令时一同替换文本嵌入和方向提示，对排序后的不同指令采用固定种子 231 的随机循环置换。里程计使用仿真中实际实现的相邻帧相对位移和转角，未加噪声。起点采用网络估计，此后先用里程计把前一航点转换到当前坐标，再按 92% 历史、8% 新观测融合。距离估计不超过 0.65 米或停车概率至少 0.5 时发出停车请求，连续两次才停车。基本跟踪指令上限为每步前进 0.14 米、左右 0.05 米、偏航 0.23 弧度。既有动作基线没有同样的起点记忆、相对里程计、方向提示和停车规则，比较反映系统整体变化。

**环境。** 依照 [VL53L5CX 规格](https://www.st.com/en/imaging-and-photonics-solutions/vl53l5cx.html) 近似四个 8×8 阵列，在机体中心朝前、右、后、左布置，保持水平，4 米截断，65° 对角线视场。用 3DGS 不透明度及表面采样建立 4 cm 体素，按 2 cm 步长查询每个区域的中心射线。网络只接收距离，不接收体素、网格、目标真值或绝对姿态。网格只参与仿真判碰撞和计分。仿真读数不模拟反射率、多径、时延或真实安装误差。控制器和传感器接口详见[说明](tof_policy.md)。

## 运行

按[全量运行流程](full.md)准备同一批数据、冻结特征、文本投影和三份 `sig-umt-*/pretrain.pt`，无需重复训练基线。所有命令在以数据盘为 `/nav`、项目为 `/nav/src` 的 Docker 内执行，训练和服务使用 PyTorch，渲染与评分使用仿真容器。各终端先设置以下 Bash 变量。

```bash
export SRC=/nav/refs/ScaleNav DATA=/nav/data FULL=/nav/runs/full OUT=/nav/runs/waypoint
export PYTHONPATH="/nav/src:$SRC/src:/nav/refs/open_solved_jepa/src:/nav/refs/SADL/src/model:$PYTHONPATH"
```

仿真中独立检查测距。先建输出目录。

```bash
mkdir -p "$OUT"
python scripts/check_tof.py --source "$SRC" --data "$DATA/interior" --output "$OUT/tof-check.json"
```

在训练容器中执行以下命令。三组种子可分开跑。

```bash
python scripts/train_tof_policy.py --device cuda --output "$OUT/tof"
python scripts/train_waypoint.py --source "$SRC" --root "$DATA/full" --pretrained "$FULL" --output "$OUT"
python scripts/train_waypoint.py --source "$SRC" --root "$DATA/full" --pretrained "$FULL" \
    --output "$OUT/regression" --supervised-only
```

评测时两个终端都选同一组。第一轮使用 `jepa`，第二轮改为 `supervised`。两轮之间关闭前一轮服务。以下命令示例采用一个服务、一个仿真进程。

```bash
trial=jepa
dir=$OUT
modes=(direct tof brake net shuffle)
if [[ $trial == supervised ]]; then
    dir=$OUT/regression
    modes=(direct net)
fi
port=19660
clients=()
for seed in 0 1 2; do
    for mode in "${modes[@]}"; do
        name=wp-$mode-$seed
        if [[ $mode == direct ]]; then name=wp-$seed; fi
        clients+=(--policy "$name=http://127.0.0.1:$((port+${#clients[@]}/2))")
    done
done
```

在 PyTorch 容器中启动本地策略服务。

```bash
python scripts/serve_waypoint.py --root "$DATA/full" --models /nav/models \
    --checkpoints "$dir" --tof-checkpoint "$OUT/tof/best.pt" --port "$port" \
    --cuda-graph --modes "${modes[@]}"
```

在仿真容器中运行。实际使用两个服务，起始端口 19660、19680，分别对应 GPU 6、7。共 8 个仿真进程，各自加 `--shards 8 --shard i`，其中 i 为 0 至 7，按奇偶使用不同服务。分片全部完成后以相同输出目录和检查点参数替换策略列表为 `--shards 8 --merge`，再做轨迹诊断。

```bash
python scripts/evaluate_waypoint.py --source "$SRC" --data "$DATA/interior" \
    --output "$dir/eval" --mode dynamics --videos 2 --max-steps 100 \
    --stop-threshold 0.5 --stop-confirmations 2 --checkpoints "$dir" \
    --tof-checkpoint "$OUT/tof/best.pt" "${clients[@]}"
python scripts/image_goal_reach.py --source "$SRC" --data "$DATA/interior" \
    --results "$dir/eval/episode_results.jsonl" --output "$dir/eval"
```

两轮完成后验证各组的条件与覆盖范围。交互页面包含本地场景和轨迹数据，只放在忽略目录中。

```bash
python scripts/summarize_waypoint.py --source "$SRC" --root "$OUT" --full "$FULL" --output reports
python scripts/view_waypoint.py --source "$SRC" --data "$DATA/interior" --root "$OUT" --full "$FULL"
```
