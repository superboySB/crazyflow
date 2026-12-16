# 全量指令缓存与 HabitatGS-LN 评测

## 准备模型和指令

以下命令在 Docker 容器内从 `/nav/src` 执行，数据盘挂载为 `/nav`。按[运行环境](runtime.md)把缓存和临时文件留在数据盘，编码依赖见[教师环境](teacher.md)。下载器按固定版本获取公开模型并逐文件核验 SHA-256。只需视觉模型时加 `--models dinov2`。

```bash
export PYTHONPATH="/nav/src:/nav/refs/ScaleNav/src:${PYTHONPATH:-}"
python scripts/fetch_full_models.py --root /nav
python scripts/fetch_full_models.py --root /nav --verify-only
HF_HUB_OFFLINE=1 python scripts/cache_full_text.py --source /nav/refs/ScaleNav \
    --weights /nav/models --output /nav/data/full/text --keep-tokens
```

三个集合独立编码，按原始指令查表。多个样本可以共用同一向量。训练按各自官方划分读取 `simulation` 与 `internet` 的训练样本。测试服务单独使用 `benchmark` 缓存，测试指令不参与优化和选模。

| 文件名前缀 | 指令来源 | 条目 | 不同原文 |
|---|---|---:|---:|
| `simulation` | 官方模拟示教的 `goto` | 2,600 | 646 |
| `internet` | 官方互联网片段的 `goto` | 18,249 | 5,186 |
| `benchmark` | HabitatGS-LN 的 `instruction` | 157 | 155 |

两种文本编码器都冻结，并关闭 dropout。每个 `*-siglip.pt` 保存 SigLIP 文本塔未经归一化的 768 维输出，`*-umt5.pt` 保存 Wan UMT5-XXL 编码器的 4,096 维均值向量。后者在 FP32 下按有效 token 求均值，含 EOS，排除填充。两者都是 `dict[str, Tensor]`，向量为一维 FP32。指定 `--keep-tokens` 后还会为模拟和评测集合保存 `*-umt5-tokens.pt`，形状为 `[有效长度,4096]`，类型为 BF16。

[facebook/dinov2-base](https://huggingface.co/facebook/dinov2-base/tree/f9e44c814b77203eaa57a6bdbbd535f21ede1415) 的权重存于 `/nav/models/dinov2-base`。文件 `model.safetensors` 的 SHA-256 为 `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841`。配置文件和文本模型的校验值见[下载脚本](../scripts/fetch_full_models.py)及其引用的常量。

## 多模型推理服务

在单卡 PyTorch 容器里执行下列示例。训练时的视觉权重、上游代码和缓存都从数据盘读取。每份 `best.pt` 来自完整训练流程，包含模型状态、动作统计量和仅用训练指令拟合的文本投影。检查点的 `kind` 字段指定 BC 或 JEPA，省略时按 JEPA 加载。

```bash
export PYTHONPATH="/nav/src:/nav/refs/open_solved_jepa/src:/nav/refs/SADL/src/model:${PYTHONPATH:-}"
HF_HUB_OFFLINE=1 python scripts/serve_full.py \
    --root /nav/data/full --models /nav/models --text-split benchmark \
    --port 8660 --cuda-graph \
    --policy nav0-0=/nav/runs/full/nav0-0/best.pt \
    --policy nav1-0=/nav/runs/full/nav1-0/best.pt
```

按传入顺序，`nav0-0` 监听 `127.0.0.1:8660`，`nav1-0` 监听 `127.0.0.1:8661`。追加 `--policy` 会继续顺延端口。服务在全部模型加载完成后同时开放端口。每个端口的 `GET /health` 返回名称、变体、种子、epoch、检查点 SHA-256、文本集合和 CUDA Graph 开关，运行评测前可用 `curl -fsS http://127.0.0.1:8660/health` 查验。模拟回放诊断改用 `--text-split simulation`。指定集合内找不到原文会返回 HTTP 400。

同类视觉编码器只载入一份。每个端口独立持有动作模型、文本投影后的向量和输入缓冲。原始 RGB 保持 512×288、uint8，经训练时的 `FrozenVision` 变换得到空间和全局特征。上一命令先按训练统计量归一化，输出恢复为前移米、右移米和顺时针弧度。服务只返回本帧动作和停止概率，客户端维护连续停止计数。可选的 `--cuda-graph` 在启动时预热并对照同输入的常规推理结果。省略该参数可使用常规推理。

## 评测目录与策略

在仿真容器运行评测。每个场景都需完整的三项资产，脚本会根据固定版本的官方清单核验文件、检查训练和验证场景与评测场景的交集，并构造可评分的语义目标。

```text
/nav/data/interior/
  scenes/<scene>.gs.ply
  navmeshes/<scene>.navmesh
  labels/<scene>.json
```

预先启动各策略服务，容器之间共享本机回环网络。每个 `--policy` 给出名称和支持 `POST /act` 的本机服务地址。请求仅含当前 RGB、指令和上一条实际下发命令。响应含 `delta` 和 `stop_probability`。服务需支持独立、无状态的单帧请求。实际权重由服务管理，建议把检查点标识写进策略名，防止同名服务在分片之间或恢复期间换用其他权重。

```bash
export PYTHONPATH="/nav/src:/nav/refs/ScaleNav/src:${PYTHONPATH:-}"
python scripts/evaluate_full.py --source /nav/refs/ScaleNav --data /nav/data/interior \
    --output /nav/runs/benchmark-one --policy nav0-0=http://127.0.0.1:8660 \
    --policy nav1-0=http://127.0.0.1:8661
```

默认使用 Crazyflow 动力学和稳定虚拟相机，每个回合最多执行 100 步，每步 0.25 秒。连续两次停止概率达到 0.5 才立即停车，第一次达到阈值仍执行动作。可用 `--mode kinematic` 做运动学对照，或通过 `--max-steps`、`--stop-threshold`、`--stop-confirmations` 设置事先选定的协议。默认不录视频，加 `--videos 2` 后记录每个策略在全局排序前两个任务上的视频。

## 并行、恢复和合并

分片按场景名排序后交错分配，同一场景只加载一份相机和导航网格。每个进程复用一个 Flight 对象，每个任务和策略调用前重置飞行状态和停止计数。在两个各映射一张 GPU 的仿真容器中运行下列命令，分别把 `SHARD` 设为 0 和 1。两个容器共用同一个输出目录。各分片可以用不同端口访问相同的策略。

```bash
python scripts/evaluate_full.py --source /nav/refs/ScaleNav --data /nav/data/interior \
    --output /nav/runs/benchmark-two --shards 2 --shard "$SHARD" --videos 2 \
    --policy nav0-0=http://127.0.0.1:8660 --policy nav1-0=http://127.0.0.1:8661
```

每个分片的 `shard-<编号>/records` 目录按回合和策略保存完整记录。异常会终止当前进程。修复后用同一命令恢复，已落盘的回合经过校验后跳过。更换模型、协议或分片数时使用新输出目录。全部分片完成后执行一次合并，合并阶段无需 GPU 或推理服务。

```bash
python scripts/evaluate_full.py --source /nav/refs/ScaleNav --data /nav/data/interior \
    --output /nav/runs/benchmark-two --shards 2 --merge
```

`episode_results.jsonl` 每行包含一条任务和策略的结果，保留每步预测、限幅命令、实际位移、机体位姿、停止概率、延时与碰撞信息。合并会检查每个分片的协议、策略名和任务覆盖，拒绝缺失、重复或错配的记录。根目录 `summary.json` 中 `scope=full` 表示覆盖 45 个场景的 157 个任务，`scope=shard` 只描述该分片。每个策略的 SR 和 SPL 对全部任务逐条求均值。成功需要模型停车并满足官方目标条件，碰撞和超时计为失败。此处采用 Crazyflow 动力学或运动学、3DGS 渲染和平面网格碰撞终止，报告结果时需注明仿真后端。

## 复现八组对比

每张卡用独立容器启动一个学生服务，例子使用种子 0。另两次训练同理替换种子。每台服务可供同卡多个仿真分片共享。相同种子下两个服务的策略顺序必须与各自客户端对应。

```bash
OUT=/nav/runs/full
SEED=0
PORT=19160
NAMES=(nav0 nav1 nav2 sig-umt dino-sig nav3 sim-bc sim-jepa)
WEIGHTS=()
for MODEL in "${NAMES[@]}"; do
    NAME="$MODEL-$SEED"
    WEIGHTS+=(--policy "$NAME=$OUT/$NAME/best.pt")
done
python scripts/serve_full.py --root /nav/data/full --models /nav/models --cuda-graph \
    --text-split benchmark --port "$PORT" "${WEIGHTS[@]}"
```

在仿真容器内设定相同的 `OUT`、`SEED`、`PORT` 和 `NAMES`。每个进程设定一个 `SHARD`，依次覆盖 0 至 7。运行时用 `--checkpoints` 对照检查点选择记录和 `/health`，核验模型、种子、轮数、文本集合和权重 SHA-256，合并阶段拒绝使用不同权重的分片。`--binary` 通过本机 `/act-binary` 传递原始 RGB，减少逐帧 JSON 编码的耗时。种子 0 录制清单开头的两个任务，其他种子将 `VIDEOS` 设置为 0。

```bash
CLIENTS=()
VIDEOS=2
for I in "${!NAMES[@]}"; do
    CLIENTS+=(--policy "${NAMES[I]}-$SEED=http://127.0.0.1:$((PORT + I))")
done
python scripts/evaluate_full.py --source /nav/refs/ScaleNav --data /nav/data/interior \
    --output "$OUT/eval-$SEED" --shards 8 --shard "$SHARD" --videos "$VIDEOS" \
    --mode dynamics --max-steps 100 --stop-confirmations 2 --stop-threshold 0.5 \
    --checkpoints "$OUT" --binary "${CLIENTS[@]}"

# 所有分片完成后只合并一次
python scripts/evaluate_full.py --source /nav/refs/ScaleNav --data /nav/data/interior \
    --output "$OUT/eval-$SEED" --shards 8 --merge
```

教师保留各自的时序状态，每个教师进程只能连接一个评测分片。按[教师服务说明](teacher.md)分别启动两个 `scripts/serve_teacher.py`，将 `PORT` 设为相应服务端口，`SHARD` 取 0 或 1。教师保存全部视频并按哈希复核。

```bash
python scripts/evaluate_teacher.py --source /nav/refs/ScaleNav --data /nav/data/interior \
    --output "$OUT/teacher" --url "http://127.0.0.1:$PORT" --shards 2 --shard "$SHARD" --max-steps 100
# 两个分片完成后执行
python scripts/evaluate_teacher.py --source /nav/refs/ScaleNav --data /nav/data/interior \
    --output "$OUT/teacher" --shards 2 --merge
```
