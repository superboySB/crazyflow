# 全量 ScaleNav 数据与短程 VLN 消融

目标是把[官方训练数据](https://github.com/MachEmbodied/ScaleNav/blob/40b74e2e83948d76623d17067d7644a46a6d08dc/docs/DATA.md#full-training-data)用于单相机导航学生的比较。教师直接使用发布版 5B 权重。学生复用 open_solved_jepa 的动作条件预测器、SADL 正则和动作分布损失，用导航意图头代替 LIBERO 的词义分解，并单独学习停车。教师与学生的输入、参数和训练目标均有差异。[参数拆分](../reports/parameters.md)及[独立测试方法](full_evaluation.md)提供具体口径。

## 数据与隔离

| 用途 | 训练 | 验证 | 最终测试 |
|---|---|---|---|
| 互联网预训练 | 13,605 视频，18,184 段，310,356 个标注帧 | 42 视频，65 段，1,737 个标注帧 | 不使用 |
| 3DGS 示教 | 618 场景，2,460 条，97,887 帧 | 32 场景，140 条，5,614 帧 | 不使用 |
| HabitatGS-LN | 不使用 | 不使用 | 45 场景，157 个闭环任务 |

数据来自 [ScaleNav-Data](https://huggingface.co/datasets/Yangyihui/ScaleNav-Data)、ScaleNav 固定版标注和 [InteriorGS](https://huggingface.co/datasets/spatialverse/InteriorGS)。互联网按原视频 ID 隔离。三组室内场景 ID 两两不相交。验证有 109 条示教的指令原文也在训练里出现过，另有 31 条未出现过。最终测试原文与两种训练语料都没有完全相同的字符串。按训练集统计指令中心、投影和动作均值方差。验证选检查点，独立测试只用于算分。此检查无法排除基础模型预训练中看过相似图像或语义，也不能保证学生没有过拟合。

### Docker 与文件

以下命令从已挂载到 `/nav/src` 的项目目录执行。按[环境](runtime.md)和[教师](teacher.md)、[学生](student.md)说明使用容器，数据盘挂载到 `/nav`，指定 `HOME`、`TMPDIR`、缓存和依赖安装目录均在该卷。仿真镜像需要 Crazyflow、JAX、splax、PyAV 和 ScaleNav 的 `src`。训练镜像需要 PyTorch、torchvision、Transformers、timm、PyAV、open_solved_jepa 的 `src` 和 SADL 的 `src/model`。固定版本见 [versions.lock.json](../versions.lock.json)。每个 GPU 容器只映射一张物理卡，在容器中使用逻辑卡 0。

```bash
export SRC=/nav/refs/ScaleNav
export DATA=/nav/data
export OUT=/nav/runs/full
export PYTHONPATH="/nav/src:$SRC/src:${PYTHONPATH:-}"
python "$SRC/scripts/prepare_data.py" internet --subset full --split all \
    --source "$DATA" --output "$DATA/internet/full" --instructions goto --download
```

仅在下载受限文件的容器里把具备读取权限的令牌文件只读挂载到 `/run/secrets/hf`。不必执行交互登录。以下命令准备 650 个示教场景、45 份测试目标标签和 39 个非公开转换场景的压缩 PLY。其余 6 份测试视觉资产复用[已校验的公开转换](data.md)，45 份独立网格按 [full_evaluation.md](full_evaluation.md) 放在 `$DATA/interior/navmeshes`。下载器从固定 revision 核对大小与 SHA-256，重跑时校验已下载文件，从部分文件的末尾续传。

```bash
python scripts/download_interior.py --source "$SRC" --output "$DATA/interior"
```

跨机器同步时可以把发送容器的 `python scripts/stream_interior.py send "$DATA/interior"` 标准输出经 SSH 传给接收容器的 `python scripts/stream_interior.py receive "$DATA/interior"` 标准输入。接收端另外放置相同的 `inputs.json` 给转换器。发送端可分片，接收端按哈希验证每个文件后原子发布。服务器不需要密钥。

```bash
bash docker/scene-tools.sh /nav/envs/scene-tools
export PATH="/nav/envs/scene-tools/node-v22.17.0-linux-x64/bin:/nav/envs/scene-tools/node_modules/.bin:$PATH"
python scripts/convert_scenes.py --source "$SRC" --root "$DATA/interior" \
    --public "$DATA/scenes" --workers 6
python scripts/convert_scenes.py --source "$SRC" --root "$DATA/interior" \
    --public "$DATA/scenes" --verify-only
```

示教场景保留高阶球谐，测试场景按基准资产合同转换。相机坐标保持 Habitat Y-up。回放使用记录的光心、朝向、视场角和偏移，输出 512×288、4 Hz 视频。可对以下回放命令追加 `--shards 4 --shard "$INDEX"`，每个仿真进程使用不同的 0 至 3 编号。只有完整打包通过才能开始正式训练。接近纯色的非黑帧保留并单独记入低对比度清单。

```bash
python scripts/replay_full.py --source "$SRC" --scenes "$DATA/interior/scenes" --output "$DATA/full"
python scripts/pack_full.py --source "$SRC" --output "$DATA/full"
python scripts/check_full.py --source "$SRC" --scenes "$DATA/interior/scenes" \
    --output "$DATA/full" --decode-all
```

## 六种编码器与两组对照

| 标识 | 冻结视觉 | 冻结文本 | 学习方法 |
|---|---|---|---|
| nav0 | ResNet-18 至 layer3 | SigLIP | 视频预训练 + JEPA |
| nav1 | ResNet-18 至 layer3 | UMT5-XXL | 视频预训练 + JEPA |
| nav2 | SigLIP Base | SigLIP | 视频预训练 + JEPA |
| sig-umt | SigLIP Base | UMT5-XXL | 视频预训练 + JEPA |
| dino-sig | DINOv2 Base | SigLIP | 视频预训练 + JEPA |
| nav3 | DINOv2 Base | UMT5-XXL | 视频预训练 + JEPA |
| sim-jepa | ResNet-18 至 layer3 | SigLIP | 只用示教更新 JEPA |
| sim-bc | ResNet-18 至 layer3 | SigLIP | 只用示教更新 BC |

先按[文本与评测说明](full_evaluation.md)准备三个集合、两种文本特征，并按[教师](teacher.md)和[学生](student.md)说明准备 Wan、ResNet 及相关依赖。训练与在线评测复用同一个 `FrozenVision`，直接解码原始回放视频，ResNet 输入 144×256，两种 ViT 输入 224×224。保留 4×4 空间网格和一个全局向量。不同视觉主干的分辨率和适配器输入宽度不同，视觉对比包含这两项影响。

文本端使用 SigLIP 的 768 维向量，或对 UMT5 的有效 token 求均值得到 4,096 维向量。先单位化，再按互联网和模拟训练指令并集的去重原文计算中心。UMT5 另做固定的 768 维 PCA 投影。二者再次单位化，输入策略时乘 16。两个纯示教对照共用相同的 SigLIP 中心，只读取 nav0 检查点中的固定文本变换，不载入其视频预训练网络权重。文本比较同时覆盖了汇聚和降维方式，不能据此推断原版 ScaleNav 逐 token 交叉注意力的表现。

```bash
export PYTHONPATH="/nav/refs/open_solved_jepa/src:/nav/refs/SADL/src/model:$PYTHONPATH"
for STREAM in internet simulation; do
    python scripts/full_features.py --source "$SRC" --root "$DATA" --models /nav/models --stream "$STREAM"
done
python scripts/pretrain_full.py --source "$SRC" --root "$DATA/full" --output "$OUT" \
    --variants nav0 nav1 nav2 nav3 sig-umt dino-sig
python scripts/train_full.py --source "$SRC" --root "$DATA/full" --output "$OUT" \
    --variants nav0 nav1 nav2 nav3 sig-umt dino-sig sim-jepa sim-bc
```

- 互联网片段不含动作。划分四个时间区间并轮换采样偏移，14 轮覆盖所有标注训练帧。意图头预测片段首尾的隐状态差，使用多正样本对比损失、切向损失和 SADL 正则，不生成伪动作或停车标签。每个随机种子 2,002 步。
- 示教每条轨迹切成连续四帧，训练集共有 90,507 个窗口。末帧动作掩码排除终止位，停止头单独学习该位。JEPA 联合优化动作、停止、下一状态预测、局部动作、切向损失和正则。BC 只学习动作与停车。
- 所有配置使用种子 0、1、2。每轮全量随机排列，末批不足 128 时从该轮开头补足。六轮共 4,248 步。AdamW 峰值学习率 0.0003，权重衰减 0.001，25 步预热，余弦衰减，梯度范数上限 1。按 32 个验证场景全部 5,474 个有效动作的三轴标准化 MAE 最小值选择检查点。
- 此轮采用固定视觉特征。[首轮小样本](../reports/nav0.md)会更新 ResNet，训练集和评测口径也不同，无法用两轮数值之差单独衡量数据规模效应。

## 验证与闭环

每次训练保留 `best.pt`、`last.pt`、`selected.json`、配置及逐轮指标。用 `scripts/check_generalization.py --source "$SRC" --root "$DATA/full" --output "$OUT" --policies nav0-0 nav1-0` 形式对所有检查点重新计算训练和留出动作误差。清空动作历史或替换指令的测试保留原专家标签，用于敏感度诊断。指令替换后对应的新目标未重新标注。

按[闭环评测步骤](full_evaluation.md)每个种子在 `$OUT/eval-0`、`eval-1`、`eval-2` 各运行一次，策略名统一为 `标识-种子`。每个进程加 `--checkpoints "$OUT" --binary` 检查服务所用权重哈希，使用本机原始 RGB 二进制请求。每个种子按 45 个场景分成 8 个分片，完成后执行合并。独立运行两个有状态的 `scripts/serve_teacher.py` 服务，将 `scripts/evaluate_teacher.py` 的两个分片写入 `$OUT/teacher` 并合并。学生采用概率 0.5、连续两帧确认的停车规则，教师沿用发布的运动停止规则。每条任务上限 100 步，固定高度、稳定相机，必须模型主动停下并满足官方语义目标才计成功。平面导航网格上的碰撞和距离计算与原 Habitat 模拟器实现有差异。

```bash
python scripts/summarize_full.py --source "$SRC" --root "$OUT" --output reports
```

汇总检查每个种子的任务键、检查点、验证误差和参考路径长度。先对同一任务取种子平均，再以场景为单位成对有放回抽样 10,000 次，统计成功率和路径效率差值的 95% 百分位区间。区间衡量固定种子下的跨场景波动，未校正多重比较。
