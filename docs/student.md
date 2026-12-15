# 短程 VLN 学生复现

第一轮只用带动作的 ScaleNav 仿真示教。看[结果与失效分析](../reports/nav0.md)或返回[基线](../README.md)。模型直接使用 [open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa/tree/fe5a80305fbfded21a6a9d4c81e4aad59253b38d/src) 的混合切向损失和正则化封装，以及 [SADL](https://github.com/zju3dv/SADL/tree/45dc31a0c7019231932fe28dce28d49037a8cdda/src/model) 的四槽动作头、动作嵌入、投影层和自回归预测器。两个项目均按[锁定版本](../versions.lock.json)保存在外部目录，保留各自许可与来源声明。

## 数据与环境

在仓库根目录按[教师环境](teacher.md)准备 PyTorch、torchvision、Transformers、SentencePiece 和 einops。保留数据盘环境变量 `NAV_ROOT`、`TMPDIR`、`XDG_CACHE_HOME` 和 `HF_HOME`。学生不需要加载 5B 权重。仿真容器负责解码视频，PyTorch 进程直接从同一数据盘读取数组。已有仿真视频时，前三行只需在增加场景后重跑。

```bash
export NAV_GPU=4
./nav assets public
./nav replay --available
./nav python -m scale_nav.short_vln --source /nav/refs/ScaleNav \
    --simulation /nav/data/simulation --output /nav/data/short

export PYTHONPATH="$PWD:$NAV_ROOT/refs/open_solved_jepa/src:$NAV_ROOT/refs/SADL/src/model"
python scripts/fetch_student.py --root "$NAV_ROOT"
export LANG_CACHE="$NAV_ROOT/data/language.pt"
CUDA_VISIBLE_DEVICES=7 python scripts/cache_language.py --source "$NAV_ROOT/refs/ScaleNav" \
    --model "$NAV_ROOT/models/siglip-base-patch16-224" --output "$LANG_CACHE"
```

打包命令要求新的输出目录。所有样本取原始 `goto` 指令，每条最多 60 步、累计平移至多 7 m。复核视频摘要、4 Hz、帧数、动作和官方场景切分。使用双线性降采样得到 256×144 RGB。每个窗口为连续四个真实帧，步长一帧，不跨回合。训练统计只对每个物理动作取一次，首帧前一命令为物理零。末帧 STOP=1 且无目标动作。其余帧 STOP=0。验证帧在指标中各计一次。

冻结 [SigLIP 文本塔](https://huggingface.co/google/siglip-base-patch16-224)并缓存 768 维向量。指令按原文查表，模型内再做单位范数归一化。缓存包括原始示教中的 646 条不同指令，未读取测试任务。服务器遇到未知指令时会报错，使用新指令须先用同一编码器扩展缓存。

## 训练与对照

```bash
export RUN="$NAV_ROOT/runs"
for kind in bc jepa; do
    CUDA_VISIBLE_DEVICES=7 python scripts/train_student.py --kind "$kind" \
        --data "$NAV_ROOT/data/short" --language "$LANG_CACHE" \
        --backbone "$NAV_ROOT/models/resnet18-f37072fd.pth" \
        --seed 0 --steps 800 --batch-size 64 --interval 100 --output "$RUN/nav0-$kind"
    CUDA_VISIBLE_DEVICES=7 python scripts/probe_student.py \
        --data "$NAV_ROOT/data/short" --language "$LANG_CACHE" \
        --checkpoint "$RUN/nav0-$kind/best.pt" --output "$RUN/nav0-$kind/probe.json"
done
```

训练输出目录须不存在。已有训练可直接用 `best.pt` 做下方评测。每个目录还包含 `config.json`、`metrics.jsonl`、`best.json`、`last.json`、`last.pt`。检查点只供推理，不含优化器状态。按验证集三轴标准化 MAE 均值最低选取，记录第 1 步、每个间隔和末步。单卡加载整个短程子集，样本规模显著增加时需改为分批解码或流式读取。

- 使用 `--overfit --steps 300 --interval 50` 将训练和离线诊断限定在首四条入选训练示教。闭环改用 `--scene 0007_840137 --limit 4`。此模式只检查拟合，不运行上面的独立验证扰动脚本。
- 主实验种子为 0、1、2。每种配置使用同样的分窗、采样种子和批量，替换 `--seed` 时也更换输出目录。采样有放回。优化器为 AdamW，学习率 0.0003，预热后余弦下降，权重衰减 0.001，梯度裁剪 1.0，使用 BF16 混合精度。
- 两个独立消融分别用 `--history-noise 0.25` 在归一化历史上加高斯噪声，或用 `--history-dropout 0.5` 将整条历史命令随机替换成物理零。二者只影响训练时动作头的历史输入，动力学条件与监督动作保持原值。

### 单目导航适配

ResNet-18 取到 layer3，以动态 SpatialSoftmax 提取 64 个关键点并拼接 256 维全局视觉特征。投影到 256 维状态后，把状态和语言送入导航意图头。动作头以当前状态、意图、逐元素乘积、上一条命令的嵌入为输入，在线取高斯均值。BC 端到端学习动作，复用同样的策略结构。两者分别约有 1,365 万和 865 万训练参数。

JEPA 增加四层动作条件预测器。训练时对相邻状态差做局部动作监督和切向对齐，采用上游 cosine、L1、norm、CKA 与 pairwise delta，权重为 1、2、1、0.6、0.5。SIGReg 与 SADL bridge 各为 0.08。语言分支的状态、切向标签均停止梯度，局部变化分支保留视觉梯度。未使用 EMA、双目复制、机械臂词轴或初始帧锚点。推理只执行当前观测编码、意图与动作、停止头。

独立 STOP 头以截断梯度的状态、意图和语言作为输入。按训练窗口内负正样本比设置 BCE 正类权重。离线按单帧概率 0.5 统计。在线默认连续两帧超过或等于 0.5 才立即停止，第一次超过阈值仍执行命令。该规则可能延迟末帧停止，另用 `--stop-confirmations 1` 诊断。没有到达目标自动停止。

## 闭环诊断

在 PyTorch 环境启动服务。一次只加载一份权重，在另一终端运行评测。

```bash
CUDA_VISIBLE_DEVICES=7 python scripts/serve_student.py \
    --checkpoint "$RUN/nav0-jepa/best.pt" --language "$LANG_CACHE" --port 8630
```

```bash
NAV_GPU=5 ./nav diagnose --scene 0047_839892 --mode dynamics --policy student \
    --selection /nav/data/short/manifest.json --url http://127.0.0.1:8630 \
    --stop-threshold 0.5 --stop-confirmations 2 --max-steps 100 --output /nav/runs/loop-jepa
```

动作单位为前移米、右移米、顺时针弧度，下一帧使用实际下发的限幅命令。BC 替换检查点和结果目录即可。改用 `--mode kinematic` 可以检查动力学影响。终点距离来自专家轨迹，策略只能访问 RGB、语言及上一条命令。输出包含每步停止概率、轨迹与视频。
