# 导航模型的参数量

**ScaleNav 的 5B 是视频和动作网络的规模。** 发布版还依赖 Wan 的 UMT5-XXL 编码器与视频 VAE。只算文本塔，UMT5 的 5,680,910,336 个参数约为 SigLIP 的 51.52 倍。两者都可以为固定指令预先算好特征。参数倍数不能直接解释速度或导航表现。

## ScaleNav 发布版

| 组件 | 参数量 | 如何使用 |
|---|---:|---|
| UMT5-XXL 文本编码器 | 5,680,910,336 | 冻结，输出宽度 4,096 的 token 序列 |
| CausalChunkDiTModel | 5,012,199,363 | 按训练阶段更新不同模块 |
| Wan2.2 视频 VAE | 704,688,668 | 冻结，含编码器、解码器和连接层 |
| 全部权重 | **11,397,798,367** | 包含只在部分路径使用的权重 |

UMT5 包含 1,050,148,864 个词嵌入参数、4,630,757,376 个 Transformer 块参数和 4,096 个归一化参数。此处只统计 Wan 使用的编码器。

| 5B 模型内部 | 参数量 |
|---|---:|
| 30 个 Transformer 块 | 4,909,701,120 |
| 时间嵌入与投影 | 66,871,296 |
| 文本输入投影 | 22,026,240 |
| 动作嵌入 | 9,452,544 |
| 轨迹输出头 | 2,959,107 |
| 视频输入投影 | 592,896 |
| 视频输出头 | 596,160 |

5B 网络内部的文本投影接收 UMT5 的输出。它与外部文本编码器分开统计。视频预训练阶段只训练主干与视频头，动作对齐阶段只训练自注意力、动作嵌入和动作头，本仓库[实测对齐一步](alignment.json)有 1,145,426,691 个可训练参数。联合微调阶段开放整个 5B 网络。详见[原版训练配方](https://github.com/MachEmbodied/ScaleNav/blob/40b74e2e83948d76623d17067d7644a46a6d08dc/docs/TRAINING.md)和[发布权重](https://huggingface.co/Yangyihui/ScaleNav)。

## open_solved_jepa 原版

[LIBERO 双视角模型](https://github.com/vanwayplus/open_solved_jepa/blob/fe5a80305fbfded21a6a9d4c81e4aad59253b38d/src/models.py)使用同一套视觉权重处理两路输入。按[训练入口](https://github.com/vanwayplus/open_solved_jepa/blob/fe5a80305fbfded21a6a9d4c81e4aad59253b38d/src/train.py)的默认配置实例化，动作块为 5 步 × 7 维。

| 模块 | 参数量 | 主要用途 |
|---|---:|---|
| encoder | 3,401,089 | 共享的 ResNet-18 到 layer3 占 2,782,784，另有关键点、本体状态和融合层 |
| projector | 527,616 | 将观测投影到 256 维状态 |
| action_encoder | 300,524 | 编码动作块 |
| predictor | 4,473,088 | 用状态和动作预测后继状态 |
| pred_proj | 527,616 | 投影预测结果 |
| intent_actor | 3,226,694 | 根据当前状态、意图和历史预测动作 |
| tangent_head | 2,826,081 | 主实验中将指令映射为状态变化 |
| frame_head | 1,052,672 | 静态对齐对照实验使用 |
| 模型定义合计 | **16,335,380** | 含两套不同实验用的头 |
| platonic_intact 训练路径 | **15,282,708** | 扣除 frame_head |

[特征提取代码](https://github.com/vanwayplus/open_solved_jepa/blob/fe5a80305fbfded21a6a9d4c81e4aad59253b38d/src/dataset.py)单独加载 [Google SigLIP Base](https://huggingface.co/google/siglip-base-patch16-224) 并缓存 768 维文本向量。SigLIP 整个图文模型有 203,155,970 个参数，其中实际编码指令的文本塔为 110,271,744，视觉塔为 92,884,224，另有两个标量。原版机械臂图像使用可训练的 ResNet。以实际参与主实验的网络加冻结文本塔计，总计 125,554,452。

## 本仓库的单相机导航适配

首轮训练更新 ResNet，BC 与 JEPA 分别为 8,653,972 和 13,654,676 个可训练参数。全量六组比较冻结视觉和文本，在 4×4 空间网格和全局特征之上训练适配器。ResNet 组可训练 10,946,900，SigLIP 和 DINOv2 组可训练 11,112,788，差别来自适配器输入宽度。冻结的视觉主干分别为 2,782,784、92,884,224 和 86,580,480。学生单步决策无需执行训练用的预测器和预测投影，可再减 5,000,704 个参数。固定文本特征表、归一化统计量、PCA 方向和优化器状态不计入可训练参数。

[数值明细](parameter_counts.json)由[统计脚本](../scripts/count_parameters.py)生成。ScaleNav 和 SigLIP 逐张量读取实际文件形状，JEPA 对固定版本的模型定义按模块统计参数，排除缓冲区。统计在能导入 `open_solved_jepa/src`、`SADL/src/model` 与本项目的 PyTorch 容器中运行。

```bash
python scripts/count_parameters.py --models /nav/models
```
