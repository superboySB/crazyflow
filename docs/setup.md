# 准备短程 VLN 的容器、场景和缓存

以下命令从仓库根目录用 Bash 执行。复现发布权重的评测只需前两节，训练数据准备在第三节。全程使用 SigLIP 和 DINOv2 视觉塔、SigLIP 文本塔，不需要 ScaleNav 5B、Wan UMT5、ResNet 权重或互联网视频。

## 1. 两个容器和固定版本源码

使用 Linux x86_64、Docker 和 NVIDIA Container Toolkit。源码放在数据盘。把 `NAV_ROOT` 改成数据盘上的持久目录，`NAV_GPU` 选本机可用的单张物理卡。容器内部使用逻辑卡 0。去掉 `NAV_GPU` 可做 CPU 校验。

```bash
export NAV_ROOT=/path/on/data-volume/scale-nav
docker info --format '{{.DockerRootDir}}'
./nav build
./nav build-torch
./nav fetch --metric
```

Docker 镜像和构建缓存写到上面显示的 Docker 存储目录，`NAV_ROOT` 不会改变它。如果 Docker 存储在系统盘且不能写入，直接复用已有兼容镜像，设置 `NAV_IMAGE` 和 `NAV_TORCH_IMAGE`，跳过两个 build 命令。若已有依赖位于 `$NAV_ROOT/envs`，可用 `NAV_EXTRA_PYTHONPATH` 指定其在容器内的路径，例如 `/nav/envs/gs`。启动器只读挂载该目录。无需宿主机 Python 或 Conda。

`./nav python` 运行 Crazyflow/JAX，`./nav torch` 用 PyTorch 环境的 Python 执行后续参数。二者共享 `/nav/{data,models,cache,runs,tmp,refs}`，对应 `$NAV_ROOT` 下同名目录。工作目录 `/nav/src` 只读挂载当前仓库，临时文件和下载缓存均指向数据盘。模型和服务可通过本机回环通信。

`./nav fetch` 只取 ScaleNav。附加 `--metric` 时还会按 [versions.lock.json](../versions.lock.json) 拉取 Open Solved JEPA 的两个版本及 SADL，分别放到 `refs/open_solved_jepa`、`refs/centered_osj` 和 `refs/SADL`。已有 Git 目录会检查提交，目录不符时不会覆盖。已按相同版本离线部署的源码可跳过下载。

## 2. 准备发布权重的评测输入

先取两套冻结模型，逐文件检查 SHA-256。在固定版 ScaleNav 标注就绪后，用仓库内的[文字向量](../assets/language) 恢复查找表。此步只需 CPU。

```bash
./nav torch scripts/fetch_full_models.py --root /nav --models siglip dinov2
./nav torch scripts/room_text.py
./nav torch scripts/prepare_metric.py verify eval
```

文字写入 `/nav/runs/dec20/poses/train-siglip.pt` 和 `/nav/runs/dec20/poses/eval-siglip.pt`，包含原文和左右互换后的 768 维向量。前者覆盖示教的 `goto` 和 `diverse` 两种措辞，后者只用于测试。完整缓存分别有 2,668 和 199 个条目。恢复程序会核对指令摘要，若已有缓存的数值不同则停止。若想自己提取，**用下一条命令替换 `room_text.py`**，请在没有现成文字缓存的目录运行。不同设备可能出现浮点差异。

```bash
NAV_GPU=0 ./nav torch scripts/cache_recovery.py --text
```

准备 [InteriorGS](https://huggingface.co/datasets/spatialverse/InteriorGS) 的读取权限和只含一个可用 Hugging Face 令牌的文件。将 `HF_FILE` 改为该文件的绝对路径，只在需要访问受限数据的命令上设置 `NAV_HF_TOKEN_FILE`。启动器会把文件只读挂到容器。场景转换工具只装在数据盘的 `cache/scene-tools`。

```bash
HF_FILE=/path/on/data-volume/hf-token
./nav scene-tools
NAV_HF_TOKEN_FILE="$HF_FILE" ./nav python scripts/prepare_metric.py scenes eval
./nav python scripts/prepare_metric.py scenes eval --verify-only
```

这一步在 `/nav/data/interior` 下准备 45 份 `navmeshes/*.navmesh`、45 份 `labels/*.json` 和 45 份 `scenes/*.gs.ply`。6 个场景直接取公开转换，另外 39 个从压缩文件还原并按基准摘要验收。已有场景可直接执行 `--verify-only`。已缓存的视觉模型也可以离线检查。

```bash
./nav torch scripts/fetch_full_models.py --root /nav --models siglip dinov2 --verify-only
```

至此可按[仓库首页](../README.md)启动服务并评测。测试时在线编码当前 RGB，无需提前渲染示教。

## 3. 从头训练上层

另取 650 个示教场景及 38 个公开示教网格，按原始轨迹回放并打包动作和分段信息。已有完整的 `/nav/data/full/pack` 时不要重复运行 `pack_full.py`，它会拒绝覆盖。

```bash
NAV_HF_TOKEN_FILE="$HF_FILE" ./nav python scripts/prepare_metric.py scenes train
export NAV_GPU=0
./nav python scripts/replay_full.py --source /nav/refs/ScaleNav \
  --scenes /nav/data/interior/scenes --output /nav/data/full
./nav python scripts/pack_full.py --source /nav/refs/ScaleNav --output /nav/data/full
./nav torch scripts/prepare_metric.py features
./nav torch scripts/prepare_metric.py verify train
```

`features` 仅加载两座视觉塔，先处理原始 RGB，再将图像水平翻转后重新编码。输出 `/nav/data/full/features/simulation` 与 `/nav/data/full/mirror/simulation`，训练动作来自 `/nav/data/full/pack/labels.npz`。回放和特征命令都可加 `--shards N --shard I` 分卡执行，每张卡使用不同的 `I`，从 0 到 N−1。全部回放结束后只打包一次。独立校验会在 CPU 内存中按训练程序读取全量缓存。预期 2,460 条训练、140 条验证、103,501 帧、90,507 个训练窗口，两视图的张量为 `[207002, 17, 1536]`。

```bash
./nav torch scripts/train_metric.py \
  --source /nav/refs/ScaleNav --root /nav/data/full \
  --dual --centered --compass \
  --siglip-text /nav/runs/dec20/poses/train-siglip.pt \
  --seeds 0 1 2 --output /nav/runs/retrain/sig-jepa
```

每个种子的检查点在 `/nav/runs/retrain/sig-jepa/wp-<种子>/best.pt`。做相同输入的 BC 对照时加 `--supervised-only`，并把输出改为 `/nav/runs/retrain/sig-bc`。两组都只用示教训练划分拟合归一化参数，验证划分用于选模，45 个测试场景不参与。训练入口的 `--siglip-text` 只传示教缓存。

如需单独复现四向 ToF 分支训练，示教网格已放在 `/nav/data/navmeshes`，参见[避障训练与对照](tof_forks.md)。低层仿真服务和训练客户端分别使用 `./nav python` 和 `./nav torch`。
