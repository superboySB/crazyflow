# 在数据盘准备 ScaleNav 3DGS 实验

这里使用两个独立的源码目录。当前 `aer-jepa` 提供实验脚本和发布权重，[固定版 scale-nav](https://github.com/superboySB/crazyflow/tree/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886) 提供 3DGS 相机、Crazyflow 动力学、数据工具和评测器。推理和仿真分别运行在 PyTorch、JAX 容器里。

| 想运行的内容 | 准备到哪一步 |
|---|---|
| 用发布权重复飞 157 条标准任务，或复飞已有的受阻起点清单 | 第 1 至 4 节，然后看第 6 节 |
| 从示教重新生成受阻清单或训练 Tiny | 再完成第 5 节的 RGB 打包和缩图 |
| 从头训练航点策略 | 完成第 5 节的 RGB 打包及双视觉塔缓存 |

## 1. 检查磁盘并固定两个版本

使用 Linux x86-64、Bash、Git、Docker 和 NVIDIA Container Toolkit。训练及在线渲染需要兼容 CUDA 12 的驱动，训练卡需支持 BF16。所有命令在同一 Bash 会话执行。先把 `LAB` 设为数据盘上的空目录。

```bash
set -euo pipefail
export LAB=/diff/dzp_is_sb/aer-field-lab
export NAV_ROOT="$LAB/nav"
export NAV_COMPANION="$LAB/scale-nav-39ca5980"
export NAV_IMAGE=scale-nav:sim
export NAV_TORCH_IMAGE=scale-nav:field-torch
unset NAV_GPU NAV_HF_TOKEN_FILE NAV_EXTRA_PYTHONPATH NAV_RUNS
mkdir -p "$NAV_ROOT"/{data,models,cache,tmp,runs,refs,envs}
export TMPDIR="$NAV_ROOT/tmp"
df -h "$LAB"
docker info --format '{{.DockerRootDir}}'
```

先确认 Docker 的镜像、容器层、containerd 和 BuildKit 缓存也在数据盘。若引擎使用系统盘，请切换到数据盘上的引擎或复用已构建的兼容镜像。仅修改 `NAV_ROOT` 无法迁移 Docker 存储。完整数据包含压缩场景和解压后的 PLY 两份，另有回放视频、约 11.45 GB 的原始 RGB 数组和约 10.81 GB 的双视图特征。

```bash
repo=https://github.com/superboySB/crazyflow.git
pin=39ca5980cbe8a19fe6b389bbcc1dbff0d5911886
git clone --single-branch --branch aer-jepa "$repo" "$LAB/aer-jepa"
git init -q "$NAV_COMPANION"
git -C "$NAV_COMPANION" fetch --depth=1 "$repo" "$pin"
git -C "$NAV_COMPANION" checkout --detach FETCH_HEAD
test "$(git -C "$NAV_COMPANION" rev-parse HEAD)" = "$pin"
cd "$LAB/aer-jepa"
git rev-parse HEAD
```

已有当前仓库时可跳过第一条克隆命令，将最后的 `cd` 改为当前仓库根目录。已有固定版本时可跳过配套仓库的初始化、拉取和切换。不要在工作中的分支上切换版本。离线时也可用该提交的完整 `git archive` 在同级目录解包。[启动脚本](run.sh) 会检查配套目录中 Python、XML 和 TOML 文件的联合摘要，存在 Git 元数据时还会检查提交号。

## 2. 构建容器并获取外部代码

下面的 `./nav` 来自配套仓库。第一个镜像包含 Crazyflow、JAX、Splax、Shapely、PyAV 和 Pillow。第二个镜像安装 PyTorch 2.11.0、torchvision 0.26.0、Transformers 和 timm，再用[扩展镜像](Dockerfile)补齐 TensorBoard、Matplotlib 和回放字体。已有相同环境时设置上面的两个镜像名并跳过构建块。中文仪表需要 `fonts-noto-cjk`。若沿用缺少此字体的旧训练镜像，可只重建扩展镜像，或将 `NotoSansCJK-Regular.ttc` 和 `NotoSansCJK-Bold.ttc` 放入 `$NAV_ROOT/cache/`。

```bash
(
  cd "$NAV_COMPANION"
  ./nav build
  NAV_TORCH_IMAGE=scale-nav:torch ./nav build-torch
)
docker build --build-arg TORCH_BASE=scale-nav:torch -t "$NAV_TORCH_IMAGE" - < aer/field/Dockerfile
```

```bash
(cd "$NAV_COMPANION" && ./nav fetch --metric)
field=(bash aer/field/run.sh)
"${field[@]}" sim cpu python -m pip check
"${field[@]}" torch cpu python -m pip check
"${field[@]}" sim cpu python -c 'import av, PIL, shapely, splax, crazyflow, scale_nav, aer'
"${field[@]}" torch cpu python -c 'import av, PIL, tensorboard, matplotlib, aer.field.tiny, scripts.serve_metric'
"${field[@]}" torch cpu python -m aer.setup_refs --root /nav --verify --smoke
```

`fetch --metric` 按 [versions.lock.json](https://github.com/superboySB/crazyflow/blob/39ca5980cbe8a19fe6b389bbcc1dbff0d5911886/versions.lock.json) 检查提交。它在 `$NAV_ROOT/refs` 创建 ScaleNav 标注及任务代码 `ScaleNav`、两个版本的 Open Solved JEPA（`open_solved_jepa`、`centered_osj`）和 `SADL`。已存在的同名目录必须匹配固定版本。`aer.setup_refs --verify` 只校验文件，`--smoke` 运行一次 CPU 前向。

### 运行目录

`bash aer/field/run.sh torch|sim cpu|6|7 python ...` 接受一个环境和一张物理卡，容器内 GPU 编号为 0。选择 `cpu` 时隐藏 GPU。两个环境共享宿主网络，便于通过本机回环端口连接策略服务。

| 容器内路径 | 宿主机路径及权限 |
|---|---|
| `/nav/src` | `$NAV_COMPANION`，只读，默认工作目录 |
| `/nav/aer-src` | 当前仓库，只读，可通过 `python -m aer.field.…` 调用 |
| `/nav/refs`、`/nav/envs` | `$NAV_ROOT` 下的同名目录，只读。干净构建可保留空的 `envs` |
| `/nav/data`、`/nav/models`、`/nav/cache` | `$NAV_ROOT` 下的同名目录，供准备数据、模型和缓存 |
| `/nav/tmp` 和 `/tmp` | 共用 `$NAV_ROOT/tmp` |
| `/nav/runs` | 默认 `$NAV_ROOT/runs`，可以用 `NAV_RUNS` 指定另一份输出目录 |

配套仓库的 `crazyflow` 在 Python 搜索路径中优先。训练和评测从宿主机仓库根目录调用 `run.sh`。下文的 `"${field[@]}"` 是它的 Bash 数组写法。

## 3. 模型与指令缓存

```bash
"${field[@]}" torch cpu python scripts/fetch_full_models.py --root /nav --models siglip dinov2
"${field[@]}" torch cpu python scripts/fetch_full_models.py --root /nav --models siglip dinov2 --verify-only
"${field[@]}" torch cpu python scripts/room_text.py
"${field[@]}" torch cpu python scripts/prepare_metric.py verify eval
```

两套冻结视觉权重在 `/nav/models/siglip-base-patch16-224` 和 `/nav/models/dinov2-base`，下载工具逐文件核对 SHA-256。航点模型在训练时读取视觉特征缓存，闭环时重新编码当前图像。Tiny 使用从头训练的相机网络，只跑 Tiny 可跳过两个视觉权重命令。

`room_text.py` 用配套仓库的 `assets/language` 和固定标注恢复 768 维 SigLIP 文本向量。示教与验证指令保存在 `/nav/runs/dec20/poses/train-siglip.pt`（2,668 项），基准测试指令保存在同目录的 `eval-siglip.pt`（199 项）。两个表均包含左右镜像措辞。测试表仅供评测。无需下载 ScaleNav 5B 或 UMT5。本次另在空目录恢复两张表，并用配套脚本逐键核对原运行所用张量，所有值一致。重存后的 PyTorch 文件摘要可能变化，复现时按向量内容检查文本，已发布的模型文件则按 SHA-256 校验。

## 4. 准备 45 个评测场景

先获准读取 [InteriorGS](https://huggingface.co/datasets/spatialverse/InteriorGS)，把具有读取权限的 Hugging Face 令牌单独存为数据盘上的私有文件。文件放在仓库和共享挂载目录之外，只有下载步骤通过配套 `./nav` 将它只读挂载。已有完整场景时只需执行最后一条校验。

```bash
HF_FILE="$LAB/interiorgs-token"
test -r "$HF_FILE"
(
  cd "$NAV_COMPANION"
  ./nav scene-tools
  NAV_HF_TOKEN_FILE="$HF_FILE" ./nav python scripts/prepare_metric.py scenes eval
)
"${field[@]}" sim cpu python scripts/prepare_metric.py scenes eval --verify-only
```

`scene-tools` 将固定版 Node 和 splat-transform 安装到 `/nav/cache/scene-tools`。评测需要 `/nav/data/interior` 下的 `scenes/*.gs.ply`、`navmeshes/*.navmesh` 和 `labels/*.json` 各 45 份。校验通过后就能用发布权重和现有任务清单在线复飞。

## 5. 从原始示教生成训练缓存

### 回放与打包

下载另外 650 个示教场景及可用的 38 份示教网格。训练场景的转换器会记录本地 PLY 摘要以供后续检查。若已有完整 `/nav/data/full/pack`，跳过回放和打包。打包脚本拒绝覆盖已发布的目录。

```bash
(
  cd "$NAV_COMPANION"
  NAV_HF_TOKEN_FILE="$HF_FILE" ./nav python scripts/prepare_metric.py scenes train
)
"${field[@]}" sim cpu python scripts/prepare_metric.py scenes train --verify-only
"${field[@]}" sim 6 python scripts/replay_full.py --source /nav/refs/ScaleNav \
    --scenes /nav/data/interior/scenes --output /nav/data/full
"${field[@]}" sim cpu python scripts/pack_full.py --source /nav/refs/ScaleNav --output /nav/data/full
```

`pack` 下应有 `rgb.npy`、`labels.npz`、`manifest.json` 和 `checksums.json`，共 103,501 帧，来自 2,460 条训练轨迹和 140 条验证轨迹。每条轨迹记录 4 Hz 机体系位移、转角和停止标记。保留 `full/simulation` 下的示教视频与 `full/rendered` 中的场景记录，下一步双视觉塔需要原始视频。

### Tiny 的 96 × 64 RGB

```bash
"${field[@]}" torch cpu python -m aer.field.cache --out /nav/runs/field/camera.npy
```

### 航点模型的视觉特征

```bash
"${field[@]}" torch 7 python scripts/prepare_metric.py features
"${field[@]}" torch cpu python scripts/prepare_metric.py verify train
```

`features` 用两座视觉塔分别编码原图和水平翻转图，写入 `/nav/data/full/features/simulation` 与 `/nav/data/full/mirror/simulation`。全量校验在 CPU 内存中加载两套特征，预期合并形状为 `[207002, 17, 1536]`，共 90,507 个训练窗口。短程筛选在训练入口执行。双卡并行时，回放和特征提取都支持在两个终端分别传 `--shards 2 --shard 0` 和 `--shards 2 --shard 1`，各绑定一张卡。等回放两片都结束后只打包一次。

## 6. 使用发布权重或新建实验

随仓库发布的模型从只读目录引用。以下命令逐文件核对发布清单，只读取权重，不启动服务。

```bash
RELEASE=/nav/aer-src/aer/field/release
"${field[@]}" torch cpu python - "$RELEASE" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
for group in ("waypoint", "tiny"):
    manifest = json.loads((root / f"{group}.json").read_bytes())
    for name, record in manifest["checkpoints"].items():
        path = root / record["path"]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != record["sha256"]:
            raise ValueError(f"Checksum mismatch for {path}")
        print(name, path, digest)
PY
```

航点服务的检查点目录分别为 `$RELEASE/jepa` 和 `$RELEASE/bc`，Tiny 的服务使用 `$RELEASE/tiny`。配套的四向 ToF 控制器为 `/nav/src/assets/tof/transition-progress-static.pt`。默认训练输出的发布目录是 `/nav/runs/field/release`，与仓库中的模型分开。

想保留数据、模型和上次的曲线，同时从空的实验目录开始时，在所有相关终端使用相同的绝对路径。下面的 `mkdir` 会在同名目录已存在时提示冲突。新目录需要恢复文本缓存，训练 Tiny 时也要重新生成缩图。

```bash
export NAV_RUNS="$LAB/runs-02"
mkdir "$NAV_RUNS"
"${field[@]}" torch cpu python scripts/room_text.py
"${field[@]}" torch cpu python scripts/prepare_metric.py verify eval
```

`NAV_RUNS` 只影响本分支的 `run.sh`。配套仓库的 `./nav` 始终挂载 `$NAV_ROOT/runs`。切换回默认实验目录时执行 `unset NAV_RUNS`。

## 7. 这次复跑验证了什么

本次在两张 RTX PRO 5000 72 GB 上使用已有的 Crazyflow 仿真镜像和 PyTorch 训练镜像，挂载数据盘上的固定版本依赖。原始大文件沿用已下载的 InteriorGS、ScaleNav 模拟示教及其 3DGS RGB 和双视觉特征缓存。上层训练脚本核对数据索引和特征清单。Tiny 从打包的 103,501 帧原始 RGB 重新缩图，流式核对 RGB 文件 SHA-256。评测起点由网格和标签重新生成，另一次生成得到逐字节相同的起点与严格子集。

本次从随机初始化完成导航训练，固定使用配套仓库已有的文本向量、视觉塔和四向测距底座。推理、仿真、录像、统计和页面都用本次新结果。没有在空白机器上重新构建上述 Docker 镜像、重新下载全部场景、重新渲染全部示教或训练 ToF。新机器首次安装仍要满足数据授权、磁盘空间和镜像构建条件。若只检查结构与结果，权重、TensorBoard 曲线、离线页面和录像均可在本仓库取得。

[返回训练、推理与复飞手册](README.md)
