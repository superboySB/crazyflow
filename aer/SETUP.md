# Aer-JEPA 安装、校验与首次训练

[训练入口](train.py) · [上游文件及 SHA-256](setup_refs.py) · [依赖版本](requirements.txt) · [实验与回放](README.md)

从本分支根目录运行下列 Bash 命令。推荐 Linux x86-64 和 Python 3.12。CPU 可以生成 Crazyflow 飞行数据、编码文本并验证部署模型。训练入口使用 CUDA、BF16 和 PyTorch CUDA Graph，示例使用 CUDA 12.8 的 PyTorch 包。单卡训练只需选择一张空闲卡。

## 1. 将源码、虚拟环境和缓存放在数据盘

以下路径是示例。首次安装选一个空目录，已有仓库时把 `AER` 设为数据盘上的工作目录，并在仓库根目录执行第 2 节，无需再次克隆。全程优先在同一 shell 中操作。

```bash
export AER=/diff/dzp_is_sb/aer-jepa-lab
mkdir -p "$AER"/{cache,tmp,models,refs,runs}
git clone --branch aer-jepa --single-branch https://github.com/superboySB/crazyflow.git "$AER/src"
cd "$AER/src"
```

**使用 Docker 时**，先用 `docker info --format '{{.DockerRootDir}}'` 检查镜像与容器层的位置。确保现有 Docker 已使用数据盘，或选用既有训练容器。下面把整个工作目录挂到 `/nav`。镜像需要 Python 3.12、venv、pip、CA 证书、libgomp 和 MuJoCo 所需的 OpenGL 运行库。`IMAGE` 换成本机镜像名。容器内 GPU 编号从 0 开始。

```bash
docker run --rm -it --read-only --user "$(id -u):$(id -g)" \
  --gpus device=4 --shm-size=8g --log-driver=none \
  -v "$AER:/nav" -v "$AER/tmp:/tmp" -w /nav/src \
  -e AER=/nav -e HOME=/nav/cache -e TMPDIR=/nav/tmp \
  --entrypoint /bin/bash "$IMAGE"
```

## 2. 安装 Crazyflow 与训练依赖

同一环境可以同时运行 CPU 物理仿真和 GPU 视觉训练。以下环境变量还需在每次打开新终端时导出。`PYTHONPATH` 使当前源码、两个 Open Solved JEPA 快照和 SADL 的顶层模块均可导入。

```bash
export TMPDIR="$AER/tmp" XDG_CACHE_HOME="$AER/cache" PIP_CACHE_DIR="$AER/cache/pip"
export HF_HOME="$AER/cache/hf" TORCH_HOME="$AER/cache/torch"
export TRITON_CACHE_DIR="$AER/cache/triton" CUDA_CACHE_PATH="$AER/cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$AER/cache/inductor" JAX_COMPILATION_CACHE_DIR="$AER/cache/jax"
export PYTHONDONTWRITEBYTECODE=1 SCIPY_ARRAY_API=1 JAX_PLATFORMS=cpu
export PYTHONPATH="$PWD:$AER/refs:$AER/refs/open_solved_jepa/src:$AER/refs/SADL/src/model"
python3.12 -m venv "$AER/venv"
source "$AER/venv/bin/activate"
python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.11.0 torchvision==0.26.0
python -m pip install -r aer/requirements.txt .
python -m pip check
```

末尾的 `.` 会安装本仓库的 Crazyflow 及其仿真依赖。仅训练、使用已有飞行数据和独立仿真服务时，可省去该点号。再次运行已有环境，只需恢复环境变量并激活虚拟环境。跨 Docker 镜像或宿主机时应使用不同的虚拟环境目录。

## 3. 固定上游源码和语言编码器

```bash
python -m aer.setup_refs --root "$AER" --siglip
python -m aer.setup_refs --root "$AER" --siglip --verify --smoke
```

首条命令下载缺少的文件，已有文件逐一校验，哈希不符时停止并保留原文件。模块导入不会触发下载。第二条命令离线复核并用真实文本向量和两幅全黑测试图运行 CPU 前向。它检查两个样本的四通道控制量和停止分数，无法检验飞行效果。

| 数据盘相对路径 | 上游版本 | 用途 |
|---|---|---|
| `refs/centered_osj` | [Open Solved JEPA 83d3af6](https://github.com/vanwayplus/open_solved_jepa/tree/83d3af6bd679f65f5573591074dbd1e550533523) | `models.py` 中的居中切向量头与 SpatialSoftmax |
| `refs/open_solved_jepa` | [Open Solved JEPA fe5a803](https://github.com/vanwayplus/open_solved_jepa/tree/fe5a80305fbfded21a6a9d4c81e4aad59253b38d) | `cka_losses.py` 中的线性 CKA |
| `refs/SADL` | [SADL 45dc31a](https://github.com/zju3dv/SADL/tree/45dc31a0c7019231932fe28dce28d49037a8cdda) | `module.py` 及 `collapse_study` 依赖 |
| `models/siglip-base-patch16-224` | [Google SigLIP 7fd15f0](https://huggingface.co/google/siglip-base-patch16-224/tree/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed) | 生成 768 维指令特征 |

两个 JEPA 版本分别按文件引用。脚本共校验 10 个源码及许可文件，支持没有 `.git` 的源码快照。`--siglip` 另外下载并校验 5 个文件，其中原始权重同时包含图像和文本参数。[语言模块](language.py)只构造 `SiglipTextModel`，冻结 110,271,744 个参数。每条指令只编码一次，飞行循环读取缓存。分支自带 `aer/assets/prompts.pt`。使用已缓存的指令时可以在两条命令中都省略 `--siglip`，再用 `cp aer/assets/prompts.pt "$RUN/prompts.pt"` 代替下方的文本编码命令。此时 CPU 检查使用随机文本向量。

## 4. 首次跑通训练和闭环评测

这组命令用于检查完整链路，单独写入 `runs/quick`。训练只跑 100 步。重现正式实验时请使用[主文档](README.md)列出的数据量、种子和步数。目录中已有训练配置时，换一个新的 `--out` 路径以免混用结果。

```bash
export RUN="$AER/runs/quick"
mkdir -p "$RUN"
python -m aer.language --model "$AER/models/siglip-base-patch16-224" \
  --out "$RUN/prompts.pt" --device cpu
python -m aer.data --out "$RUN/data" --batch 128 --batches 2
python -m aer.train --variant small --mode jepa --seed 0 --steps 100 --every 50 \
  --data "$RUN/data" --text "$RUN/prompts.pt" --out "$RUN/small-jepa"
python -m aer.evaluate "$RUN/small-jepa/best.pt" --text "$RUN/prompts.pt" \
  --split validation --count 32 --out "$RUN/evaluation"
```

普通 `jepa` 训练使用连续动作转移。使用 `--mode fork` 时，还需在生成数据之后运行 `python -m aer.forks --data "$RUN/data"`，为同一状态生成两组动作对应的未来观测。训练目录中的 `metrics.jsonl` 是逐次验证记录，`best.pt` 按验证指标选择，`final.pt` 记录最后一步。

**分离仿真和训练环境时**，在装好 Crazyflow 的终端生成飞行数据并启动 `python -m aer.bridge --port 28104`。在训练环境执行上面的评测命令并追加 `--port 28104`。两边需共享数据目录和本机回环网络。两个 Docker 容器在 Linux 上可使用 `--network host`。每个端口一次服务一个客户端，客户端关闭后可以重复使用。
