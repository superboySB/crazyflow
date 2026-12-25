# 从空目录运行 Aer-JEPA

[20 Hz 门飞行手册](DOORS.md) · [训练与评测](reproduce.sh) · [镜像](Dockerfile) · [Python 依赖](requirements.txt) · [上游版本和 SHA-256](setup_refs.py)

同一个镜像负责生成示教、训练、闭环评测和导出视频。构建时下载原始 SigLIP 和上游代码。运行时可以断网，数据目录起初为空，所有导航权重从头训练。以下命令使用 Linux x86-64、Bash 和 Docker BuildKit，按顺序在同一终端运行。

## 1. 准备数据盘

```bash
export AER=/diff/dzp_is_sb/aer-jepa-lab
mkdir -p "$AER"/{runs,cache,tmp}
git clone --branch aer-jepa --single-branch https://github.com/superboySB/crazyflow.git "$AER/src"
cd "$AER/src"
git rev-parse HEAD
docker info --format '{{.DockerRootDir}}'
df -h "$AER"
```

已在数据盘克隆时，直接进入仓库根目录，将 `AER` 设为其上一级目录。记录提交号便于以后复跑。**构建前确认 Docker 镜像、容器层、containerd 存储和 BuildKit 缓存也在数据盘。** 工作目录和挂载点只决定源码、运行数据的位置。若引擎在系统盘，请使用已配置到数据盘的 Docker 引擎或现成镜像。

## 2. 一条命令构建镜像

```bash
export IMAGE=aer-jepa:clean
DOCKER_BUILDKIT=1 docker build -f aer/Dockerfile -t "$IMAGE" .
```

默认安装 PyTorch 2.11.0 的 CUDA 12.8 版本，物理仿真由 CPU 上的 JAX 执行。训练需要支持原生 BF16 的 NVIDIA GPU、兼容驱动和 NVIDIA Container Toolkit。只做 CPU 校验和数据生成时，也可以在上面的 `docker build` 后加 `--build-arg TORCH_CHANNEL=cpu`，省去 CUDA 依赖。

[构建文件清单](Dockerfile.dockerignore)限定为 Crazyflow、Aer-JEPA 源码、测试和必要的项目文件。构建会运行 `pip check`、校验上游文件、用真实 SigLIP 指令和渲染的 RGB 执行前向，并运行 `aer/tests` 中可在无 GPU、无发布权重时执行的测试。

| 镜像内目录 | 版本与内容 |
|---|---|
| `/nav/src` | 当前代码，Python 3.12.16、JAX 0.12.0.1、MuJoCo 4.0.0 |
| `/nav/refs/centered_osj` | [Open Solved JEPA 83d3af6](https://github.com/vanwayplus/open_solved_jepa/tree/83d3af6bd679f65f5573591074dbd1e550533523) 的居中切向量头和 SpatialSoftmax |
| `/nav/refs/open_solved_jepa` | [Open Solved JEPA fe5a803](https://github.com/vanwayplus/open_solved_jepa/tree/fe5a80305fbfded21a6a9d4c81e4aad59253b38d) 的线性 CKA |
| `/nav/refs/SADL` | [SADL 45dc31a](https://github.com/zju3dv/SADL/tree/45dc31a0c7019231932fe28dce28d49037a8cdda) 的动作头、预测器与正则项 |
| `/nav/models/siglip-base-patch16-224` | [Google SigLIP 7fd15f0](https://huggingface.co/google/siglip-base-patch16-224/tree/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed) 原始权重、配置与分词器 |

构建脚本逐一检查 10 个源码和许可文件、5 个 SigLIP 文件。Google 原始权重含图像和文本两部分，[指令编码](language.py)只加载冻结的文本塔。运行 `data` 时会重新生成 16 条指令的 768 维向量。视觉控制网络从随机权重开始训练。

## 3. 验证 CPU 和 GPU

```bash
export GPU=6
aer_run=(docker run --rm --pull=never --read-only --log-driver=none
  --user "$(id -u):$(id -g)" --shm-size=8g
  -v "$AER/src:/nav/src:ro" -v "$AER/runs:/nav/runs"
  -v "$AER/cache:/nav/cache" -v "$AER/tmp:/nav/tmp" -v "$AER/tmp:/tmp")
aer_cpu=("${aer_run[@]}" --network none "$IMAGE")
aer_gpu=("${aer_run[@]}" --network none --gpus "device=$GPU" "$IMAGE")

"${aer_cpu[@]}" python -m pip check
"${aer_cpu[@]}" python -m aer.setup_refs --root /nav --siglip --verify --smoke
"${aer_cpu[@]}" python -m aer.inspect_model --check
"${aer_gpu[@]}" python -m aer.setup_refs --root /nav --siglip --verify --smoke --device cuda
```

将 `GPU` 改成宿主机可用卡号，容器只看到一张卡。纯 CPU 环境跳过最后一行。GPU 检查会运行前视相机渲染和 BF16 前向。要运行镜像内的源码，可去掉 `-v "$AER/src:/nav/src:ro"`。挂载源码时，修改 Python 代码后可直接复用镜像。改过依赖或上游版本时请重新构建。整个 `/nav` 挂载会遮住镜像里的依赖和模型。

## 4. 从零训练并查看曲线

容器内 `AER=/nav`，`RUN=/nav/runs`。以下命令要求宿主机 `$AER/runs` 为空。所有种子、JEPA 和匹配 BC 在同一张卡上顺序执行。

```bash
"${aer_gpu[@]}" bash aer/reproduce.sh all
```

也可以分阶段执行。下列流程和 `all` 二选一。第一步可用 CPU 镜像，后续步骤切换到默认 CUDA 镜像并重新定义上面的 Bash 数组。各阶段共享同一个数据盘目录。

```bash
"${aer_cpu[@]}" bash aer/reproduce.sh data
for stage in train pack evaluate boundary report demo video; do
  "${aer_gpu[@]}" bash aer/reproduce.sh "$stage" || break
done
```

如只想验证一个种子，生成数据后可单独执行 `"${aer_gpu[@]}" bash aer/reproduce.sh train 0 jepa`。完整评测还需要其余种子与匹配 BC。另一次从头复现请换用新的空目录挂载到 `/nav/runs`，保留旧实验。

`pack` 阶段从训练日志导出曲线，逐点核对后写入 `tensorboard/`。在同一终端执行下面的命令即可用 TensorBoard 2.21.0 查看。只把端口映射到宿主机本地，浏览器打开 [localhost:6006](http://localhost:6006)。

```bash
"${aer_run[@]}" -p 127.0.0.1:6006:6006 "$IMAGE" \
  tensorboard --host 0.0.0.0 --port 6006 --logdir /nav/runs/tensorboard
```

要查看仓库随附的发布曲线，请保留源码挂载，将上面的 `--logdir` 改为 `/nav/src/aer/assets/tensorboard`。

基础镜像按摘要固定。Python 公共依赖按版本固定，CUDA 专用依赖由官方 PyTorch 轮子解析。Debian 系统补丁、GPU、驱动和算子实现仍可能影响运行结果。建议保留代码提交号、镜像 ID 和实验配置。
