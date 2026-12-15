# 运行 ScaleNav 教师

教师使用 [ScaleNav 40b74e2](https://github.com/MachEmbodied/ScaleNav/tree/40b74e2e83948d76623d17067d7644a46a6d08dc) 的 `AWMAgent` 和 HTTP 协议，单独占用一个进程。仿真器只需 NumPy、Pillow 和标准库就能调用客户端。服务只监听本机，一个进程同一时间只能评测一条轨迹。

## 环境与权重

下面的命令在此项目根目录执行。`SN` 指向由 `./nav fetch` 建立的上游仓库，`NAV_ROOT` 沿用首页的数据盘目录。选用 Python 3.12 和支持当前 GPU 的 PyTorch、torchvision 组合。Blackwell 实验复用 PyTorch 2.11.0+cu128 和 torchvision 0.26.0+cu128。其他显卡可参照[上游安装说明](https://github.com/MachEmbodied/ScaleNav/blob/40b74e2e83948d76623d17067d7644a46a6d08dc/docs/INSTALL.md)选用其官方环境。使用 Crazyflow 观测时无需安装 Habitat-GS。

```bash
test -n "$NAV_ROOT" || exit 1
export SN="$NAV_ROOT/refs/ScaleNav"
export PYTHONPATH="$PWD:$SN/src"
export TMPDIR="$NAV_ROOT/tmp" XDG_CACHE_HOME="$NAV_ROOT/cache" HF_HOME="$NAV_ROOT/cache/hf"
export TORCH_HOME="$XDG_CACHE_HOME/torch" MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
# 仅在教师专用环境尚未安装 PyTorch 时执行，适用于 CUDA 12.8。
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install accelerate==1.7.0 diffusers==0.31.0 transformers==4.49.0 \
    safetensors==0.5.3 sentencepiece==0.2.0 ftfy==6.3.1 einops==0.8.1 \
    huggingface_hub==0.29.3 tokenizers==0.21.1 timm==1.0.15 \
    opencv-python-headless pillow numpy scipy matplotlib pyyaml
python scripts/download_teacher.py --scalenav "$SN" --output "$NAV_ROOT/models"
python -m awm.cli check --checkpoint "$NAV_ROOT/models/ScaleNav" --sha256
```

下载脚本读取上游清单，获取 ScaleNav 发布版本 `8808b35` 和 Wan2.2-TI2V-5B `921dbaf` 中需要的 VAE、文本编码器与分词器，共约 24.2 GB。逐文件校验 SHA-256，使用 `--verify-only` 可完全离线检查。权重和下载缓存应留在数据盘。

## 启动推理服务

```bash
CUDA_VISIBLE_DEVICES=6 python scripts/serve_teacher.py \
    --checkpoint "$NAV_ROOT/models/ScaleNav" --base-model "$NAV_ROOT/models/Wan2.2-TI2V-5B"
```

如果容器只映射了一张 GPU，在容器内省略 `CUDA_VISIBLE_DEVICES=6`。默认模型全部驻留 GPU。可传 `--cpu-offload` 将文本编码器放到 CPU，或传 `--no-cuda-graph` 切换为 eager。通过 `curl -fsS http://127.0.0.1:8620/health` 查看就绪状态和实际权重契约。

服务使用 checkpoint 元数据中的 9 帧动作块、连续观测历史和 symlog 归一化（c=0.01），每块执行 4 步去噪。

每个回合调用一次 `teacher.reset(instruction, seed=episode_seed(scene_id, episode_id))`。每次 `teacher.act(rgb)` 接收最新的 288×512 uint8 RGB 帧，使用无损 PNG 传输。每 9 个动作重新预测一次，中间仍需按 4 Hz 发送实际帧。上游使用预测动作和实际画面作为历史。在线策略看不到目标坐标、示教动作或未来帧。若控制器裁剪了命令，模型内部的预测动作历史仍保持原值。

- `decision.stop` 为真时直接结束，不执行动作。
- 其余情况执行 `decision.delta` 的前移米、右移米、顺时针弧度。若 `decision.stop_after_action` 为真，执行完这一步再结束。
- 停车窗口取自[仿真配置](https://github.com/MachEmbodied/ScaleNav/blob/40b74e2e83948d76623d17067d7644a46a6d08dc/src/awm/configs/eval_habitatgs.yaml)及[协议测试](https://github.com/MachEmbodied/ScaleNav/blob/40b74e2e83948d76623d17067d7644a46a6d08dc/tests/test_simulation_protocol.py)。连续 9 个原始动作的平移范数和偏航绝对值都严格小于 0.015 时停车。配置的额外最少步数为 0，最早第 9 步可停。上游文字说明称至少 18 步，两处有差异。
- 客户端会校验时序。请求失败后须重新开始当前回合，避免重复发送动作。直接使用上游 `awm serve` 时仅可调用不带 seed 的 `reset`，其服务没有逐回合设种子的扩展。

## 比较原始 CLI 与 HTTP 推理

用另一张 GPU 启动检查。选择 `scale_nav.replay` 输出中的一条轨迹目录，里面应有 `source.json`、`video.mp4` 和 `actions.npy`。

```bash
export EPISODE_DIR="$NAV_ROOT/data/simulation/far_v070/0007_840137/seg_00000"
CUDA_VISIBLE_DEVICES=7 python scripts/check_teacher.py \
    --episode "$EPISODE_DIR" --output "$NAV_ROOT/runs/teacher-check" --models "$NAV_ROOT/models"
```

检查脚本保存首帧、上游单图推理轨迹与图表，以及 `teacher_bridge_report.json`。其中包含同一输入、相同随机种子下前 9 个动作与上游输出的逐轴最大差异，重置前后首动作差异，逐步请求时间和与专家动作的逐轴平均绝对误差。默认回放 18 个动作，检查跨块历史。省略 `--models` 只检查已经启动的服务。此处输入专家轨迹上的渲染帧，结果只用于接口与开环诊断，闭环成功率需要在仿真器中重新执行动作并渲染。
