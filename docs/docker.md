# Docker 复现手册

[概览](../README.md) · [方法与口径](method.md) · [发布结果](results.md)

以下命令在此分支根目录执行。宿主只需要 Bash 和已能运行 Linux x86-64 容器的 Docker，支持 BuildKit。CPU 能完成原版推理、离屏录像、测试和小批训练。大批量训练使用一张已能通过 Docker `--gpus` 访问、驱动支持 CUDA 12 的 NVIDIA GPU。无需宿主 Python、CUDA 开发包、MuJoCo、显示器、W&B 帐号或 ROS。

## 1　构建和校验

```bash
./marl setup
./marl test
./marl parity
```

`setup` 构建 `crazymarl:official-cpu`，下载固定提交的 42 个原始文件并校验，再列出 JAX 设备。初次需连接 Docker 镜像源、Debian、PyPI 和 GitHub raw。可通过 `MARL_INDEX` 传入 PyPI 镜像。已有镜像时，缺少文件可运行 `./marl fetch`，离线核验用 `./marl fetch --offline`。构建采用 [Dockerfile](../Dockerfile) 与 [版本锁](../lock/) 内的 Python 3.12、JAX 0.5.2、jaxlib 0.5.1、Brax 0.12.1、MuJoCo / MJX 3.3.0、TensorFlow CPU 2.19。原版模型通过 TFLite 解释器执行。

`test` 检查上游文件、配置合并、终止和 GAE、局部特征、导出接口、原始统计、各训练的 TensorBoard 数据和最优选择、正式测试的计数和条件误差。`parity` 直接运行上游环境和原始渲染器，写入 `outputs/parity/initial.png` 与 `parity.json`，并逐步比较向量化前后结果。另三种任务可执行

```bash
./marl parity --quads 1 --out outputs/parity-1
./marl parity --quads 3 --out outputs/parity-3
./marl parity --quads 1 --free --out outputs/parity-free
```

所有训练和评测命令都在无网络容器内执行，代码和发布目录只读，只允许写入 `outputs/` 与临时内存目录。缓存位于 `outputs/cache/`，原版还会创建 `outputs/upstream/xla_cache/`。训练与评测目录已存在时会拒绝覆盖。再次运行可指定新目录，或先自行备份原有输出。

## 2　原生 TFLite 推理与官方 MuJoCo 录像

```bash
./marl original --config recovery --num-quads 2 flights.episode_length=500 flights.num_envs=1
./marl original --config recovery --num-quads 2 --model-path release/anchor.tflite \
  flights.episode_length=2000 flights.num_envs=1
./marl original --config figure_eight --num-quads 2 flights.num_envs=1
./marl original --config recovery --num-quads 1 flights.episode_length=1250
./marl original --config recovery --num-quads 3 flights.episode_length=1250
./marl original --config recovery-no-payload --num-quads 1 flights.episode_length=1250 flights.num_envs=1
```

第一条只跑 2 秒模拟，适合先确认运行。发布前用短轨迹检查了单机空载、单机带载、双机定点、八字、重载和噪声、三机带载七种组合，原生入口均生成 ASDF 和 MP4。完整场景计分请用第 4 节。第二条从种子 11 未调参模型重建发布的[原始录像](media/original.mp4)。其余命令覆盖更多构型。`--num-quads` 与官方场景共同决定所加载的 `release/{actor,single,trio,free}.tflite`，指定 `--model-path` 可覆盖默认模型。单、双、三机各自要求 28、31、34 维 float32 输入，每机独立输出 4 个控制量。若另有对应机型的作者模型，可放到 `outputs/` 并指定路径。不要混用单机带载与空载模型，即使它们输入维度相同。

官方 `fly.py` 会先跑批量推理，再单独录制一条种子 42 轨迹。请到 `outputs/upstream/experiments_data/<时间戳目录>/` 查看 ASDF、首帧 PNG 和 `videos/*.mp4`。上游在内存中保存全部画面，1920×1080 图像经 FFmpeg 默认补齐到 1920×1088。容器用 OSMesa 软件渲染，原版入口采用 softpipe 以避免 TensorFlow 和 Mesa 并用 LLVM 带来的冲突，长录像较慢。若内存有限，先按首条命令缩短片长，定量评测仍按完整时长运行。

## 3　复核发布结果，无需重新训练

```bash
./marl reference
./marl reference --model release/anchor.tflite --out outputs/anchor-reference
./marl plots
./marl tensorboard
```

`reference` 通过官方批量接口完成 1,000 局 × 2,500 步的全量复核，CPU 约需数分钟。查看 `outputs/reference/reference.json` 和 `reference.npz`，三项指标定义见[方法](method.md)。`plots` 从已发布分数、原始逐局结果、选模历史和吞吐测量重建 `outputs/analysis/{results.md,results.png}`。TensorBoard 监听 [127.0.0.1:6006](http://127.0.0.1:6006)，可用 `TB_PORT=6007 ./marl tensorboard` 更换端口，Ctrl+C 停止。重点比较 `validation/quality`、`validation/within20`、`validation/survival`，训练和调参的横轴分别是 PPO 轮次和 CEM 轮次。

在 CPU 上也可以先检验完整评测、交互页和录像的数据流。这一组命令刻意缩短时长，使用另一个随机键，不能拿输出与正式报告比较。

```bash
./marl evaluate --methods geometric residual --seeds 11 --suites recovery figure_eight \
  --count 8 --length 500 --key 3141 --out outputs/demo
./marl viewer --scores outputs/demo --out outputs/demo.html
./marl movie --scores outputs/demo --run residual_11 --index 0 --out outputs/demo-video
```

如需逐个模型核对 0.30 m 官方配置，使用 `./marl reference-all` 依次导出八份模型并运行官方流程，总计 8,000 局，CPU 可能需要数十分钟。另跑 `./marl plots` 读取已发布原始结果即可直接核对表格。归档内 `release/official/residual/11` 与 `release/official/tuned/47` 的模型分别在上层 `release/anchor.tflite` 与 `release/actor.tflite`，避免重复存放。

为检查绳长是否影响原版泛化统计，可另跑下列单变量诊断。这里采用同一随机键和 TFLite 文件，仅改变绳长。重置几何会随之改变。使用自己的模型时把路径替换成 `outputs/official/<方法>/11/actor.tflite`。

```bash
./marl reference --model release/official/ippo/11/actor.tflite --cable-length 0.35 --out outputs/cable35/ippo/11
./marl reference --model release/anchor.tflite --cable-length 0.35 --out outputs/cable35/residual/11
./marl reference --model release/official/tuned/11/actor.tflite --cable-length 0.35 --out outputs/cable35/tuned/11
```

## 4　运行正式配对测试

完整复现建议先建好上述 CPU 容器，再选 GPU。`CF_GPUS` 的 `device=0` 代表宿主物理 0 号卡，也可改成对应 GPU UUID。训练和物理仿真禁用 XLA 预分配。命令不会自动选择其他卡，也不会在 CUDA 初始化失败时悄悄回退 CPU。

```bash
export CF_DEVICE=gpu CF_GPUS=device=0
./marl setup
./marl compare
./marl scale
./marl transfer
```

- `compare` 使用 `release/` 中的双机 8 份冻结模型及几何反馈，在四个官方场景各跑 512 局。输出 `outputs/test/{scores.json,outcomes.npz}`，以及每组前 16 条原始位形轨迹。
- `scale` 从固定模型测量 512、2,048、8,192、16,384、32,768 环境的策略与仿真吞吐，写入 `outputs/scale.json`。显存有限时可改用 `./marl scale --worlds 512 2048 4096`。
- `transfer` 用 256 个起点比较单机带载、三机带载和单机空载的几何反馈、双机直接迁移及专训网络。输出到 `outputs/test-single`、`outputs/test-trio`、`outputs/test-free`。

正式双机测试等价于下列命令，使用另一输出目录以免覆盖。

```bash
./marl evaluate --root release --methods geometric residual tuned ippo compact \
  --seeds 11 29 47 --single ippo compact --key 7463021 --count 512 --keep 16 \
  --suites recovery figure_eight recovery-heavy recovery-noisy --out outputs/second-test
```

逐局数据与发布文件对照时先检查测试键、场景、总步数、权重轮次和 `initial_sha256`。闭环冲击依赖状态。更换批量、硬件、驱动或 XLA 编译结果后，轨迹和测试局数可能变化。单条视频不能代表总体成绩。

## 5　重新训练与选择权重

先用小规模参数走完一次采样、反向传播、验证、保存和 TFLite 导出。此例为双机，指定 CPU 可在无 GPU 的机器上运行。

```bash
CF_DEVICE=cpu ./marl train --envs 8 --horizon 16 --minibatches 2 --epochs 1 \
  --validation 8 --duration 256 --iterations 2 --seeds 11 --out outputs/tiny
./marl export --model outputs/tiny/11/best.npz --out outputs/tiny.tflite
```

长训命令默认按发布配置计算，单卡顺序执行，预留充足时间。下列目录与第 4 节使用发布权重的评测分离。

```bash
export CF_DEVICE=gpu CF_GPUS=device=0
./marl campaign outputs/runs
./marl compare outputs/runs outputs/runs/test
./marl scale --model outputs/runs/residual/11/best.npz --out outputs/runs/scale.json
./marl fleet outputs/runs
./marl transfer outputs/runs outputs/runs
./marl reference-all outputs/runs outputs/runs/official
./marl plots --root outputs/runs
./marl export --winner outputs/runs --out outputs/actor.tflite
./marl reference --model outputs/actor.tflite --out outputs/rerun-reference
./marl tensorboard outputs/runs
```

`campaign` 按顺序执行主训练、增益搜索、IPPO 和小并行度对照。下面是拆分命令，适合只复现其中几项。`fleet` 也可单独拆开。示例另用 `outputs/manual`，避免与一键命令重叠。

```bash
./marl train --out outputs/manual/residual
./marl tune --root outputs/manual/residual --out outputs/manual/tuned
./marl train --mode ippo --seeds 11 --out outputs/manual/ippo
./marl train --envs 4096 --chunks 2 --seeds 11 --out outputs/manual/compact
./marl train --quads 1 --envs 4096 --iterations 600 --minibatches 64 --seeds 11 \
  --out outputs/manual/single
./marl train --quads 3 --envs 4096 --iterations 600 --minibatches 64 --seeds 11 \
  --out outputs/manual/trio
./marl train --quads 1 --mode free --envs 4096 --iterations 600 --minibatches 64 \
  --horizon 64 --seeds 11 --out outputs/manual/free
```

每个训练目录包含 `config.json`、`selection.json`、`best.npz` 和真实的 `tensorboard/events.out.tfevents.*`。最优文件只包含执行策略，不含优化器、价值网络或中途随机数状态，因此可用于推理和冻结网络调参，不支持从中断点精确续训。`export` 默认只按主训练与调参的验证分选模，指定 `--model` 可导出任意单个权重。输出 JSON 记录 TFLite 和 JAX 的四组批量一致性误差。

```bash
./marl export --model outputs/runs/residual/11/best.npz --out outputs/anchor.tflite
./marl export --model outputs/runs/single/11/best.npz --out outputs/single.tflite
./marl export --model outputs/runs/trio/11/best.npz --out outputs/trio.tflite
./marl export --model outputs/runs/free/11/best.npz --out outputs/free.tflite
./marl original --config recovery --num-quads 2 --model-path outputs/actor.tflite \
  flights.episode_length=1000 flights.num_envs=1
```

## 6　生成回放与视频

以下命令消费第 4 节的原始轨迹。第 5 节从头训练后，可把 `outputs/test` 换成 `outputs/runs/test`。交互页和影片使用 CPU 镜像，计算机无需显示设备。浏览器直接打开生成的 HTML 即可。

```bash
./marl viewer --scores outputs/test --left tuned_47 --out outputs/replay.html
./marl movie --run tuned_47 --suites figure_eight --select success --gif
./marl movie --run tuned_47 --suites recovery recovery-heavy recovery-noisy --select success
./marl movie --run tuned_47 --suites recovery-heavy --select stop
./marl movie --scores outputs/test-single --run single_11 --suites recovery --select success
./marl movie --scores outputs/test-trio --run trio_11 --suites recovery --select success
./marl movie --scores outputs/test-free --run free_11 --suites recovery-no-payload --select success
```

`--select success` 取保留轨迹中第一个达标起点，`--select stop` 取第一个提前终止起点，`--select miss` 包括精度不足的存活局。找不到匹配时会明确提示并跳过。指定 `--index 0` 可直接查看第一局，索引从零开始。MP4 以 25 fps 正常速度输出，保留真实姿态，失败片段在首次终止后停帧提示。GIF 每 0.2 s 取一帧，按约 2.5 倍速预览。升力条取四个电机归一化指令的平均值，未做牛顿标定。离线网页按 25 Hz、毫米精度保存位置，默认 4 条起点可回放，用 `--limit 16` 可展开所有已留存轨迹。

训练与部署的工作流互相独立。发布的 TFLite 能直接交给上游实验脚本，原始仿真和原始 GUI 可单独验证。所有结果只描述仿真中的表现。
