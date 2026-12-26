# Docker 环境与运行检查

[回到用户手册](../README.md) · [启动脚本](../rgb-yopo) · [镜像定义](../docker/crazyflow.Dockerfile) · [CPU 依赖](../requirements-cpu.lock) · [CUDA 12 依赖](../requirements-gpu.lock)

在 Linux x86_64 主机的仓库根目录运行。需要 Bash、Docker Engine 和 BuildKit。先用 `docker info` 确认当前用户可以访问本机 Docker。构建需要访问 Python 基础镜像与 PyPI。容器内固定 Python 3.12 和 JAX 0.12.0.1，宿主无需配置 Python 环境。镜像只装依赖，运行时把当前仓库读写挂到 `/work`，所以改代码、参数、权重和网页模板后可直接重跑。依赖锁或 Dockerfile 发生变化时重新构建。

## CPU 复飞和测试

```bash
./rgb-yopo setup cpu
./rgb-yopo python -c 'import jax, jax.numpy as jnp; print(jax.__version__, jax.devices(), jax.jit(jnp.sum)(jnp.arange(10)))'
./rgb-yopo python -m pytest -q
```

设备检查应列出 CPU，求和结果为 45。可先让每阶段各跑两步，验证训练、参数保存与 TensorBoard 写入。以下命令会新建 `outputs/smoke`，再次运行时换一个未使用过的目录名。

```bash
./rgb-yopo train --steps 2 2 2 --batch 4 --splats 1 --interval 1 --out outputs/smoke
./rgb-yopo tensorboard --logdir outputs/smoke
```

## 单卡训练

主机需要现有的 NVIDIA 驱动和 NVIDIA Container Toolkit。可先用 `nvidia-smi` 查看设备与占用。镜像内带 CUDA 12 用户态依赖，构建过程不接触 GPU。训练前用选定的物理卡做一次编译和计算检查。

```bash
./rgb-yopo setup gpu
GPU=0 ./rgb-yopo python -c 'import jax, jax.numpy as jnp; print(jax.devices(), jax.jit(jnp.sum)(jnp.arange(10)))'
```

`GPU=0` 选择宿主编号 0，换卡时改成相应编号。每次只向容器暴露一张卡，容器内的 JAX 通常将其编号为 0。看到 CUDA 设备和结果 45 后，给主文档中的训练命令加相同的 `GPU=0` 前缀即可。显式选择 GPU 后，设备不可用会报错。省略前缀或设 `GPU=cpu` 使用 CPU。只构建 GPU 镜像时也可运行 CPU 命令。

## 文件路径和 TensorBoard

- 所有项目相对路径都从仓库根目录解析，推荐将新增结果放到 `outputs/`。容器按当前用户的 UID/GID 运行。Python 命令在断网容器内执行，容器退出时清除临时目录。
- 切换物理表时用 `CRAZYFLOW_PARAMS=outputs/measurements/physical.toml ./rgb-yopo python …`。也可给出宿主的绝对文件路径，仓库外的参数文件会单独只读挂载。见[动力学辨识](identification.md)。
- `./rgb-yopo tensorboard --logdir outputs` 启动后，在宿主浏览器打开 [127.0.0.1:6006](http://127.0.0.1:6006/)。Docker 只向宿主回环地址发布端口。要换端口可用 `TENSORBOARD_PORT=6007 ./rgb-yopo tensorboard --logdir outputs`。按 Ctrl+C 结束。TensorBoard 提示未安装 TensorFlow 时仍可读取本项目写入的标量事件。
- `./rgb-yopo setup` 使用当前 Docker 守护进程的镜像与构建缓存目录。若机器限制写入位置，用 `docker info --format '{{.DockerRootDir}}'` 检查实际存储位置。切换工作目录只会改变仓库文件的位置。若守护进程仍在系统盘写入，使用已配置好数据盘的运行环境。

## 常见故障

| 现象 | 检查方法 |
| --- | --- |
| 找不到镜像 | 核对当前 Docker 上下文，按所选设备执行 `./rgb-yopo setup cpu` 或 `./rgb-yopo setup gpu` |
| `could not select device driver` 或驱动库不匹配 | 检查宿主驱动与 Docker 的 NVIDIA 运行时。可先用 CPU 命令运行测试 |
| 训练目录已存在 | 保留上次的 `config.json` 和权重，把 `--out` 改为新的路径 |
| 输出目录不可写 | 检查宿主仓库及输出父目录的权限、挂载和可用空间 |
