# 复现实验环境

## 目录与进程

`NAV_ROOT` 应设为专用数据盘目录。源码、临时文件、包缓存、模型、回放和训练产物分别放在 `src/`、`tmp/`、`cache/`、`models/`、`data/`、`runs/`。同一台机器上，仿真进程使用 JAX、MuJoCo、Warp 和 splax。模型进程独立加载 PyTorch 和上游 ScaleNav。两者以无损 PNG 和 JSON 经本机回环通信。这样可以分别控制 CUDA 依赖和显存分配。

```bash
export NAV_ROOT=/path/on/data-volume/scale-nav
mkdir -p "$NAV_ROOT"/{cache,tmp,envs,runs,data,models,refs}
export TMPDIR="$NAV_ROOT/tmp" XDG_CACHE_HOME="$NAV_ROOT/cache"
export HF_HOME="$NAV_ROOT/cache/hf" JAX_COMPILATION_CACHE_DIR="$NAV_ROOT/cache/jax"
export SCIPY_ARRAY_API=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export SCALENAV_ROOT="$NAV_ROOT/refs/ScaleNav"
export PYTHONPATH="$PWD:$SCALENAV_ROOT/src"
./nav fetch
```

`./nav build` 是供标准 Docker 主机使用的构建入口。实验机复用了已有 CUDA 12 容器，额外 Python 包放在数据盘。容器内的 Python 版本、仿真与推理依赖分别记录在 [simulator.json](../reports/simulator.json) 和 [pytorch.json](../reports/pytorch.json)。运行前请确认用户态 NVML 和 CUDA Driver 与当前内核模块匹配。实测主机存在两个驱动版本，采用了机器已有的 580.126.20 库和单卡设备映射。没有更改系统驱动。

## 已有仿真环境

已有镜像提供 Python 3.12 和 `requirements.txt` 中的大部分依赖时，可复用该镜像，安装缺少的包到数据盘。下面示例针对具备 CUDA 12 JAX 和 Crazyflow 依赖的环境。先用 `pip list` 确认版本。若是新 Python 环境，直接安装完整的 `requirements.txt`。

```bash
python -m pip install --no-deps --target "$NAV_ROOT/envs/gs" \
  splax==0.2.4 warp-lang==1.18.0 plyfile==1.1.5 shapely==2.2.0 av==16.1.0
export PYTHONPATH="$PWD:$SCALENAV_ROOT/src:$NAV_ROOT/envs/gs"
export SCALENAV_NAVMESHES="$NAV_ROOT/data/navmeshes"
python scripts/preflight.py --storage "$NAV_ROOT" --output "$NAV_ROOT/runs/simulator.json"
python -m pytest -q tests
```

以下命令适用于标准 NVIDIA Container Toolkit。将 `SIM_IMAGE` 设为上述现成镜像，数据与依赖路径在主机上均位于 `$NAV_ROOT`。如果不使用 Docker，在同一 Python 环境中运行对应的 Python 命令即可。

```bash
docker run --rm --init --read-only --network host --gpus device=4 \
  --user "$(id -u):$(id -g)" -e USER=nav -e HOME=/nav/cache -e TMPDIR=/nav/tmp \
  -e SCIPY_ARRAY_API=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
  -e JAX_COMPILATION_CACHE_DIR=/nav/cache/jax \
  -e PYTHONPATH=/nav/src:/nav/refs/ScaleNav/src:/nav/envs/gs \
  -v "$NAV_ROOT:/nav" -v "$NAV_ROOT/tmp:/tmp" -v "$PWD:/nav/src:ro" -w /nav/src \
  --entrypoint python "$SIM_IMAGE" -m scale_nav.replay \
  --source /nav/refs/ScaleNav --data /nav/data --output /nav/data/simulation --available
```

准备好场景后，按[主文档](../README.md)做回放和评测。模型环境见[教师说明](teacher.md)。不要在两个进程中并发控制同一教师实例。

## 坐标、时钟与数据

- 原 PLY 和官方光心同为 Habitat Y-up。Crazyflow 的机体中心为 `[x_H, -z_H, y_H - floor_y]`，航向为 Habitat yaw 加 π/2，右移沿水平右轴，顺时针对应航向减少。计算光心时加回网格地面高度。
- 离线 RGB 回放采用上游逐帧位置前移和原始 WXYZ 四元数。部分旧示教的机体参考点需要反向平移一次才能复算动作。训练场景闭环使用 `demo_camera`，根据起始标定和当前实际位姿恢复光心。对旧示教，机体到上游渲染光心的水平距离等于两倍记录偏移。评测场景使用独立的 `benchmark_camera`，保留原传感器局部偏移和转向时的旋转次序。
- 实际机体允许滚转和俯仰，但虚拟相机隔离这两项扰动。动态高度、位移和航向使用飞行实际值。渲染直接复用 Crazyflow 的 `SplatData`、`viewmats` 和 splax 光栅化。用 `scripts/check_render.py` 可对同一 PLY 验证原生 `attach_splats` 与 `build_render_splat_fn` 的一致性。
- 4 Hz 是仿真时钟，不保证墙钟实时。耗时按图像、策略往返、控制和碰撞分别记录，含首次编译与阻塞同步，排除视频写入、模型加载与 reset。策略即停时最后一次控制耗时为零。末帧的累计飞行时间按首次碰撞时刻插值。
- 提交中不含第三方模型、轨迹和标签。重新发布数据或录屏前请核对数据源授权。
