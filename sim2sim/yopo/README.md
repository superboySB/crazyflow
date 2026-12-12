# YOPO-Simple 原生仿真配对评测

从仓库根目录运行。镜像自带 Python、PyTorch、PCL、OpenCV、Boost 和 CUDA 12.8 编译环境。宿主使用 Linux x86-64、Docker、支持 CUDA 12.8 的 NVIDIA 驱动和 NVIDIA Container Toolkit。深度图和碰撞查询使用 GPU，模型用 CPU Torch FP32，训练和本地 MuJoCo 的容器无需启动。环境变量 `YOPO_GPU` 指定一张卡，默认 0。

## 构建与自检

```bash
./yopo sim2sim build
./yopo sim2sim test
```

自检会核验原版权重 SHA-256、悬停漂移、深度与触碰判据，在 Xvfb 打开深度图窗口，并验证同一模型重复两次穿越默认森林的完整轨迹一致。无需宿主显示器。

另有一项[跨镜像相机检查](../../docs/yopo.md#用两次溶洞飞行核对传感器和模型)。先运行 `./yopo setup` 构建 JAX 镜像，再运行 `./yopo sim2sim camera`。它核对 6002 号溶洞的地图和轨迹哈希，在实录 ROS 位姿上重算原始深度，再用另一段配对飞行对照默认精度和完整 FP32 的 JAX 采集。结果写到 `outputs/yopo-camera/report.json`。不同 GPU 和工具链可能改变浮点结果。

## 运行

在同一批原生地图上比较两套权重。第一条使用自训模型，第二条使用附带的 JAX 训练模型。两条命令都自动加载原版 `assets/yopo/original/epoch50.pth`。

```bash
./yopo sim2sim compare --policy outputs/my-yopo/policy.pth --seed 21 --episodes 10 --workers 3 --output outputs/my-native
./yopo sim2sim compare --policy assets/yopo/jax/policy.pth --seed 4001 --episodes 100 --workers 4 --save-traces --output outputs/yopo-native
./yopo sim2sim compare --policy assets/yopo/jax/policy.pth --maze-type 1 --seed 6001 --episodes 100 --workers 4 --save-traces --output outputs/yopo-cave
```

在支持 X11 的桌面实时查看原生 CUDA 深度、位置、速度和目标距离。Esc 退出。去掉 `--gui` 即可无头单独测一个模型。

```bash
./yopo sim2sim play --policy assets/yopo/original/epoch50.pth --seed 3 --gui --output outputs/native-original
./yopo sim2sim play --policy assets/yopo/jax/policy.pth --seed 3 --gui --output outputs/native-jax
```

- `--maze-type` 默认为 5 森林，另可选 1 溶洞、2 柱子、7 墙面。每个种子都按原生地图生成器重新生成点云并构建栅格。不同场景应分开统计。
- `--workers` 默认 1。多个进程共享选定的 GPU，分别构建独立的地图并运行完整配对。每个进程都需要额外内存，GUI 只支持单进程。
- `--save-traces` 写入每条飞行的 `<seed>-<model>.npy`。每行按 100 Hz 记录三维位置、速度和 xyzw 四元数。
- `--output` 必须位于 `outputs/`。每完成一对就按种子顺序更新 `report.json`。确认 `completed == episodes` 后再汇总。超时默认 25 秒仿真时间，可通过 `--timeout` 调整。

## 评测口径

[冻结源码](upstream/)取自 [YOPO-Simple efb91d6](https://github.com/superboySB/YOPO/tree/efb91d61e6d0ef4d71f91a836831cbc3537b5a85)。构建时检查 [源文件摘要](upstream.sha256)。[adapt.py](adapt.py) 在镜像内抽取控制和规划回调并替换 ROS 消息传输。[bridge.cpp](bridge.cpp) 将各组件接入同一仿真时钟。这样每个策略都收到相同频率的传感器帧，不受推理耗时、进程调度或 ROS 丢帧影响。此实验不测 ROS 通信延迟、起飞或 RViz。

| 组件 | 实际执行路径 |
| --- | --- |
| 环境 | 原版 `Maps::generate`、`tree.ply`、`GridMap`，0.1 m 栅格，xy 边界镜像 |
| 传感器 | 原版 CUDA `renderDepthImage` 和 `mapQueryHost`，160×90，焦距 80，最大前向深度 20 m，33 Hz |
| 策略 | 原版 `YopoNetwork` 严格加载两份 state dict。使用 `test_yopo_ros.py` 的深度插值、观测处理、候选评分、五次轨迹和偏航指令，目标速度参数 6 m/s |
| 跟踪 | 每 20 ms 更新指令，使用实际位置与速度、上次期望加速度。复用原版 HGDO、`get_Q_from_ACC`、`getControl` 和 `Quadrotor::step`。控制 50 Hz、里程计 100 Hz、动力学 1 kHz |
| 初始环境 | 同一底层地图，分别新建两套飞行器、控制器及规划器。从 (0, 0, 2) m 水平静止悬停且旋翼已平衡开始，到 (50, 0, 2) m 距离 < 5 m 即到达 |

仅原生评测端使用 YOPO 原有飞行器与跟踪动力学。训练端不接受这些质量、惯量或控制器参数。ROS 依赖仅从镜像里的编译副本移除，ODE 积分使用 Debian Boost.Odeint。为支持多种子连续运行，构建副本会在每次溶洞生成结束后释放上游排序缓冲区。原始状态机的自动起飞阶段改为一致的悬停初值，未模拟起飞过程。正式计时从第一个里程计和第一帧深度开始，同一时间先处理里程计和深度，再发控制指令。

`report.json` 记录两份权重、每张体素图、每次初始里程计和深度、每条完整轨迹的 SHA-256。若配对初始观测不一致，或同一权重自配对的轨迹不一致，程序报错。闭环持续到首次中心碰撞、到达或超时。以下两项都按 100 Hz 检查。初始碰撞和超时均保留在分母中，同帧发生碰撞和到达时碰撞优先。

- **center** 沿用 YOPO-Simple 的原始碰撞计数条件，即机体中心落入占据体素。
- **sphere** 使用原机臂长 0.26 m 加桨半径 0.062 m 得到 0.322 m 的保守外包络。通过 [envelope.cu](envelope.cu) 逐个检查邻近占据体素的轴对齐立方体是否与球相交。第一次接触后这一项即判失败，继续仿真以独立统计中心指标。该附加指标不改变深度、策略或训练 ESDF。它也不等同于机身精确网格碰撞。

`first_contact_s` 是各口径的首次接触时间，0 表示出生时已接触。`straight_line_hit` 是独立诊断，沿理想直飞路径从 x=0 到 x=45 m 每隔 0.05 m 检查一次。它不影响计分。

## 在已有的 YOPO Docker 中运行原版 ROS 1

有带 ROS Noetic、CUDA、Torch、tmux 和 RViz 的 YOPO 镜像时，可直接把导出的 `.pth` 放到独立副本。以下准备命令从 crazyflow 根目录运行。它读取本地 YOPO 仓库的固定提交，保留当前分支和原有权重。第一次对比使用两阶段模型，也可把 `policy` 换成另一个导出的 Torch 权重。

```bash
mkdir -p outputs
copy=$(mktemp -d "$PWD/outputs/YOPO-Simple.XXXXXX")
git -C "$HOME/projects/YOPO" archive efb91d61e6d0ef4d71f91a836831cbc3537b5a85 | tar -xf - -C "$copy"
policy=assets/yopo/jax/policy.pth
install -D -m 0644 "$policy" "$copy/YOPO/saved/YOPO_2/epoch50.pth"
sed -i -e 's/^maze_type:.*/maze_type: 1/' -e 's/^seed:.*/seed: 6002/' "$copy/Simulator/src/config/config.yaml"
echo "$copy"
```

用现有 YOPO Docker 启动参数，在新容器中将工程目录挂载改为 `-v "$copy:/workspace/YOPO"`，保留 GPU、X11 和显示授权设置。以下在该容器内执行。试验编号 2 的文件名按原版启动脚本要求使用 `epoch50.pth`，实际训练量由所选权重决定。

```bash
cd /workspace/YOPO
source /opt/ros/noetic/setup.bash
(cd Controller && catkin_make)
(cd Simulator && catkin_make)
bash tools/launch_sim.sh --trial 2 --epoch 50
```

在 tmux 会话中按 Ctrl+C 结束后，再执行 `bash tools/launch_sim.sh --trial 1 --epoch 50` 对照原版。两次均可观察 `/sim/odom`、`/depth_image`、`/so3_control/pos_cmd` 和 `/yopo/collision_counter_total`。原生 ROS 仅报告中心占据计数。需要在多张地图上同时统计球接触、超时和配对胜负时用本页的 `sim2sim compare`。

### 实际录像环境

本次验证用独立的 Debian 12 无头容器，运行 ROS 1.15.15、原版 `simulator_attitude_control.launch`、`sensor_simulator_cuda`、`test_yopo_ros.py`。两个 OpenCV 头文件引用换为 `opencv2/core.hpp`，配置改为溶洞和种子 6002，规划脚本和控制算法保持原样。CUDA 渲染深度，Torch 2.7.0 在 CPU 上推理。自训权重直接加载，原版 CUDA 存档先映射到 CPU 重存并逐项核对 133 个张量完全相等。上面的 Noetic GUI 启动方式检查了副本和脚本参数，实录未使用 Noetic 镜像或 RViz。

自动起飞后，按第一条位置指令至首次里程计进入目标 5 m 内的接收时间差计时。独立录像的订阅者收到连续 458 帧，约 32.98 Hz，里程计约 99.99 Hz，控制约 49.84 Hz。记录器收到的图像数不能代替规划器处理帧数。实时调度与计算耗时都会改变轨迹，见[三次记录与模型摘要](../../assets/yopo/evaluation/cave-ros.json)。

## 上游许可

YOPO 许可见 [LICENSE](upstream/LICENSE)。原生传感器所用 REMODE 头文件保留其 GPL-3.0-or-later 声明和 [许可证全文](upstream/Simulator/src/include/cuda_toolkit/COPYING)。构建时以 CUDA Runtime 标准头文件替换未使用的 helper_math 依赖。镜像包含编译所需的源码和适配脚本。
