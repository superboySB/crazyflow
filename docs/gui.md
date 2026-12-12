# MuJoCo 窄缝回放

先按[项目说明](../README.md)准备 Docker。桌面窗口需要 Linux 的 X11 或 XWayland 会话。在仓库根目录运行下列命令可以打开 RGB 策略的一个随机回合。

```bash
./gap play --checkpoint assets/rgb2/robustgru.npz --seed 33
```

同一个种子可以对照状态策略，也可以固定门的滚转角、净高和起点偏移。

```bash
./gap play --checkpoint assets/policies/bptt.npz --seed 33
./gap play --checkpoint assets/policies/bptt.npz --seed 33 \
  --roll 25 --height 0.095 --offset 0.10 -0.08 --domain 1 --camera gate
```

`--roll` 用度数，正向沿世界 +X 轴按右手定则旋转门框。`--height` 单位为米。`--offset Y Z` 指定相对门中心的初始横向和垂向位移，单位为米。修改这些量保留相同种子的其他采样。`--domain 0` 关闭动力学扰动，起点、初速度、门姿态及相机仍按场景设置采样。单回合回放使用单独的随机流，与批量评测中的样本索引没有一一对应关系。

## 如何读画面

- 每次更改场景，Crazyflow 都会用指定权重重算完整闭环。MuJoCo 用官方 CF21B 网格显示记录的位姿，碰撞判定来自同一套 JAX 评测代码。这里没有独立的 MuJoCo 飞行动力学验证。
- 青色边框围成净开口。橙色实线是实际路径，蓝色虚线是规划参考。按 `B` 查看评测使用的有向包围盒。外观网格与碰撞盒有差异，评测分数以包围盒为准。
- 右侧 `RGB policy` 显示 RGB 策略实际收到的最近一帧，`State / RGB preview` 是状态策略旁路生成的相机预览。姿态、速度、门尺寸和净空值用于诊断。主窗口的 `fpv` 是 MuJoCo 机载视角，包含辅助地板。右侧保留原始 JAX 渲染的暗室发光门画面。
- 仿真按 150 Hz 采样位姿，相机按 25 Hz 更新。门框移出视野时右侧会变暗。底部青色刻度指向回放中机体中心最接近门平面的时刻。碰撞回合在首次碰撞子步截止。右侧 `Min gap` 给出评测记录的最小净空，单位为毫米。
- 首次运行需要 JAX 编译。第一次覆盖门角或起点时也可能触发编译。后续回放和时间轴操作复用已记录的飞行数据。

## 交互

| 操作 | 结果 |
| --- | --- |
| `R` 或 Random | 种子加一，重新抽门角、起点、初速度和扰动，保持净高 |
| `N` | 回合结束后切换自动换种子，默认循环同一回合 |
| `A / D` | 门滚转角减 / 加 5°，限制在 ±80° |
| `W / S` | 门净高加 / 减 5 mm，范围 70–200 mm |
| `I / K`、`J / L` | 起点上下、左右移动 5 cm，两个方向各限制在 ±0.5 m |
| `Space` 或 Pause | 暂停或继续 |
| `Backspace` 或 Restart | 从头回放同一条轨迹 |
| `← / →`、`G`、拖动时间轴 | 逐物理子步、跳到门附近、任意定位 |
| `C` | 依次选择跟随、正对门、全程概览、机载视角 |
| 左键拖动、右键拖动、滚轮、`F` | 旋转、平移、缩放、恢复跟随。机载视角固定 |
| `T`、`B` | 切换两条轨迹、碰撞盒 |
| `- / +`、`Esc` | 调整倍速、退出 |

交互参数可以超出训练分布，适合观察失败方式。正式成功率请使用批量评测命令。

## 离屏导出

服务器可以通过软件 OpenGL 导出 PNG 和 MP4，无需桌面。PNG 默认保存最靠近门平面的子步，添加 `--at 0.59` 可指定仿真秒数。MP4 使用连续种子，每段回放结束后停留 0.6 秒。默认半速、25 FPS，`--fps 50` 可提高帧率。

```bash
./gap play --checkpoint assets/rgb2/robustgru.npz --seed 33 --headless \
  --camera gate --record outputs/gap.png

./gap play --checkpoint assets/policies/bptt.npz --seed 33 --episodes 3 \
  --record outputs/demo.mp4 --speed 0.5 --fps 25
```

支持 `--camera follow|gate|overview|fpv` 与 `--size 1280 720`。宽高须为偶数，最小为 920×660。`--record` 自动启用离屏模式。单独指定 `--headless` 保存到 `outputs/gap.png`。

如需在无显示器环境中检查窗口、鼠标和快捷键，可以使用容器内的虚拟显示器。

```bash
./gap env MUJOCO_GL=glfw xvfb-run -a python -m pytest -q -p no:cacheprovider \
  tests/test_play.py -m 'render or not render'
./gap env MUJOCO_GL=glfw xvfb-run -a python -m zuanfeng.play \
  --checkpoint assets/policies/bptt.npz --gui-frames 5
```
