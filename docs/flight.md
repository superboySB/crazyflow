# 固定高度动作与 Crazyflow 动力学

在仓库根目录运行。将 `SCALENAV_ROOT` 指向带 `annotations/` 的 ScaleNav 固定版本。

```bash
export SCIPY_ARRAY_API=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=.
python -m pytest -q tests/test_flight.py
python scripts/check_flight.py --root "$SCALENAV_ROOT" --device gpu \
  --output runs/flight --video
python scripts/check_flight.py --root "$SCALENAV_ROOT" --device cpu \
  --subset full --output runs/flight-full-cpu
```

默认选官方 smoke 四条示教。`--split train` 或 `--split val` 可配合 `--subset full` 单独检查一个划分。
全量命令使用 CPU 跑单机体、单环境的小批量物理仿真，不需要渲染场景或加载策略。

## 动作和状态

- `Flight(device="gpu").reset(pose)` 接收 Crazyflow 世界系 `[x, y, z, yaw]`，返回实际初始位姿。高度以米计且必须大于零。航向零沿 +X，逆时针为正。
- `step([forward_m, right_m, clockwise_rad])` 以实际水平航向为基准，返回形状为 `[125, 4]` 的实际姿态序列，从 2 ms 到 250 ms。每段最后一个样本对应下一帧。环境在这些采样点之间检查扫掠碰撞，并以首次碰撞处为终点。策略输出的限幅、STOP 与相机更新由外层环境处理。
- 使用 `Drone.cf21B_500`、`Dynamics.first_principles` 与 `Control.state`。一次 4 Hz 动作分成 25 次 100 Hz 状态控制更新，每次执行 5 个 500 Hz 物理步。JAX 的嵌套 `scan` 调用 Crazyflow 的函数式 `state_control` 与 `build_step_fn()`。状态命令包含世界系位置、速度、加速度、XYZW 四元数和机体系角速率。
- 每次重置清零计时、速度、控制误差积分与上一命令。用当前机体的质量、重力与推力曲线反算悬停转速。research 中该机型的控制器默认质量为 0.0393 kg，动力学质量为 0.0434 kg。为消除悬停偏置，当前仿真实例的控制器使用动力学质量，且设置 `mass_thrust = pwm_max / (4 * thrust_max)`，使力到 PWM 再回到力的复合增益为 1。上游参数文件保持原样。
- 平面位置参考从本次实际位姿线性插值，高度参考固定为初始 Z，允许机体真实偏离。速度前馈为水平位移除以 0.25 s。加速度项补偿水平阻力，并按 0.5 s 时间常数修正段首速度差。航向取每个 10 ms 控制周期的中点，偏航速率前馈为顺时针增量取负后除以 0.25 s。初始静止时首次平移动作有明显滞后，后续帧仍保留惯性。

## 跟踪检查

`controller_tracking.json` 包含九个方向用例、逐条和全体样本的误差 95 分位、步数与平均耗时。平面和航向误差按每个动作结束时的实际状态与同一时间戳的专家机体位姿比较，参考序列使用 `episode.body_positions`。高度误差覆盖所有 500 Hz 样本。单步局部平移误差另与该步的指令比较。平均耗时包含每次取回 125 个姿态，排除预热、重置、视频生成、碰撞、RGB 渲染和模型推理。

通过条件为每条轨迹及合并样本的平面误差 95 分位不超过 0.15 m、高度误差 95 分位不超过 0.05 m。smoke 还导出 `trajectory_1.npz` 等文件，其中包含 `reference`、`actual`、`trace` 和 `action`。加 `--video` 导出 4 Hz 的俯视对照 `tracking.mp4`。

| 验证设备与范围 | 通过轨迹 | 动作数 | 平面 p95 | 高度 p95 | 航向 p95 |
|---|---:|---:|---:|---:|---:|
| RTX PRO 5000 72GB，smoke | 4 / 4 | 166 | 0.06155 m | 0.000232 m | 0.003448 rad |
| CPU，train 与 val 全部示教 | 2600 / 2600 | 100901 | 0.06205 m | 0.000239 m | 0.005436 rad |

这些结果只衡量专家动作的执行与跟踪。此脚本没有加载场景碰撞几何，也没有使用策略或目标真值做导航决策，因此不能从通过数推断导航成功率。
