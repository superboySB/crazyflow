# 四向 ToF 避障的 280 组配对试飞

给定准确的示教终点，四向 ToF 控制器能减少多少次碰撞？在相同起点和终点上，[FoundationPlanner](../docs/tof_foundation.md) 保留了首版纯网络的全部 221 次到达，另有 **32 条轨迹由碰撞变为到达**。提升全部来自起终点直线受阻的任务。

| 控制器 | 到达 | 碰撞 | 直线受阻时到达 | 直线通畅时到达 | 训练集到达 | 验证集到达 |
|---|---:|---:|---:|---:|---:|---:|
| 直接跟踪 | 210（75.00%） | 70（25.00%） | 2/70 | 208/210 | 204/272 | 6/8 |
| 首版纯网络 | 221（78.93%） | 59（21.07%） | 11/70 | 210/210 | 215/272 | 6/8 |
| FoundationPlanner | 253（90.36%） | 27（9.64%） | 43/70 | 210/210 | 245/272 | 8/8 |

三组各 280 次试飞，均无停滞或超时。新控制器剩余的 27 次碰撞都发生在直线受阻组。[配对统计与权重 SHA-256](tof_foundation.json) 按策略、数据划分和直线通行情况列出结果。

## 测试边界

- 示教与现有网格的交集共 38 个场景，排除 HabitatGS-LN 全部 45 个评测场景。训练集占 37 个场景，验证集仅含 `0047_839892` 一个场景。训练场景的测距与边界差异曾用于设计合成训练分布，模型权重由合成验证集选定。不能从这 8 条验证轨迹推断跨场景泛化。
- 从示教机体起点悬停出发，每 250 ms 将示教机体终点转换到当前机体系，三组共用同一基础跟踪命令。两个网络还接收四向测距及上一条已下发命令。输入不含 RGB、文字、示教中间路径或网格。**到达率只反映已知目标时的局部跟踪能力，不能换算为语义导航成功率。**
- Crazyflow 以 500 Hz 积分、100 Hz 更新状态控制。每条命令逐段检查 125 个物理时刻的水平轨迹。网格已按 0.10 m 半径烘焙。碰撞优先终止，合法决策边界距终点水平不超过 0.75 m 即到达。执行 100 条命令仍未结束时，最后 20 条命令覆盖的位置两两相距不超过 0.25 m 记为停滞，其余记为超时。
- 前、右、后、左各一个 8×8 阵列，每格一条射线。基于静态 3DGS 的 4 cm 体素按 2 cm 步长测距，最远 4 m。固定高度仿真未模拟真实硬件的多径与噪声，测得表面可能与网格边界不一致。

## 复现

在共享 `/nav` 的两个容器中，从 `/nav/src` 运行[诊断脚本](../scripts/check_tof_foundation.py)。仿真容器使用 Crazyflow 环境，推理容器使用 PyTorch CPU。两端均将 `/nav/src` 加入 `PYTHONPATH`，并设置以下变量。本次结果保存在 `/nav/runs/vla/lowlevel`，以下命令使用独立输出目录。

```sh
out=/nav/runs/vla/lowlevel-repro
old=/nav/runs/waypoint/tof/best.pt
new=/nav/runs/vla/tof/best.pt
script=scripts/check_tof_foundation.py
```

先在推理容器中依次启动两个单次服务。每个服务在对应仿真断开后退出。

```sh
export CUDA_VISIBLE_DEVICES=""
python "$script" --serve --output "$out" --policy net --checkpoint "$old"
python "$script" --serve --output "$out" --policy foundation --checkpoint "$new"
```

在仿真容器运行下列命令。运行两条网络试飞命令前，分别确认推理端已显示 `Serving net` 和 `Serving foundation`。最后一步核对每组起点、终点及任务标识，生成 `comparison.json`。

```sh
run_controller_check() {
    python "$script" --source /nav/refs/ScaleNav --meshes /nav/data/navmeshes \
        --scenes /nav/data/interior/scenes --output "$out" "$@"
}
run_controller_check --policy direct
run_controller_check --policy net --checkpoint "$old"
run_controller_check --policy foundation --checkpoint "$new"
python "$script" --compare --output "$out"
```
